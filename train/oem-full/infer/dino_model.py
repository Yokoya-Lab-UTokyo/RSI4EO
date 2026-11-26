"""DINOv3 SAT encoder with a multiscale decoder and convolutional detail path."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from transformers import DINOv3ViTConfig, DINOv3ViTModel, Dinov2Config, Dinov2Model

PRETRAINED = '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class StochasticDepth(nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0:
            return x
        keep = 1-self.probability
        mask = (torch.rand((x.shape[0],)+(1,)*(x.ndim-1), device=x.device) < keep).to(x.dtype)
        return x*mask/keep


class ConvNormAct(nn.Sequential):
    def __init__(self, cin, cout, kernel=3):
        super().__init__(nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
                         nn.GroupNorm(min(32, cout // 4), cout), nn.GELU())


class ResidualUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(ConvNormAct(channels, channels),
                                 nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                 nn.GroupNorm(32, channels))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class Fusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.skip = ResidualUnit(channels)
        self.out = ResidualUnit(channels)

    def forward(self, x, skip):
        return self.out(resize(x, skip.shape[-2:]) + self.skip(skip))


class PyramidPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(size), ConvNormAct(channels, channels//4, 1))
            for size in (1, 2, 3, 6)
        ])
        self.fuse = ConvNormAct(channels*2, channels)

    def forward(self, x):
        return self.fuse(torch.cat([x]+[resize(branch(x), x.shape[-2:])
                                       for branch in self.branches], 1))


class ObjectContext(nn.Module):
    """Use predicted class regions to gather and redistribute visual context."""
    def __init__(self, channels=96):
        super().__init__()
        self.query = nn.Conv2d(channels, 64, 1)
        self.key = nn.Linear(channels, 64)
        self.value = nn.Linear(channels, 64)
        self.fuse = nn.Sequential(ConvNormAct(channels+64, 96, 1),
                                  nn.Dropout2d(.1), nn.Conv2d(96, 8, 1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, feature, logits):
        size = feature.shape[-2:]
        feature = F.avg_pool2d(feature, 2)
        probabilities = resize(logits, feature.shape[-2:]).flatten(2).float().softmax(-1)
        objects = torch.bmm(probabilities.to(feature.dtype), feature.flatten(2).transpose(1, 2))
        query = self.query(feature).flatten(2).transpose(1, 2)
        affinity = torch.bmm(query, self.key(objects).transpose(1, 2)) / 8
        context = torch.bmm(affinity.float().softmax(-1).to(feature.dtype), self.value(objects))
        context = context.transpose(1, 2).reshape(feature.shape[0], 64, *feature.shape[-2:])
        return resize(self.fuse(torch.cat([feature, context], 1)), size)


class DinoSegmenter(nn.Module):
    def __init__(self, pretrained=True, channels=192, variant='sat_dpt', regions=None, geography=None, drop_path=0., regional_head=False, deep_cnn=False, decoder='dpt', cls_context=False, refine=False, input_gsd=0., gsd_regions=None, region_prompt=False, object_context=False, **kwargs):
        super().__init__()
        self.config = dict(channels=channels, variant=variant)
        self.input_gsd = input_gsd
        self.gsd_regions = gsd_regions or {}
        if input_gsd:
            self.config.update(input_gsd=input_gsd,gsd_regions=self.gsd_regions)
        self.decoder = decoder
        self.use_cls_context = cls_context
        self.use_refine = refine
        self.use_object_context = object_context
        if object_context:
            self.config['object_context'] = True
            self.ocr_context = ObjectContext()
        if decoder != 'dpt':
            self.config['decoder'] = decoder
        if cls_context:
            self.config['cls_context'] = True
            self.cls_context = nn.ModuleList([nn.Sequential(nn.Linear(1024, 256), nn.GELU(),
                                            nn.Linear(256, channels*2)) for _ in range(4)])
            for block in self.cls_context:
                nn.init.zeros_(block[-1].weight)
                nn.init.zeros_(block[-1].bias)
        self.is_v2 = variant.startswith('v2')
        if self.is_v2:
            path = '/opt/checkpoints/hf/dinov2-large'
            if pretrained:
                self.encoder = Dinov2Model.from_pretrained(path, local_files_only=True, attn_implementation='sdpa')
            else:
                cfg = Dinov2Config.from_pretrained(path, local_files_only=True)
                cfg._attn_implementation = 'sdpa'
                self.encoder = Dinov2Model(cfg)
        elif pretrained:
            self.encoder = DINOv3ViTModel.from_pretrained(PRETRAINED, local_files_only=True,
                                                         attn_implementation='sdpa')
        else:
            cfg = DINOv3ViTConfig.from_pretrained(PRETRAINED, local_files_only=True)
            cfg._attn_implementation = 'sdpa'
            self.encoder = DINOv3ViTModel(cfg)
        self.encoder.embeddings.mask_token.requires_grad_(False)
        if drop_path:
            self.config['drop_path'] = drop_path
            blocks = self.encoder.encoder.layer if self.is_v2 else self.encoder.model.layer
            for i, block in enumerate(blocks):
                block.drop_path = StochasticDepth(drop_path*(i+1)/len(blocks))
        # Do not randomly rescale rotary coordinates at fine-tuning time.
        if not self.is_v2:
            self.encoder.config.pos_embed_rescale = None
            self.encoder.rope_embeddings.config.pos_embed_rescale = None
        self.regions = regions or []
        self.use_region_prompt = region_prompt
        if region_prompt:
            assert self.regions
            self.config['region_prompt'] = True
            self.prompt_tokens = 1 if self.is_v2 else 5
            self.region_prompt = nn.Embedding(len(self.regions)+1, 4*self.prompt_tokens*1024, padding_idx=0)
            nn.init.zeros_(self.region_prompt.weight)
        self.geography = geography or {}
        self.use_regional_head = regional_head
        if self.regions:
            self.config['regions'] = self.regions
            self.region_to_id = {name: i+1 for i, name in enumerate(self.regions)}
            self.region_embedding = nn.Embedding(len(self.regions)+1, 64, padding_idx=0)
            self.region_film = nn.Linear(64, channels*2)
            nn.init.zeros_(self.region_film.weight)
            nn.init.zeros_(self.region_film.bias)
            self.region_bias = nn.Embedding(len(self.regions)+1, 8, padding_idx=0)
            nn.init.zeros_(self.region_bias.weight)
            if regional_head:
                self.config['regional_head'] = True
                self.regional_head = nn.Embedding(len(self.regions)+1, 8*96, padding_idx=0)
                nn.init.zeros_(self.regional_head.weight)
            if self.geography:
                self.config['geography'] = self.geography
                self.geo_embedding = nn.Sequential(nn.Linear(68, 128), nn.GELU(), nn.Linear(128, 64))
                nn.init.zeros_(self.geo_embedding[-1].weight)
                nn.init.zeros_(self.geo_embedding[-1].bias)
        cnn = resnet34(weights=None)
        if pretrained or deep_cnn:
            cnn.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth',
                                           map_location='cpu', weights_only=True))
        self.detail_stem = nn.Sequential(cnn.conv1, cnn.bn1, cnn.relu)
        self.detail4 = nn.Sequential(cnn.maxpool, cnn.layer1)
        self.detail8 = cnn.layer2
        self.deep_cnn = deep_cnn
        if deep_cnn:
            self.config['deep_cnn'] = True
            self.detail16 = cnn.layer3
            self.detail32 = cnn.layer4
            self.detail_proj16 = nn.Conv2d(256, channels, 1)
            self.detail_proj32 = nn.Conv2d(512, channels, 1)
            nn.init.zeros_(self.detail_proj16.weight)
            nn.init.zeros_(self.detail_proj16.bias)
            nn.init.zeros_(self.detail_proj32.weight)
            nn.init.zeros_(self.detail_proj32.bias)
        self.proj = nn.ModuleList([nn.Conv2d(1024, channels, 1) for _ in range(4)])
        self.reassemble = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(channels, channels, 2, 2), nn.GELU(),
                          nn.ConvTranspose2d(channels, channels, 2, 2)),
            nn.ConvTranspose2d(channels, channels, 2, 2),
            nn.Identity(),
            nn.Conv2d(channels, channels, 3, 2, 1),
        ])
        self.detail_proj4 = nn.Conv2d(64, channels, 1)
        self.detail_proj8 = nn.Conv2d(128, channels, 1)
        if decoder == 'uper':
            self.deep = PyramidPooling(channels)
            self.fpn_smooth = nn.ModuleList([ConvNormAct(channels, channels) for _ in range(3)])
            self.pyramid_fuse = ConvNormAct(channels*4, channels)
        else:
            assert decoder == 'dpt', decoder
            self.deep = ResidualUnit(channels)
            self.fuse = nn.ModuleList([Fusion(channels) for _ in range(3)])
        self.to_detail = ConvNormAct(channels, 96)
        self.head = nn.Sequential(ConvNormAct(96 + 64, 96),
                                  nn.Dropout2d(0.1), nn.Conv2d(96, 8, 1))
        if refine:
            self.config['refine'] = True
            self.refine_image = nn.Sequential(ConvNormAct(3,16),ConvNormAct(16,16))
            self.refine_features = nn.Sequential(nn.Conv2d(96,128,1),nn.PixelShuffle(2),nn.GELU())
            self.refine_head = nn.Sequential(ConvNormAct(48,32),nn.Conv2d(32,8,1))
            nn.init.zeros_(self.refine_head[-1].weight)
            nn.init.zeros_(self.refine_head[-1].bias)
        self.aux = nn.Sequential(ConvNormAct(channels, 96), nn.Conv2d(96, 8, 1))
        self.register_buffer('sat_mean', torch.tensor([.430, .411, .296])[None, :, None, None])
        self.register_buffer('sat_std', torch.tensor([.213, .156, .143])[None, :, None, None])
        self.register_buffer('cnn_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('cnn_std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, image, region_ids=None, geo_context=None, return_features=False,
                return_pyramid=False, extra_pyramid=None):
        h, w = image.shape[-2:]
        x = (image - self.cnn_mean) / self.cnn_std if self.is_v2 else (image - self.sat_mean) / self.sat_std
        if self.is_v2:
            eh, ew = round(h / 14) * 14, round(w / 14) * 14
            x = resize(x, (eh, ew))
            patch, skip = 14, 1
            blocks, norm = self.encoder.encoder.layer, self.encoder.layernorm
            rope = None
        else:
            eh, ew, patch, skip = h, w, 16, 5
            blocks, norm = self.encoder.model.layer, self.encoder.norm
            rope = self.encoder.rope_embeddings(x)
        emb = self.encoder.embeddings(x)
        prompts = None
        if self.use_region_prompt:
            prompt_ids = region_ids
            if prompt_ids is None:
                prompt_ids = torch.zeros(image.shape[0], dtype=torch.long, device=image.device)
            if self.training:
                prompt_ids = prompt_ids * (torch.rand(prompt_ids.shape, device=image.device) > .25)
            prompts = self.region_prompt(prompt_ids).reshape(image.shape[0], 4, skip, 1024)
        features, scene_tokens = [], []
        for i, block in enumerate(blocks):
            if prompts is not None and i in (0, 6, 12, 18):
                emb = torch.cat([emb[:, :skip] + prompts[:, i//6].to(emb.dtype), emb[:, skip:]], 1)
            emb = block(emb) if self.is_v2 else block(emb, position_embeddings=rope)
            if i in (5, 11, 17, 23):
                normalized = norm(emb)
                f = normalized[:, skip:, :]
                features.append(f.transpose(1, 2).reshape(image.shape[0], 1024, eh // patch, ew // patch))
                if self.use_cls_context:
                    scene_tokens.append(normalized[:, 0])
        pyramid = [r(p(f)) for f, p, r in zip(features, self.proj, self.reassemble)]
        if self.use_cls_context:
            for i, (token, block) in enumerate(zip(scene_tokens, self.cls_context)):
                scale, shift = block(token).chunk(2, -1)
                pyramid[i] = pyramid[i]*(1+.5*scale.tanh()[:, :, None, None])+shift[:, :, None, None]
        if self.is_v2:
            pyramid = [resize(p, (h//stride, w//stride)) for p, stride in zip(pyramid, (4, 8, 16, 32))]
        c2 = self.detail_stem((image - self.cnn_mean) / self.cnn_std)
        c4 = self.detail4(c2)
        c8 = self.detail8(c4)
        pyramid[0] = pyramid[0] + self.detail_proj4(c4)
        pyramid[1] = pyramid[1] + self.detail_proj8(c8)
        if self.deep_cnn:
            c16 = self.detail16(c8)
            c32 = self.detail32(c16)
            pyramid[2] = pyramid[2] + self.detail_proj16(c16)
            pyramid[3] = pyramid[3] + self.detail_proj32(c32)
        if return_pyramid:
            return pyramid
        if extra_pyramid is not None:
            pyramid = [p+resize(e,p.shape[-2:]) for p,e in zip(pyramid,extra_pyramid)]
        y = self.deep(pyramid[3])
        if self.regions:
            if region_ids is None:
                region_ids = torch.zeros(image.shape[0], dtype=torch.long, device=image.device)
            if self.training:
                region_ids = region_ids * (torch.rand(region_ids.shape, device=image.device) > .15)
            context = self.region_embedding(region_ids)
            if self.geography and geo_context is not None:
                if self.training:
                    keep = (torch.rand(geo_context.shape[0], 1, device=image.device) > .2)
                    geo_context = geo_context * keep
                context = context + self.geo_embedding(torch.cat([context, geo_context], -1))*geo_context[:, 3:4]
            scale, shift = self.region_film(context).chunk(2, -1)
            y = y * (1 + .5*scale.tanh()[:, :, None, None]) + shift[:, :, None, None]
        if self.decoder == 'uper':
            outputs = [y]
            for i, skip_feature in enumerate(reversed(pyramid[:3])):
                y = self.fpn_smooth[i](resize(y, skip_feature.shape[-2:])+skip_feature)
                if i == 0:
                    aux = self.aux(y) if self.training else None
                outputs.append(y)
            y = self.pyramid_fuse(torch.cat([resize(o, pyramid[0].shape[-2:]) for o in outputs], 1))
        else:
            y = self.fuse[0](y, pyramid[2])
            aux = self.aux(y) if self.training else None
            y = self.fuse[1](y, pyramid[1])
            y = self.fuse[2](y, pyramid[0])
        y = resize(self.to_detail(y), c2.shape[-2:])
        decoded = self.head[1](self.head[0](torch.cat([y, c2], 1)))
        low_logits = self.head[2](decoded)
        if self.use_object_context:
            low_logits = low_logits + self.ocr_context(decoded, low_logits)
        if self.use_regional_head:
            weights = self.regional_head(region_ids).view(image.shape[0], 8, 96)
            adjustment = torch.bmm(weights.to(decoded.dtype), decoded.flatten(2))
            low_logits = low_logits + adjustment.view_as(low_logits)
        logits = resize(low_logits, (h, w))
        if self.use_refine:
            detail=self.refine_image((image-self.cnn_mean)/self.cnn_std)
            features=resize(self.refine_features(decoded),(h,w))
            logits=logits+self.refine_head(torch.cat([detail,features],1))
        if self.regions:
            logits = logits + self.region_bias(region_ids)[:, :, None, None]
        if return_features:
            return logits, decoded
        return (logits, aux) if self.training else logits


def create_model(pretrained=True, **config):
    if config.get('variant') == 'dual_pyramid':
        from fusion_model import PyramidFusionSegmenter
        return PyramidFusionSegmenter(pretrained=pretrained, **config)
    if config.get('variant') == 'dual_fusion':
        from fusion_model import FusionSegmenter
        return FusionSegmenter(pretrained=pretrained, **config)
    if config.get('variant', '').startswith('resnet'):
        from conv_model import ConvSegmenter
        return ConvSegmenter(pretrained=pretrained, **config)
    return DinoSegmenter(pretrained=pretrained, **config)


def load_model(path, device='cuda'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = create_model(pretrained=False, **checkpoint.get('config', {}))
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()
