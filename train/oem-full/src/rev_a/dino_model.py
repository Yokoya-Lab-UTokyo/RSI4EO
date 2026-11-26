"""DINOv3 SAT encoder with a multiscale decoder and convolutional detail path."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34
from transformers import DINOv3ViTConfig, DINOv3ViTModel, Dinov2Config, Dinov2Model

PRETRAINED = '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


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


class DinoSegmenter(nn.Module):
    def __init__(self, pretrained=True, channels=192, variant='sat_dpt', regions=None, **kwargs):
        super().__init__()
        self.config = dict(channels=channels, variant=variant)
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
        # Do not randomly rescale rotary coordinates at fine-tuning time.
        if not self.is_v2:
            self.encoder.config.pos_embed_rescale = None
            self.encoder.rope_embeddings.config.pos_embed_rescale = None
        self.regions = regions or []
        if self.regions:
            self.config['regions'] = self.regions
            self.region_to_id = {name: i+1 for i, name in enumerate(self.regions)}
            self.region_embedding = nn.Embedding(len(self.regions)+1, 64, padding_idx=0)
            self.region_film = nn.Linear(64, channels*2)
            nn.init.zeros_(self.region_film.weight)
            nn.init.zeros_(self.region_film.bias)
            self.region_bias = nn.Embedding(len(self.regions)+1, 8, padding_idx=0)
            nn.init.zeros_(self.region_bias.weight)
        cnn = resnet34(weights=None)
        if pretrained:
            cnn.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth',
                                           map_location='cpu', weights_only=True))
        self.detail_stem = nn.Sequential(cnn.conv1, cnn.bn1, cnn.relu)
        self.detail4 = nn.Sequential(cnn.maxpool, cnn.layer1)
        self.detail8 = cnn.layer2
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
        self.deep = ResidualUnit(channels)
        self.fuse = nn.ModuleList([Fusion(channels) for _ in range(3)])
        self.to_detail = ConvNormAct(channels, 96)
        self.head = nn.Sequential(ConvNormAct(96 + 64, 96),
                                  nn.Dropout2d(0.1), nn.Conv2d(96, 8, 1))
        self.aux = nn.Sequential(ConvNormAct(channels, 96), nn.Conv2d(96, 8, 1))
        self.register_buffer('sat_mean', torch.tensor([.430, .411, .296])[None, :, None, None])
        self.register_buffer('sat_std', torch.tensor([.213, .156, .143])[None, :, None, None])
        self.register_buffer('cnn_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('cnn_std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, image, region_ids=None):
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
        features = []
        for i, block in enumerate(blocks):
            emb = block(emb) if self.is_v2 else block(emb, position_embeddings=rope)
            if i in (5, 11, 17, 23):
                f = norm(emb)[:, skip:, :]
                features.append(f.transpose(1, 2).reshape(image.shape[0], 1024, eh // patch, ew // patch))
        pyramid = [r(p(f)) for f, p, r in zip(features, self.proj, self.reassemble)]
        if self.is_v2:
            pyramid = [resize(p, (h//stride, w//stride)) for p, stride in zip(pyramid, (4, 8, 16, 32))]
        c2 = self.detail_stem((image - self.cnn_mean) / self.cnn_std)
        c4 = self.detail4(c2)
        c8 = self.detail8(c4)
        pyramid[0] = pyramid[0] + self.detail_proj4(c4)
        pyramid[1] = pyramid[1] + self.detail_proj8(c8)
        y = self.deep(pyramid[3])
        if self.regions:
            if region_ids is None:
                region_ids = torch.zeros(image.shape[0], dtype=torch.long, device=image.device)
            if self.training:
                region_ids = region_ids * (torch.rand(region_ids.shape, device=image.device) > .15)
            scale, shift = self.region_film(self.region_embedding(region_ids)).chunk(2, -1)
            y = y * (1 + .5*scale.tanh()[:, :, None, None]) + shift[:, :, None, None]
        y = self.fuse[0](y, pyramid[2])
        aux = self.aux(y) if self.training else None
        y = self.fuse[1](y, pyramid[1])
        y = self.fuse[2](y, pyramid[0])
        y = resize(self.to_detail(y), c2.shape[-2:])
        logits = resize(self.head(torch.cat([y, c2], 1)), (h, w))
        if self.regions:
            logits = logits + self.region_bias(region_ids)[:, :, None, None]
        return (logits, aux) if self.training else logits


def create_model(pretrained=True, **config):
    if config.get('variant', '').startswith('resnet'):
        from conv_model import ConvSegmenter
        return ConvSegmenter(pretrained=pretrained, **config)
    return DinoSegmenter(pretrained=pretrained, **config)


def load_model(path, device='cuda'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = create_model(pretrained=False, **checkpoint.get('config', {}))
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()
