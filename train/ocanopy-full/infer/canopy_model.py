"""Satellite DINOv3 and a four-band convolutional detail branch for height regression."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from torchvision.models import resnet18, resnet50, resnet101

DINO_PATH = '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m/model.safetensors'
RESNET_PATH = '/opt/checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth'


class Attention(nn.Module):
    def __init__(self, dim=1024, heads=16):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).unbind(2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        def rotate(z):
            cos, sin = rope
            p = z[:, :, 5:].float()
            a, d = p.chunk(2, -1)
            p = p * cos + torch.cat((-d, a), -1) * sin
            return torch.cat((z[:, :, :5], p.to(z.dtype)), 2)
        if rope is not None:
            q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(1024, eps=eps)
        self.attn = Attention()
        self.gamma1 = nn.Parameter(torch.ones(1024))
        self.norm2 = nn.LayerNorm(1024, eps=eps)
        self.mlp = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024))
        self.gamma2 = nn.Parameter(torch.ones(1024))

    def forward(self, x, rope):
        x = x + self.attn(self.norm1(x), rope) * self.gamma1
        return x + self.mlp(self.norm2(x)) * self.gamma2


class SatelliteEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.patch = nn.Conv2d(3, 1024, 16, 16)
        self.prefix = nn.Parameter(torch.zeros(1, 5, 1024))
        self.blocks = nn.ModuleList([Block() for _ in range(24)])
        self.norm = nn.LayerNorm(1024, eps=1e-5)
        self.register_buffer('freq', 1 / 100 ** torch.arange(0, 1, 1 / 16), persistent=False)
        self.frozen_blocks = 0
        self.rope_scale = 1.0
        if pretrained:
            s = load_file(DINO_PATH)
            t = {'patch.weight': s['embeddings.patch_embeddings.weight'],
                 'patch.bias': s['embeddings.patch_embeddings.bias'],
                 'prefix': torch.cat((s['embeddings.cls_token'], s['embeddings.register_tokens']), 1),
                 'norm.weight': s['norm.weight'], 'norm.bias': s['norm.bias']}
            for i in range(24):
                a, b = f'layer.{i}.', f'blocks.{i}.'
                t[b+'attn.qkv.weight'] = torch.cat([s[a+f'attention.{j}_proj.weight'] for j in 'qkv'])
                t[b+'attn.qkv.bias'] = torch.cat((s[a+'attention.q_proj.bias'], torch.zeros(1024), s[a+'attention.v_proj.bias']))
                for dst, src in [('attn.proj', 'attention.o_proj'), ('norm1', 'norm1'), ('norm2', 'norm2'),
                                 ('mlp.0', 'mlp.up_proj'), ('mlp.2', 'mlp.down_proj')]:
                    for z in ('weight', 'bias'):
                        t[b+dst+'.'+z] = s[a+src+'.'+z]
                t[b+'gamma1'] = s[a+'layer_scale1.lambda1']
                t[b+'gamma2'] = s[a+'layer_scale2.lambda1']
            self.load_state_dict(t, strict=True)

    def freeze_first(self, n):
        self.frozen_blocks = n
        self.patch.requires_grad_(n == 0)
        self.prefix.requires_grad_(n == 0)
        for i, block in enumerate(self.blocks):
            block.requires_grad_(i >= n)
        self.norm.requires_grad_(n < 24)

    def forward(self, x):
        b, _, height, width = x.shape
        tokens = self.patch(x)
        h, w = tokens.shape[-2:]
        yy = (torch.arange(h, device=x.device, dtype=torch.float32) + .5) / h * 2 - 1
        xx = (torch.arange(w, device=x.device, dtype=torch.float32) + .5) / w * 2 - 1
        coords = torch.stack(torch.meshgrid(yy, xx, indexing='ij'), -1).flatten(0, 1)
        coords = coords * self.rope_scale
        angles = (2 * math.pi * coords[:, :, None] * self.freq[None, None, :]).flatten(1).repeat(1, 2)
        rope = angles.cos(), angles.sin()
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = torch.cat((self.prefix.expand(b, -1, -1).to(tokens.dtype), tokens), 1)
        out = []
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, rope)
            if i in (5, 11, 17, 23):
                out.append(self.norm(tokens[:, 5:]).transpose(1, 2).reshape(b, 1024, h, w))
        return out


class DinoV2Encoder(SatelliteEncoder):
    def __init__(self, pretrained=True):
        nn.Module.__init__(self)
        self.patch = nn.Conv2d(3, 1024, 14, 14)
        self.prefix = nn.Parameter(torch.zeros(1, 1, 1024))
        self.position = nn.Parameter(torch.zeros(1, 1370, 1024))
        self.blocks = nn.ModuleList([Block(eps=1e-6) for _ in range(24)])
        self.norm = nn.LayerNorm(1024, eps=1e-6)
        self.frozen_blocks = 0
        if pretrained:
            s = load_file('/opt/checkpoints/hf/dinov2-large/model.safetensors')
            t = {'patch.weight': s['embeddings.patch_embeddings.projection.weight'],
                 'patch.bias': s['embeddings.patch_embeddings.projection.bias'],
                 'prefix': s['embeddings.cls_token'], 'position': s['embeddings.position_embeddings'],
                 'norm.weight': s['layernorm.weight'], 'norm.bias': s['layernorm.bias']}
            for i in range(24):
                a, b = f'encoder.layer.{i}.', f'blocks.{i}.'
                for suffix in ('weight','bias'):
                    t[b+'attn.qkv.'+suffix] = torch.cat([s[a+f'attention.attention.{j}.'+suffix] for j in ('query','key','value')])
                for dst, src in [('attn.proj', 'attention.output.dense'), ('norm1', 'norm1'), ('norm2', 'norm2'),
                                 ('mlp.0', 'mlp.fc1'), ('mlp.2', 'mlp.fc2')]:
                    for z in ('weight', 'bias'):
                        t[b+dst+'.'+z] = s[a+src+'.'+z]
                t[b+'gamma1'] = s[a+'layer_scale1.lambda1']
                t[b+'gamma2'] = s[a+'layer_scale2.lambda1']
            self.load_state_dict(t, strict=True)

    def forward(self, x):
        b, _, height, width = x.shape
        h, w = height//14, width//14
        tokens = self.patch(x).flatten(2).transpose(1,2)
        tokens = torch.cat((self.prefix.expand(b,-1,-1),tokens),1)
        p = F.interpolate(self.position[:,1:].reshape(1,37,37,1024).permute(0,3,1,2),
                          (h,w),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
        tokens = tokens + torch.cat((self.position[:,:1],p),1)
        out=[]
        for i,block in enumerate(self.blocks):
            tokens=block(tokens,None)
            if i in (5,11,17,23):
                out.append(self.norm(tokens[:,1:]).transpose(1,2).reshape(b,1024,h,w))
        return out


def conv(in_ch, out_ch, stride=1):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
                         nn.GroupNorm(8, out_ch), nn.GELU())


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(conv(channels, channels),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, channels))
    def forward(self, x):
        return F.gelu(x + self.body(x))


class CanopyNet(nn.Module):
    def __init__(self, pretrained=True, channels=128, cnn='resnet18', nir_dino=False, fullres=False, dino='v3', refine_pixels=False, float_output=False):
        super().__init__()
        self.encoder = DinoV2Encoder(pretrained) if dino == 'v2' else SatelliteEncoder(pretrained)
        self.nir_dino, self.fullres, self.refine_pixels = nir_dino, fullres, refine_pixels
        self.float_output = float_output
        if nir_dino:
            old_patch = self.encoder.patch
            self.encoder.patch = nn.Conv2d(4, 1024, old_patch.kernel_size, old_patch.stride)
            with torch.no_grad():
                self.encoder.patch.weight[:, :3].copy_(old_patch.weight)
                self.encoder.patch.weight[:, 3:].zero_()
                self.encoder.patch.bias.copy_(old_patch.bias)
        net = resnet50(weights=None) if cnn == 'resnet50' else resnet18(weights=None)
        if pretrained:
            cnn_path = '/opt/checkpoints/torch/hub/checkpoints/resnet50-11ad3fa6.pth' if cnn == 'resnet50' else RESNET_PATH
            net.load_state_dict(torch.load(cnn_path, map_location='cpu', weights_only=True))
        old = net.conv1
        net.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            net.conv1.weight[:, :3] = old.weight * .75
            net.conv1.weight[:, 3:] = old.weight.mean(1, keepdim=True) * .75
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.stages = nn.ModuleList([nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3, net.layer4])
        self.project = nn.ModuleList([nn.Conv2d(1024, channels, 1) for _ in range(4)])
        cnn_channels = (256, 512, 1024, 2048) if cnn == 'resnet50' else (64, 128, 256, 512)
        self.lateral = nn.ModuleList([nn.Conv2d(c, channels, 1) for c in cnn_channels])
        self.fuse = nn.ModuleList([conv(channels * 2, channels) for _ in range(4)])
        self.refine = nn.ModuleList([Residual(channels) for _ in range(4)])
        self.detail = nn.Sequential(conv(channels + 64, 64), Residual(64))
        self.head = nn.Sequential(conv(64, 32), nn.Conv2d(32, 1, 1))
        if fullres:
            self.head[-1].requires_grad_(False)
            self.pixel_detail = conv(4, 16)
            self.pixel_head = nn.Sequential(conv(48, 32), nn.Conv2d(32, 1, 1))
            nn.init.normal_(self.pixel_head[-1].weight, std=.001)
            nn.init.constant_(self.pixel_head[-1].bias, 1.0)
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.constant_(self.head[-1].bias, 1.0)
        if refine_pixels:
            self.pixel_refiner = nn.Sequential(conv(37,32),conv(32,16),nn.Conv2d(16,1,1))
            nn.init.zeros_(self.pixel_refiner[-1].weight)
            nn.init.zeros_(self.pixel_refiner[-1].bias)
        self.register_buffer('rgb_mean', torch.tensor([.430, .411, .296]).view(1,3,1,1))
        self.register_buffer('rgb_std', torch.tensor([.213, .156, .143]).view(1,3,1,1))
        self.register_buffer('four_mean', torch.tensor([.485, .456, .406, .45]).view(1,4,1,1))
        self.register_buffer('four_std', torch.tensor([.229, .224, .225, .225]).view(1,4,1,1))
        if dino == 'v2':
            self.rgb_mean.copy_(self.four_mean[:, :3])
            self.rgb_std.copy_(self.four_std[:, :3])

    def forward(self, x):
        # Inputs are unnormalised 0..1 RGB + NIR, with spatial sizes divisible by 32.
        if self.nir_dino:
            normed_rgb = (x[:, :3] - self.rgb_mean) / self.rgb_std
            normed_nir = (x[:, 3:] - .45) / .225
            features = self.encoder(torch.cat((normed_rgb, normed_nir), 1))
        else:
            features = self.encoder((x[:, :3] - self.rgb_mean) / self.rgb_std)
        stem = self.stem((x - self.four_mean) / self.four_std)
        cnn, pyramids = stem, []
        for i in range(4):
            cnn = self.stages[i](cnn)
            dino = F.interpolate(self.project[i](features[i]), size=cnn.shape[-2:], mode='bilinear', align_corners=False)
            pyramids.append(self.fuse[i](torch.cat((dino, self.lateral[i](cnn)), 1)))
        y = self.refine[3](pyramids[3])
        for i in (2, 1, 0):
            y = self.refine[i](pyramids[i] + F.interpolate(y, size=pyramids[i].shape[-2:], mode='bilinear', align_corners=False))
        y = F.interpolate(y, size=stem.shape[-2:], mode='bilinear', align_corners=False)
        y = self.detail(torch.cat((y, stem), 1))
        if self.fullres:
            y = F.interpolate(self.head[0](y), size=x.shape[-2:], mode='bilinear', align_corners=False)
            y = torch.cat((y, self.pixel_detail((x-self.four_mean)/self.four_std)), 1)
            if self.float_output:
                y = self.pixel_head[0](y)
                with torch.autocast('cuda',enabled=False):
                    y = self.pixel_head[1](y.float())*10
            else:
                y = self.pixel_head(y)*10
            return y[:, 0]
        if self.refine_pixels:
            features = self.head[0](y)
            base = F.interpolate(self.head[1](features)*10,size=x.shape[-2:],mode='bilinear',align_corners=False).float()
            features = F.interpolate(features,size=x.shape[-2:],mode='bilinear',align_corners=False)
            residual = self.pixel_refiner(torch.cat((features,(x-self.four_mean)/self.four_std,base/10),1)).float()*10
            return (base+residual)[:,0]
        y = self.head(y) * 10
        return F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]


def build_model(architecture='dino_r18', pretrained=True):
    if architecture == 'dino_r18':
        return CanopyNet(pretrained=pretrained)
    if architecture == 'dino_r50_nir':
        return CanopyNet(pretrained=pretrained, cnn='resnet50', nir_dino=True, fullres=True)
    if architecture == 'dino_r50_nir_fp32':
        return CanopyNet(pretrained=pretrained,cnn='resnet50',nir_dino=True,fullres=True,float_output=True)
    if architecture == 'dino_r50_nir_dense':
        model=CanopyNet(pretrained=pretrained,cnn='resnet50',nir_dino=True,fullres=True,float_output=True)
        model.encoder.patch.stride=(8,8)
        model.encoder.patch.padding=(4,4)
        return model
    if architecture == 'dino_r18_refine':
        return CanopyNet(pretrained=pretrained,refine_pixels=True)
    if architecture == 'dino_r18_nir_refine':
        return CanopyNet(pretrained=pretrained,nir_dino=True,refine_pixels=True)
    if architecture == 'dinov2_r18':
        return CanopyNet(pretrained=pretrained, cnn='resnet18', nir_dino=True, dino='v2')
    if architecture == 'dinov2_r18_refine':
        return CanopyNet(pretrained=pretrained,cnn='resnet18',nir_dino=True,dino='v2',refine_pixels=True)
    if architecture == 'cnn_r101':
        return CanopyCNN(pretrained=pretrained)
    if architecture == 'cnn_r101_refine':
        return CanopyCNN(pretrained=pretrained,refine_pixels=True)
    raise ValueError(f'Unknown architecture: {architecture}')


class CanopyCNN(nn.Module):
    """Independent four-band ResNet-101 U-Net model for ensemble diversity."""
    def __init__(self, pretrained=True, channels=160, refine_pixels=False):
        super().__init__()
        self.refine_pixels=refine_pixels
        net=resnet101(weights=None)
        if pretrained:
            net.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet101-cd907fc2.pth',map_location='cpu',weights_only=True))
        old=net.conv1
        net.conv1=nn.Conv2d(4,64,7,2,3,bias=False)
        with torch.no_grad():
            net.conv1.weight[:,:3].copy_(old.weight*.75)
            net.conv1.weight[:,3:].copy_(old.weight.mean(1,keepdim=True)*.75)
        self.stem=nn.Sequential(net.conv1,net.bn1,net.relu)
        self.stages=nn.ModuleList([nn.Sequential(net.maxpool,net.layer1),net.layer2,net.layer3,net.layer4])
        self.lateral=nn.ModuleList([conv(c,channels) for c in (256,512,1024,2048)])
        self.context=nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s),nn.Conv2d(2048,40,1),nn.GELU()) for s in (1,2,3,6)])
        self.context_fuse=conv(channels*2,channels)
        self.refine=nn.ModuleList([Residual(channels) for _ in range(4)])
        self.detail=nn.Sequential(conv(channels+64,64),Residual(64))
        self.head=nn.Sequential(conv(64,32),nn.Conv2d(32,1,1))
        nn.init.normal_(self.head[-1].weight,std=.001)
        nn.init.constant_(self.head[-1].bias,1.)
        if refine_pixels:
            self.pixel_refiner=nn.Sequential(conv(37,32),conv(32,16),nn.Conv2d(16,1,1))
            nn.init.zeros_(self.pixel_refiner[-1].weight)
            nn.init.zeros_(self.pixel_refiner[-1].bias)
        self.register_buffer('four_mean',torch.tensor([.485,.456,.406,.45]).view(1,4,1,1))
        self.register_buffer('four_std',torch.tensor([.229,.224,.225,.225]).view(1,4,1,1))

    def forward(self,x):
        stem=self.stem((x-self.four_mean)/self.four_std)
        p=[]
        z=stem
        for stage,lateral in zip(self.stages,self.lateral):
            z=stage(z)
            p.append(lateral(z))
        context=torch.cat([F.interpolate(branch(z),z.shape[-2:],mode='bilinear',align_corners=False) for branch in self.context],1)
        y=self.refine[3](self.context_fuse(torch.cat((p[3],context),1)))
        for i in (2,1,0):
            y=self.refine[i](p[i]+F.interpolate(y,size=p[i].shape[-2:],mode='bilinear',align_corners=False))
        y=F.interpolate(y,size=stem.shape[-2:],mode='bilinear',align_corners=False)
        y=self.detail(torch.cat((y,stem),1))
        if self.refine_pixels:
            features=self.head[0](y)
            base=F.interpolate(self.head[1](features)*10,size=x.shape[-2:],mode='bilinear',align_corners=False).float()
            features=F.interpolate(features,size=x.shape[-2:],mode='bilinear',align_corners=False)
            residual=self.pixel_refiner(torch.cat((features,(x-self.four_mean)/self.four_std,base/10),1)).float()*10
            return (base+residual)[:,0]
        y=self.head(y)*10
        return F.interpolate(y,size=x.shape[-2:],mode='bilinear',align_corners=False)[:,0]
