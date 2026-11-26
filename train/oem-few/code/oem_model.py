"""Satellite-pretrained transformers with a learned dense, multiscale decoder."""
import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from torchvision.models import resnet34, resnet101

BACKBONES = {
    'dinov3': '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',
    'dinov2': '/opt/checkpoints/hf/dinov2-large',
}


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.rank = rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.drop = nn.Dropout(0.05)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.a), self.b)


def conv_norm(cin, cout, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(min(16, cout), cout), nn.GELU())


class Residual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = conv_norm(dim, dim)
        self.conv2 = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, bias=False),
                                   nn.GroupNorm(16, dim))

    def forward(self, x):
        return F.gelu(x + self.conv2(self.conv1(x)))


class DenseDecoder(nn.Module):
    def __init__(self, dim=128, detail=True, feature_dim=1024, pyramid=False, pixel=False):
        super().__init__()
        channels=[feature_dim]*4 if isinstance(feature_dim,int) else feature_dim
        self.proj = nn.ModuleList([conv_norm(c, dim, 1) for c in channels])
        self.refine = nn.ModuleList([Residual(dim) for _ in range(4)])
        if pyramid:
            self.context = nn.Sequential(conv_norm(dim * 5, dim, 1), nn.Conv2d(dim, dim, 1))
            # A new context branch starts with the exact inherited prediction.
            nn.init.zeros_(self.context[-1].weight)
            nn.init.zeros_(self.context[-1].bias)
        self.detail = detail
        if pixel:
            assert detail and feature_dim == 1024
            self.pixel_detail = nn.Sequential(nn.Conv2d(1024, 32 * 49, 1), nn.PixelShuffle(7),
                                              conv_norm(32, 64), nn.Conv2d(64, 64, 1))
            nn.init.zeros_(self.pixel_detail[-1].weight)
            nn.init.zeros_(self.pixel_detail[-1].bias)
        if detail:
            cnn = resnet34(weights=None)
            cnn.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth', map_location='cpu', weights_only=True))
            self.stem = nn.Sequential(cnn.conv1, cnn.bn1, cnn.relu)
            self.layer1 = nn.Sequential(cnn.maxpool, cnn.layer1)
            self.merge4 = conv_norm(dim + 64, dim)
            self.merge2 = nn.Sequential(conv_norm(dim + 64, 64), Residual(64))
            self.classifier = nn.Conv2d(64, 8, 1)
        else:
            self.classifier = nn.Sequential(conv_norm(dim, 64), nn.Dropout2d(0.1), nn.Conv2d(64, 8, 1))

    def forward(self, features, rgb):
        h, w = rgb.shape[-2:]
        sizes = [(max(1, h//s), max(1, w//s)) for s in [4, 8, 16, 32]]
        projected = [F.interpolate(p(f), size=s, mode='bilinear', align_corners=False)
                     for p, f, s in zip(self.proj, features, sizes)]
        coarse = projected[3]
        if hasattr(self, 'context'):
            pooled = [F.interpolate(F.adaptive_avg_pool2d(coarse, size), size=coarse.shape[-2:],
                                    mode='bilinear', align_corners=False) for size in [1, 2, 3, 6]]
            coarse = coarse + self.context(torch.cat([coarse] + pooled, 1))
        x = self.refine[3](coarse)
        for i in [2, 1, 0]:
            x = F.interpolate(x, size=sizes[i], mode='bilinear', align_corners=False)
            x = self.refine[i](x + projected[i])
        if self.detail:
            mean = rgb.new_tensor([.485,.456,.406]).view(1,3,1,1)
            std = rgb.new_tensor([.229,.224,.225]).view(1,3,1,1)
            s2 = self.stem((rgb-mean)/std)
            s4 = self.layer1(s2)
            x = self.merge4(torch.cat([x, F.interpolate(s4, size=x.shape[-2:], mode='bilinear', align_corners=False)], 1))
            x = F.interpolate(x, size=s2.shape[-2:], mode='bilinear', align_corners=False)
            x = self.merge2(torch.cat([x,s2],1))
            if hasattr(self, 'pixel_detail'):
                detail = self.pixel_detail(features[0])
                x = x + detail[:, :, :x.shape[-2], :x.shape[-1]]
        return F.interpolate(self.classifier(x), size=(h,w), mode='bilinear', align_corners=False)


class LinearDecoder(nn.Module):
    def __init__(self, last_only=False, feature_dim=1024):
        super().__init__()
        self.last_only=last_only
        self.dropout=nn.Dropout2d(.1)
        self.classifier=nn.Conv2d(feature_dim if last_only else feature_dim*4,8,1)

    def forward(self, features, rgb):
        f=features[-1] if self.last_only else torch.cat(features,1)
        return F.interpolate(self.classifier(self.dropout(f)),size=rgb.shape[-2:],mode='bilinear',align_corners=False)


class PrototypeDecoder(nn.Module):
    def __init__(self, modes=16):
        super().__init__()
        self.prototypes=nn.Parameter(F.normalize(torch.randn(8,modes,1024),dim=-1))
        self.log_scale=nn.Parameter(torch.tensor(math.log(30.)))
        self.bias=nn.Parameter(torch.zeros(8))

    def forward(self,features,rgb):
        f=F.normalize(features[-1],dim=1)
        w=F.normalize(self.prototypes,dim=-1).reshape(-1,1024,1,1)
        similarities=F.conv2d(f,w).reshape(f.shape[0],8,-1,*f.shape[-2:])
        logits=(similarities*self.log_scale.exp().clamp(5,100)).logsumexp(2)-math.log(self.prototypes.shape[1])
        logits=logits+self.bias[None,:,None,None]
        return F.interpolate(logits,size=rgb.shape[-2:],mode='bilinear',align_corners=False)


class Segmenter(nn.Module):
    def __init__(self, backbone='dinov3', adaptation='frozen', dim=128, detail=True, rank=8, adapt_from=12, decoder='dense', context_size=504, context_grad=True):
        super().__init__()
        self.config = dict(backbone=backbone, adaptation=adaptation, dim=dim, detail=detail, rank=rank, adapt_from=adapt_from, decoder=decoder, context_size=context_size, context_grad=context_grad)
        self.backbone_name = backbone
        self.adaptation = adaptation
        if decoder=='pixel':assert backbone=='dinov2' and detail
        if backbone=='resnet101':
            self.encoder=resnet101(weights=None)
            self.encoder.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet101-cd907fc2.pth',map_location='cpu',weights_only=True))
            self.encoder.fc=nn.Identity()
            self.encoder.requires_grad_(adaptation!='frozen')
            self.patch=32
            self.register_buffer('mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1),persistent=False)
            self.register_buffer('std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1),persistent=False)
            self.decoder=DenseDecoder(dim,detail,[256,512,1024,2048])
            return
        primary='dinov2' if backbone in ('dual','dinov2_ms','dinov2_scene','d2_cnn') else backbone
        self.encoder = AutoModel.from_pretrained(BACKBONES[primary], local_files_only=True, attn_implementation='sdpa')
        self.encoder.requires_grad_(False)
        if backbone=='dual':
            self.encoder_aux=AutoModel.from_pretrained(BACKBONES['dinov3'],local_files_only=True,attn_implementation='sdpa')
            self.encoder_aux.requires_grad_(False)
        elif backbone=='d2_cnn':
            self.encoder_aux=resnet101(weights=None)
            self.encoder_aux.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet101-cd907fc2.pth',map_location='cpu',weights_only=True))
            self.encoder_aux.fc=nn.Identity()
            self.encoder_aux.requires_grad_(False)
        self.patch = 16 if backbone == 'dinov3' else 14
        if backbone == 'dinov3':
            layers = self.encoder.model.layer
            attn_names = ['q_proj', 'v_proj']
            mean, std = [.430,.411,.296], [.213,.156,.143]
        else:
            layers = self.encoder.encoder.layer
            attn_names = ['q_proj','v_proj']
            mean, std = [.485,.456,.406], [.229,.224,.225]
        self.register_buffer('mean', torch.tensor(mean).reshape(1,3,1,1), persistent=False)
        self.register_buffer('std', torch.tensor(std).reshape(1,3,1,1), persistent=False)
        if adaptation == 'lora':
            for layer in layers[adapt_from:]:
                attn = layer.attention
                for name in attn_names:
                    setattr(attn, name, LoRALinear(getattr(attn, name), rank))
        elif adaptation == 'last':
            for layer in layers[adapt_from:]:
                layer.requires_grad_(True)
        if backbone=='dual':
            for layer in self.encoder_aux.model.layer[adapt_from:]:
                if adaptation=='lora':
                    for name in ['q_proj','v_proj']:
                        setattr(layer.attention,name,LoRALinear(getattr(layer.attention,name),rank))
                elif adaptation=='last': layer.requires_grad_(True)
        feature_dim=2048 if backbone in ('dual','dinov2_ms','dinov2_scene') else 1024
        if backbone=='d2_cnn':feature_dim=[1280,1536,2048,3072]
        if decoder in ('dense','pyramid','pixel'): self.decoder=DenseDecoder(dim,detail,feature_dim,pyramid=decoder=='pyramid',pixel=decoder=='pixel')
        elif decoder=='prototype': self.decoder=PrototypeDecoder()
        else: self.decoder=LinearDecoder(last_only=decoder=='linear_last',feature_dim=feature_dim)

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained running statistics on the very small labelled set.
        for m in self.decoder.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        if self.adaptation == 'frozen' or getattr(self,'frozen_inherited',False):
            self.encoder.eval()
            if hasattr(self,'encoder_aux'): self.encoder_aux.eval()
        if self.backbone_name=='d2_cnn':self.encoder_aux.eval()
        return self

    def encode(self, rgb):
        x = (rgb-self.mean)/self.std
        if self.backbone_name=='resnet101':
            x=self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
            x=self.encoder.maxpool(x)
            features=[]
            for layer in [self.encoder.layer1,self.encoder.layer2,self.encoder.layer3,self.encoder.layer4]:
                x=layer(x);features.append(x)
            return features
        h,w = x.shape[-2:]
        x = F.pad(x, (0,-w%self.patch,0,-h%self.patch), mode='reflect')
        ph,pw = x.shape[-2]//self.patch,x.shape[-1]//self.patch
        features = []
        ctx = torch.no_grad() if self.adaptation == 'frozen' or getattr(self,'frozen_inherited',False) else nullcontext()
        with ctx:
            if self.backbone_name == 'dinov3':
                z = self.encoder.embeddings(x)
                pos = self.encoder.rope_embeddings(x)
                for i,layer in enumerate(self.encoder.model.layer):
                    z = layer(z,position_embeddings=pos)
                    if i in (5,11,17,23):
                        f = self.encoder.norm(z)[:,5:]
                        features.append(f.transpose(1,2).reshape(-1,1024,ph,pw))
            else:
                out = self.encoder(pixel_values=x, output_hidden_states=True)
                for i in [6,12,18,24]:
                    f = self.encoder.layernorm(out.hidden_states[i])[:,1:]
                    features.append(f.transpose(1,2).reshape(-1,1024,ph,pw))
                if self.backbone_name=='dinov2_ms':
                    small=F.interpolate(x,scale_factor=.5,mode='bilinear',align_corners=False)
                    sh,sw=small.shape[-2:]
                    small=F.pad(small,(0,-sw%14,0,-sh%14),mode='reflect')
                    sh,sw=small.shape[-2]//14,small.shape[-1]//14
                    coarse=self.encoder(pixel_values=small,output_hidden_states=True)
                    combined=[]
                    for fine,i in zip(features,[6,12,18,24]):
                        f=self.encoder.layernorm(coarse.hidden_states[i])[:,1:]
                        f=f.transpose(1,2).reshape(-1,1024,sh,sw)
                        combined.append(torch.cat([fine,F.interpolate(f,size=(ph,pw),mode='bilinear',align_corners=False)],1))
                    features=combined
            if self.backbone_name=='dual':
                x3=(rgb-rgb.new_tensor([.430,.411,.296])[None,:,None,None])/rgb.new_tensor([.213,.156,.143])[None,:,None,None]
                x3=F.pad(x3,(0,-w%16,0,-h%16),mode='reflect')
                h3,w3=x3.shape[-2]//16,x3.shape[-1]//16
                gy=(torch.arange(ph,device=rgb.device,dtype=rgb.dtype)+.5)*14/(h3*16)*2-1
                gx=(torch.arange(pw,device=rgb.device,dtype=rgb.dtype)+.5)*14/(w3*16)*2-1
                yy,xx=torch.meshgrid(gy,gx,indexing='ij')
                grid=torch.stack([xx,yy],-1)[None].expand(len(rgb),-1,-1,-1)
                z3=self.encoder_aux.embeddings(x3)
                pos3=self.encoder_aux.rope_embeddings(x3)
                aux=[]
                for i,layer in enumerate(self.encoder_aux.model.layer):
                    z3=layer(z3,position_embeddings=pos3)
                    if i in (5,11,17,23):
                        f3=self.encoder_aux.norm(z3)[:,5:].transpose(1,2).reshape(-1,1024,h3,w3)
                        aux.append(F.grid_sample(f3,grid,mode='bilinear',padding_mode='border',align_corners=False))
                features=[torch.cat([a,b],1) for a,b in zip(features,aux)]
            elif self.backbone_name=='d2_cnn':
                with torch.no_grad():
                    cnn=(rgb-self.mean)/self.std
                    cnn=self.encoder_aux.relu(self.encoder_aux.bn1(self.encoder_aux.conv1(cnn)))
                    cnn=self.encoder_aux.maxpool(cnn)
                    aux=[]
                    for layer in [self.encoder_aux.layer1,self.encoder_aux.layer2,self.encoder_aux.layer3,self.encoder_aux.layer4]:
                        cnn=layer(cnn)
                        aux.append(F.interpolate(cnn,size=(ph,pw),mode='bilinear',align_corners=False))
                features=[torch.cat([a,b],1) for a,b in zip(features,aux)]
        return features

    def forward(self, x, context=None, boxes=None, context_features=None):
        features=self.encode(x)
        if self.backbone_name=='dinov2_scene':
            if context_features is None:
                if context is None:context=F.interpolate(x,size=(self.config['context_size'],)*2,mode='bilinear',align_corners=False)
                with nullcontext() if self.config['context_grad'] else torch.no_grad():
                    context_features=self.encode(context)
            if boxes is None:boxes=x.new_tensor([0.,0.,1.,1.])[None].expand(len(x),-1)
            h,w=features[0].shape[-2:]
            yy=(torch.arange(h,device=x.device,dtype=x.dtype)+.5)*self.patch/x.shape[-2]
            xx=(torch.arange(w,device=x.device,dtype=x.dtype)+.5)*self.patch/x.shape[-1]
            gy=boxes[:,0,None]+yy[None]*(boxes[:,2]-boxes[:,0])[:,None]
            gx=boxes[:,1,None]+xx[None]*(boxes[:,3]-boxes[:,1])[:,None]
            grid=torch.stack([gx[:,None,:].expand(-1,h,-1),gy[:,:,None].expand(-1,-1,w)],-1)*2-1
            features=[torch.cat([fine,F.grid_sample(coarse,grid,mode='bilinear',padding_mode='border',align_corners=False)],1)
                      for fine,coarse in zip(features,context_features)]
        return self.decoder(features, x)

    def compact_state(self):
        names = {name for name,p in self.named_parameters() if p.requires_grad}
        return {name:t.detach().cpu() for name,t in self.state_dict().items()
                if not name.startswith(('encoder.','encoder_aux.')) or name in names or self.backbone_name=='resnet101' or getattr(self,'frozen_inherited',False) or (self.backbone_name=='d2_cnn' and name.startswith('encoder_aux.'))}


def load_model(path, device='cuda'):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = Segmenter(**ckpt['config'])
    incompatible = model.load_state_dict(ckpt['model'], strict=False)
    assert not incompatible.unexpected_keys, incompatible.unexpected_keys
    assert all(k.startswith(('encoder.','encoder_aux.')) for k in incompatible.missing_keys), incompatible.missing_keys
    return model.to(device).eval()
