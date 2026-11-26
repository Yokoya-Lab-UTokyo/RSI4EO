"""Satellite DINOv3 multi-level height regression with a four-band detail branch."""
import contextlib
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

PRETRAINED = '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'

class LoRALinear(nn.Module):
    def __init__(self,base,rank):
        super().__init__();self.base=base;self.rank=rank
        self.lora_a=nn.Parameter(torch.randn(rank,base.in_features)*.02)
        self.lora_b=nn.Parameter(torch.zeros(base.out_features,rank))
    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.lora_a),self.lora_b)*2.

class Conv(nn.Sequential):
    def __init__(self, ci, co, stride=1):
        super().__init__(nn.Conv2d(ci,co,3,stride,1,bias=False),nn.GroupNorm(8,co),nn.GELU())

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.net=nn.Sequential(nn.GELU(),nn.Conv2d(c,c,3,padding=1,bias=False),nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,c,3,padding=1,bias=False),nn.GroupNorm(8,c))
    def forward(self,x): return x+self.net(x)

class Fusion(nn.Module):
    def __init__(self,c):
        super().__init__();self.res1=Residual(c);self.res2=Residual(c)
    def forward(self,x,skip=None):
        if skip is not None:
            x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)+self.res1(skip)
        return self.res2(x)

class CanopyDINO(nn.Module):
    def __init__(self,pretrained=True, width=128, train_blocks=12, rgb_scale=2.0, detail='conv', lora=0, fullres=False, nir=False, backbone="v3", input_scale=1., normalization="sat", cls_context=False, scene_context=False, ordinal_aux=False):
        super().__init__()
        self.config_dict=dict(width=width, train_blocks=train_blocks, rgb_scale=rgb_scale, detail=detail, lora=lora, fullres=fullres, nir=nir, backbone=backbone, input_scale=input_scale, normalization=normalization, cls_context=cls_context, scene_context=scene_context, ordinal_aux=ordinal_aux)
        self.ordinal_aux=ordinal_aux
        self.scene_context=scene_context
        if scene_context:
            if pretrained:
                self.scene_encoder=AutoModel.from_pretrained(PRETRAINED,local_files_only=True,attn_implementation='sdpa')
            else:
                scene_config=AutoConfig.from_pretrained(PRETRAINED,local_files_only=True)
                scene_config._attn_implementation='sdpa'
                self.scene_encoder=AutoModel.from_config(scene_config)
            self.scene_encoder.rope_embeddings.config.pos_embed_rescale=None
            self.scene_encoder.requires_grad_(False)
            self.scene_mlp=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
            nn.init.zeros_(self.scene_mlp[-1].weight);nn.init.zeros_(self.scene_mlp[-1].bias)
        self.cls_context=cls_context
        if cls_context:
            self.context_mlp=nn.Sequential(nn.Linear(1024,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
            nn.init.zeros_(self.context_mlp[-1].weight);nn.init.zeros_(self.context_mlp[-1].bias)
        self.normalization=normalization
        self.input_scale=input_scale
        self.backbone=backbone
        encoder_path=PRETRAINED if backbone=='v3' else '/opt/checkpoints/hf/dinov2-large'
        self.patch_size=16 if backbone=='v3' else 14
        self.skip=5 if backbone=='v3' else 1
        if pretrained:
            self.encoder=AutoModel.from_pretrained(encoder_path,local_files_only=True,attn_implementation='sdpa')
        else:
            config=AutoConfig.from_pretrained(encoder_path,local_files_only=True)
            config._attn_implementation='sdpa'
            self.encoder=AutoModel.from_config(config)
        if backbone=='v3':self.encoder.rope_embeddings.config.pos_embed_rescale=None
        self.train_blocks=train_blocks
        self.rgb_scale=rgb_scale
        self.detail=detail
        self.fullres=fullres
        self.nir=nir
        if nir:
            self.nir_patch=nn.Conv2d(1,1024,self.patch_size,self.patch_size,bias=False)
            nn.init.zeros_(self.nir_patch.weight)
        self.lora=lora
        if lora:
            for block in self.encoder_layers()[24-train_blocks:]:
                block.attention.q_proj=LoRALinear(block.attention.q_proj,lora)
                block.attention.v_proj=LoRALinear(block.attention.v_proj,lora)
        self.taps=(5,11,17,23)
        self.proj=nn.ModuleList(nn.Conv2d(1024,width,1) for _ in range(4))
        self.resize=nn.ModuleList([nn.ConvTranspose2d(width,width,4,4),nn.ConvTranspose2d(width,width,2,2),nn.Identity(),nn.Conv2d(width,width,3,2,1)])
        self.scratch=nn.ModuleList(nn.Conv2d(width,width,3,padding=1,bias=False) for _ in range(4))
        self.fusions=nn.ModuleList(Fusion(width) for _ in range(4))
        if detail=='resnet34':
            from torchvision.models import resnet34
            resnet=resnet34(weights=None)
            if pretrained:resnet.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth',map_location='cpu',weights_only=True))
            old=resnet.conv1
            resnet.conv1=nn.Conv2d(4,64,7,2,3,bias=False)
            with torch.no_grad():
                resnet.conv1.weight[:,:3].copy_(old.weight)
                resnet.conv1.weight[:,3:].copy_(old.weight.mean(1,keepdim=True)*.1)
            self.cnn_stem=nn.Sequential(resnet.conv1,resnet.bn1,resnet.relu)
            self.cnn4=nn.Sequential(resnet.maxpool,resnet.layer1)
            self.cnn8=resnet.layer2
            self.cnn16=resnet.layer3
            self.cnn2_proj=nn.Conv2d(64,32,1)
            self.cnn8_proj=nn.Conv2d(128,width,1)
            self.cnn16_proj=nn.Conv2d(256,width,1)
        self.detail2=nn.Sequential(Conv(4,32,2),Conv(32,32))
        self.detail4=nn.Sequential(Conv(32,64,2),Conv(64,64))
        self.join4=nn.Sequential(Conv(width+64,width),Residual(width))
        self.join2=nn.Sequential(Conv(width+32,64),Residual(64))
        self.head=nn.Sequential(Conv(64,32),nn.Conv2d(32,1,1))
        nn.init.constant_(self.head[-1].bias,1.0)
        if ordinal_aux:
            self.ordinal_head=nn.Conv2d(32,61,1)
            nn.init.zeros_(self.ordinal_head.weight);nn.init.zeros_(self.ordinal_head.bias)
        if fullres:
            self.refine1=nn.Sequential(Conv(36,32),Residual(32),nn.Conv2d(32,1,1))
            nn.init.zeros_(self.refine1[-1].weight);nn.init.zeros_(self.refine1[-1].bias)
        self.register_buffer('rgb_mean',torch.tensor([.430,.411,.296] if backbone=='v3' else [.485,.456,.406])[None,:,None,None])
        self.register_buffer('rgb_std',torch.tensor([.213,.156,.143] if backbone=='v3' else [.229,.224,.225])[None,:,None,None])
        self.register_buffer('raw_mean',torch.tensor([.136,.164,.148,.422])[None,:,None,None])
        self.register_buffer('raw_std',torch.tensor([.09,.08,.07,.12])[None,:,None,None])
        self.set_train_blocks(train_blocks)

    def encoder_layers(self):
        return self.encoder.model.layer if self.backbone=='v3' else self.encoder.encoder.layer

    def encoder_norm(self):
        return self.encoder.norm if self.backbone=='v3' else self.encoder.layernorm

    def set_train_blocks(self,n):
        self.train_blocks=n
        self.encoder.requires_grad_(False)
        if n:
            for block in self.encoder_layers()[24-n:]:
                if not self.lora:block.requires_grad_(True)
                else:
                    for name,p in block.named_parameters():
                        if 'lora_' in name:p.requires_grad_(True)
            self.encoder_norm().requires_grad_(True)

    def encode(self,x):
        if self.normalization=='dataset':
            mean=x.new_tensor([.1362896086,.1636890378,.1482168629])[None,:,None,None]
            std=x.new_tensor([.1096107693,.0971601160,.0807543064])[None,:,None,None]
            rgb=(x[:,:3]-mean)/std
        else:
            rgb=(x[:,:3]*self.rgb_scale-self.rgb_mean)/self.rgb_std
        ph,pw=x.shape[-2]//self.patch_size,x.shape[-1]//self.patch_size
        feats=[]
        # Frozen early layers do not need a backward graph.
        with torch.no_grad():
            hidden=self.encoder.embeddings(rgb)
            rope=self.encoder.rope_embeddings(rgb) if self.backbone=='v3' else None
        if self.nir:
            nf=self.nir_patch((x[:,3:4]-.422)/.12).flatten(2).transpose(1,2)
            hidden=hidden+F.pad(nf,(0,0,self.skip,0))
        for i,block in enumerate(self.encoder_layers()):
            ctx=torch.no_grad() if i < 24-self.train_blocks and not self.nir else contextlib.nullcontext()
            with ctx:
                hidden=block(hidden,position_embeddings=rope) if self.backbone=='v3' else block(hidden)
            if i in self.taps:
                feat=self.encoder_norm()(hidden)[:,self.skip:].transpose(1,2).reshape(x.shape[0],1024,ph,pw)
                feats.append(feat)
        return (feats,self.encoder_norm()(hidden)[:,0]) if self.cls_context else feats

    @torch.no_grad()
    def encode_scene(self,x):
        self.scene_encoder.eval()
        x=F.pad(x,(0,-x.shape[-1]%32,0,-x.shape[-2]%32),mode='reflect')
        mean=x.new_tensor([.430,.411,.296])[None,:,None,None]
        std=x.new_tensor([.213,.156,.143])[None,:,None,None]
        return self.scene_encoder(pixel_values=(x[:,:3]*2.-mean)/std).last_hidden_state[:,0]

    def forward(self,x,scene_embedding=None,return_aux=False):
        if return_aux and not self.ordinal_aux:raise ValueError('No auxiliary height classifier was configured')
        if self.scene_context and scene_embedding is None:scene_embedding=self.encode_scene(x)
        if self.input_scale!=1:
            size=x.shape[-2:]
            scaled=tuple(int(round(s*self.input_scale/32))*32 for s in size)
            x=F.interpolate(x,size=scaled,mode='bilinear',align_corners=False)
            result=self.forward_core(x,scene_embedding,return_aux)
            y=result[0] if return_aux else result
            y=F.interpolate(y[:,None],size=size,mode='bilinear',align_corners=False)[:,0]
            return (y,result[1]) if return_aux else y
        return self.forward_core(x,scene_embedding,return_aux)

    def forward_core(self,x,scene_embedding=None,return_aux=False):
        # Input is 4 bands in [0,1]; output is metres.
        feats=self.encode(x)
        if self.cls_context:feats,context=feats
        maps=[c(r(p(f))) for f,p,r,c in zip(feats,self.proj,self.resize,self.scratch)]
        if self.backbone=='v2':
            maps=[F.interpolate(m,size=(x.shape[-2]//s,x.shape[-1]//s),mode='bilinear',align_corners=False) for m,s in zip(maps,[4,8,16,32])]
        if self.detail=='resnet34':
            normalized=(x-self.raw_mean)/self.raw_std
            c2=self.cnn_stem(normalized);d4=self.cnn4(c2);c8=self.cnn8(d4);c16=self.cnn16(c8)
            maps[1]=maps[1]+self.cnn8_proj(c8)
            maps[2]=maps[2]+self.cnn16_proj(c16)
            d2=self.cnn2_proj(c2)
        else:
            d2=self.detail2((x-self.raw_mean)/self.raw_std)
            d4=self.detail4(d2)
        y=self.fusions[3](maps[3])
        for i in (2,1,0): y=self.fusions[i](y,maps[i])
        y=self.join4(torch.cat([y,d4],1))
        y=F.interpolate(y,size=d2.shape[-2:],mode='bilinear',align_corners=False)
        y=self.join2(torch.cat([y,d2],1))
        base=self.head[0](y)
        if self.cls_context:
            gain,bias=self.context_mlp(context).chunk(2,dim=1)
            base=base*(1+gain[:,:,None,None])+bias[:,:,None,None]
        if self.scene_context:
            gain,bias=self.scene_mlp(scene_embedding).chunk(2,dim=1)
            base=base*(1+gain[:,:,None,None])+bias[:,:,None,None]
        auxiliary=self.ordinal_head(base) if return_aux else None
        y=F.interpolate(self.head[1](base),size=x.shape[-2:],mode='bilinear',align_corners=False)
        if self.fullres:
            base=F.interpolate(base,size=x.shape[-2:],mode='bilinear',align_corners=False)
            y=y+self.refine1(torch.cat([base,(x-self.raw_mean)/self.raw_std],1))
        y=y[:,0]*10.0
        return (y,auxiliary) if return_aux else y

    def optim_groups(self,lr,encoder_lr):
        groups=[{'params':[p for n,p in self.named_parameters() if p.requires_grad and not n.startswith(('encoder.','ordinal_head.'))],'lr':lr},
                {'params':[p for n,p in self.named_parameters() if p.requires_grad and n.startswith('encoder.')],'lr':encoder_lr}]
        if self.ordinal_aux:groups.append({'params':list(self.ordinal_head.parameters()),'lr':lr*10.})
        return groups
