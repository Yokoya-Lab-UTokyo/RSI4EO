"""Satellite foundation features with multimodal, full-resolution refinement."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet34

EVENTS = ['bata-explosion', 'beirut-explosion', 'congo-volcano', 'haiti-earthquake',
          'hawaii-wildfire', 'la_palma-volcano', 'libya-flood', 'marshall-wildfire',
          'mexico-hurricane', 'morocco-earthquake', 'myanmar-hurricane',
          'noto-earthquake', 'turkey-earthquake', 'ukraine-conflict']


class Conv(nn.Sequential):
    def __init__(self, ci, co, k=3):
        super().__init__(nn.Conv2d(ci, co, k, padding=k//2, bias=False),
                         nn.GroupNorm(min(16, co), co), nn.SiLU(inplace=True))


class ResEncoder(nn.Module):
    def __init__(self, depth=18, pretrained=True):
        super().__init__()
        r = resnet18(weights=None) if depth == 18 else resnet34(weights=None)
        if pretrained:
            path = '/opt/checkpoints/torch/hub/checkpoints/' + (
                'resnet18-f37072fd.pth' if depth == 18 else 'resnet34-b627a593.pth')
            r.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.stages = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])

    def forward(self, x):
        x = self.stem(x)
        feats = [x]
        x = self.pool(x)
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats


class SwinSarEncoder(nn.Module):
    """A window-attention SAR pyramid with the decoder's existing channel widths."""
    def __init__(self,pretrained=True):
        super().__init__()
        from torchvision.models import swin_t
        net=swin_t(weights=None)
        if pretrained:
            net.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/swin_t-704ceda3.pth',map_location='cpu',weights_only=True))
        self.net=net.features
        self.stem=ResEncoder(18,pretrained).stem
        self.adapters=nn.ModuleList([Conv(ci,co,1) for ci,co in zip([96,192,384,768],[64,128,256,512])])
    def forward(self,x):
        result=[self.stem(x)]
        for i,block in enumerate(self.net):
            x=block(x)
            if i in (1,3,5,7):result.append(self.adapters[(i-1)//2](x.permute(0,3,1,2)))
        return result


class MambaSarEncoder(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        import sys
        from types import SimpleNamespace
        if '/opt/reference/ChangeMamba' not in sys.path:sys.path.insert(0,'/opt/reference/ChangeMamba')
        from changedetection.configs.config import get_config
        from changedetection.script.script_utils import get_vssm_kwargs
        from changedetection.models.builders import build_backbone
        config=get_config(SimpleNamespace(cfg='/opt/reference/ChangeMamba/changedetection/configs/vssm1/vssm_tiny_224_0229flex.yaml',opts=None))
        checkpoint='/opt/checkpoints/vmamba/vssm_tiny_0230_ckpt_epoch_262.pth' if pretrained else None
        config_args=get_vssm_kwargs(config)
        # The supplied 0230 weights contain five blocks in stage three.
        config_args['depths']=[2,2,5,2]
        self.net=build_backbone(pretrained=checkpoint,**config_args)
        if pretrained:
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
            self.net.outnorm3.load_state_dict({'weight':state['classifier.norm.weight'],'bias':state['classifier.norm.bias']})
        self.stem=ResEncoder(18,pretrained).stem
        self.adapters=nn.ModuleList([Conv(ci,co,1) for ci,co in zip(self.net.dims,[64,128,256,512])])
    def forward(self,x):
        return [self.stem(x)]+[adapter(f) for adapter,f in zip(self.adapters,self.net(x))]


class AdvancedNet(nn.Module):
    def __init__(self, tune_dino=0, use_dino=True, event_dim=16, pretrained=True, sar_dino=False,
                 factorized=False, damage_sar_only=False, freeze_cnn=False, dropout=0., aligned=False,
                 freeze_sar=False, adapted_sar=False, dino_difference=False, linear_damage=False,
                 tune_sar_dino=0, localization_only=False, foundation='v3', match_radius=0, sar_backbone='resnet', expected_sar=False, sar_foundation='v3', **kwargs):
        super().__init__()
        self.use_dino = use_dino
        self.tune_dino = tune_dino
        self.event_dim = event_dim
        self.sar_dino = sar_dino
        self.factorized = factorized
        self.damage_sar_only = damage_sar_only
        self.aligned = aligned
        self.adapted_sar=adapted_sar
        self.dino_difference=dino_difference
        self.linear_damage=linear_damage
        self.tune_sar_dino=tune_sar_dino
        self.localization_only=localization_only
        self.foundation=foundation
        self.sar_foundation=sar_foundation
        self.match_radius=match_radius
        self.expected_sar=expected_sar
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])
        self.register_buffer('dmean', torch.tensor([.430,.411,.296])[None,:,None,None])
        self.register_buffer('dstd', torch.tensor([.213,.156,.143])[None,:,None,None])
        if use_dino:
            from transformers import AutoModel
            from transformers.utils import logging
            logging.disable_progress_bar()
            self.dino = AutoModel.from_pretrained(
                '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m' if foundation=='v3' else '/opt/checkpoints/hf/dinov2-large',
                local_files_only=True, attn_implementation='sdpa')
            self.dino.requires_grad_(False)
            if tune_dino:
                layers=self.dino.model.layer if foundation=='v3' else self.dino.encoder.layer
                for layer in layers[-tune_dino:]:
                    layer.requires_grad_(True)
                (self.dino.norm if foundation=='v3' else self.dino.layernorm).requires_grad_(True)
            self.dproj = nn.ModuleList([Conv(1024, c, 1) for c in [64,128,192,256]])
            if sar_dino:
                self.sproj = nn.ModuleList([Conv(1024,c,1) for c in [64,128,192,256]])
                if adapted_sar:
                    self.sdino=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov2-large' if sar_foundation=='v2' else '/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',
                         local_files_only=True,attn_implementation='sdpa')
                    self.sdino.requires_grad_(False)
                    if tune_sar_dino:
                        layers=self.sdino.encoder.layer if sar_foundation=='v2' else self.sdino.model.layer
                        for layer in layers[-tune_sar_dino:]:layer.requires_grad_(True)
                        (self.sdino.layernorm if sar_foundation=='v2' else self.sdino.norm).requires_grad_(True)
                if dino_difference:
                    self.change_proj=Conv(1024,64,1)
                    self.register_buffer('feature_center',torch.zeros(1,1024,1,1))
                if linear_damage:
                    self.linear_clf=nn.Sequential(nn.Conv2d(2048,128,1),nn.GELU(),
                        nn.Dropout2d(.35),nn.Conv2d(128,3,1))
        self.opt = ResEncoder(18, pretrained)
        if sar_backbone=='resnet':self.sar=ResEncoder(34,pretrained)
        elif sar_backbone=='swin':self.sar=SwinSarEncoder(pretrained)
        elif sar_backbone=='mamba':self.sar=MambaSarEncoder(pretrained)
        else:raise ValueError(sar_backbone)
        if freeze_cnn:
            self.opt.requires_grad_(False)
            self.sar.requires_grad_(False)
        if freeze_sar:self.sar.requires_grad_(False)
        self.drop=nn.Dropout2d(dropout)
        if expected_sar:
            if not use_dino or foundation!='v3' or localization_only:
                raise ValueError('Expected SAR features require the optical DINOv3 dense model')
            from expected_sar import ExpectedSar
            self.expected_head=ExpectedSar().requires_grad_(False)
            self.expected_proj=Conv(768,64,1)
        if aligned:
            self.align_head=nn.Sequential(Conv(768,384),nn.Conv2d(384,1024,1))
            self.align_head.requires_grad_(False)
            self.align_proj=Conv(1024,64,1)
        self.event = nn.Embedding(len(EVENTS), event_dim) if event_dim else None
        widths = [64, 128, 192, 256]
        self.fuse = nn.ModuleList()
        for i, (c,w) in enumerate(zip([64,128,256,512],widths)):
            ci = 2*c + ([64,128,192,256][i] if use_dino else 0)
            if use_dino and sar_dino:
                ci += [64,128,192,256][i]
            if aligned:ci+=65
            if dino_difference:ci+=65
            if expected_sar:ci+=66
            if i >= 2:
                ci += event_dim
            self.fuse.append(nn.Sequential(Conv(ci,w,1),Conv(w,w)))
        self.up16 = nn.Sequential(Conv(256+192,192),Conv(192,192))
        self.up8 = nn.Sequential(Conv(192+128,128),Conv(128,128))
        self.up4 = nn.Sequential(Conv(128+64,96),Conv(96,96))
        self.up2 = nn.Sequential(Conv(96+128,64),Conv(64,64))
        self.up1 = nn.Sequential(Conv(64+4,32),Conv(32,32))
        self.head = nn.Conv2d(32,4,1)
        self.aux = nn.Conv2d(96,4,1)
        self.building = nn.Conv2d(96,1,1)
        if factorized:
            self.loc_fuse=nn.ModuleList([nn.Sequential(Conv(c+(d if use_dino else 0),w,1),Conv(w,w))
                for c,d,w in zip([64,128,256,512],[64,128,192,256],widths)])
            self.loc16=nn.Sequential(Conv(256+192,192),Conv(192,192))
            self.loc8=nn.Sequential(Conv(192+128,128),Conv(128,128))
            self.loc4=nn.Sequential(Conv(128+64,96),Conv(96,96))
            self.loc2=nn.Sequential(Conv(96+64,64),Conv(64,64))
            self.loc1=nn.Sequential(Conv(64+3,32),Conv(32,32),nn.Conv2d(32,1,1))
        if kwargs.get('decoder_bn',False):
            for module in self.modules():
                if isinstance(module,Conv):
                    channels=module[1].num_channels
                    module[1]=nn.BatchNorm2d(channels,momentum=.05)

    def train(self, mode=True):
        super().train(mode)
        if self.use_dino:
            self.dino.eval()
        if self.adapted_sar:self.sdino.eval()
        if self.expected_sar:self.expected_head.eval()
        # Fixed population statistics avoid dependence on a tiny batch's event mix.
        for m in [self.opt,self.sar]:
            for sub in m.modules():
                if isinstance(sub,nn.BatchNorm2d):
                    sub.eval()
        return self

    def dino_features(self, opt, encoder=None):
        encoder=self.dino if encoder is None else encoder
        v2=(self.foundation=='v2' and encoder is self.dino) or (self.adapted_sar and self.sar_foundation=='v2' and encoder is self.sdino)
        if v2:
            size=[int(round(n/14))*14 for n in opt.shape[-2:]]
            z=F.interpolate(opt,size=size,mode='bilinear',align_corners=False)
            z=(z-self.mean)/self.std
        else:z = (opt-self.dmean)/self.dstd
        trainable=(self.tune_dino and encoder is self.dino) or (self.adapted_sar and self.tune_sar_dino and encoder is self.sdino)
        if trainable:
            out = encoder(pixel_values=z,output_hidden_states=True)
        else:
            with torch.no_grad():
                out = encoder(pixel_values=z,output_hidden_states=True)
        patch=14 if v2 else 16;skip=1 if v2 else 5
        h,w=z.shape[-2]//patch,z.shape[-1]//patch
        norm=encoder.layernorm if v2 else encoder.norm
        return [norm(out.hidden_states[i])[:,skip:].transpose(1,2).reshape(-1,1024,h,w)
                for i in [6,12,18,24]]

    def forward(self, x, event, dino_feats=None, auxiliary=False):
        opt = x[:,:3]
        # The three SAR views keep absolute amplitude, local contrast and texture.
        sar = x[:,3:4]
        mu = sar.mean((-2,-1),keepdim=True)
        sd = sar.std((-2,-1),keepdim=True).clamp_min(.06)
        sn = ((sar-mu)/sd*.20+.45).clamp(0,1)
        sm = F.avg_pool2d(sar,5,stride=1,padding=2)
        so = torch.cat([sar,sn,sm],1)
        po = self.opt((opt-self.mean)/self.std)
        ps = None if self.localization_only else self.sar((so-self.mean)/self.std)
        if self.use_dino:
            if dino_feats is None:
                dino_feats = self.dino_features(opt)
            ds = [p(f) for p,f in zip(self.dproj,dino_feats)]
            if self.aligned:
                pred=self.align_head(torch.cat([F.avg_pool2d(ps[3],2),ps[4]],1))
                target=F.avg_pool2d(dino_feats[-1],2)
                pn=F.normalize(pred.float(),dim=1);tn=F.normalize(target.float(),dim=1)
                delta=self.align_proj((pn-tn).abs().to(pred.dtype))
                delta=torch.cat([delta,(1-(pn*tn).sum(1,keepdim=True)).to(delta.dtype)],1)
            if self.sar_dino:
                sf = self.dino_features(so,self.sdino if self.adapted_sar else self.dino)
                ss = [p(f) for p,f in zip(self.sproj,sf)]
                if self.dino_difference:
                    pn=F.normalize(sf[-1].float()-self.feature_center,dim=1)
                    tn=F.normalize(dino_feats[-1].float()-self.feature_center,dim=1)
                    if self.match_radius:
                        radius=self.match_radius;kernel=2*radius+1
                        b,c,h,w=pn.shape
                        neighbours=F.unfold(pn,kernel_size=kernel,padding=radius).reshape(b,c,kernel*kernel,h,w)
                        corr=(neighbours*tn[:,:,None]).sum(1)
                        coords=torch.arange(-radius,radius+1,device=pn.device)
                        yy,xx=torch.meshgrid(coords,coords,indexing='ij')
                        penalty=.015*(xx.square()+yy.square()).reshape(1,-1,1,1)
                        attention=((corr-penalty)/.05).softmax(1)
                        matched=(neighbours*attention[:,None]).sum(2)
                        pn=F.normalize(.5*pn+.5*matched,dim=1)
                    diff=self.change_proj((pn-tn).abs().to(sf[-1].dtype))
                    diff=torch.cat([diff,(1-(pn*tn).sum(1,keepdim=True)).to(diff.dtype)],1)
        if self.expected_sar:
            expected=self.expected_head(dino_feats,event)
            normalized=[(F.normalize(a.float(),dim=1),F.normalize(b.float(),dim=1)) for a,b in zip(expected,ps[3:])]
            fine,coarse=normalized
            resize=lambda z:F.interpolate(z,size=fine[0].shape[-2:],mode='bilinear',align_corners=False)
            differences=torch.cat([(fine[0]-fine[1]).abs(),resize((coarse[0]-coarse[1]).abs())],1)
            projected=self.expected_proj(differences.to(expected[0].dtype))
            fine_distance=1-(fine[0]*fine[1]).sum(1,keepdim=True)
            coarse_distance=resize(1-(coarse[0]*coarse[1]).sum(1,keepdim=True))
            expected_delta=torch.cat([projected,fine_distance.to(projected.dtype),coarse_distance.to(projected.dtype)],1)
        ev = self.event(event)[:,:,None,None] if self.event_dim else None
        up = lambda a,b: F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False)
        if self.factorized:
            lf=[]
            for i in range(4):
                parts=[po[i+1]]
                if self.use_dino:parts.append(up(ds[i],po[i+1]))
                lf.append(self.loc_fuse[i](torch.cat(parts,1)))
            l=self.loc16(torch.cat([up(lf[3],lf[2]),lf[2]],1))
            l=self.loc8(torch.cat([up(l,lf[1]),lf[1]],1))
            l4=self.loc4(torch.cat([up(l,lf[0]),lf[0]],1))
            l=self.loc2(torch.cat([up(l4,po[0]),po[0]],1))
            loc=self.loc1(torch.cat([up(l,opt),opt],1))
            if self.localization_only:
                logits=torch.cat([F.logsigmoid(-loc.float()),F.logsigmoid(loc.float()),
                                   torch.full_like(loc.float(),-30),torch.full_like(loc.float(),-30)],1)
                if auxiliary:
                    aux=F.interpolate(logits,size=l4.shape[-2:],mode='bilinear',align_corners=False)
                    return logits,aux,self.building(l4)
                return logits
        if self.damage_sar_only:
            po=[torch.zeros_like(f) for f in po]
            if self.use_dino:ds=[torch.zeros_like(f) for f in ds]
        fused = []
        for i in range(4):
            size = po[i+1].shape[-2:]
            parts = [po[i+1],ps[i+1]]
            if self.use_dino:
                parts.append(F.interpolate(ds[i],size=size,mode='bilinear',align_corners=False))
                if self.sar_dino:
                    parts.append(F.interpolate(ss[i],size=size,mode='bilinear',align_corners=False))
            if self.aligned:
                parts.append(F.interpolate(delta,size=size,mode='bilinear',align_corners=False))
            if self.dino_difference:
                parts.append(F.interpolate(diff,size=size,mode='bilinear',align_corners=False))
            if self.expected_sar:
                parts.append(F.interpolate(expected_delta,size=size,mode='bilinear',align_corners=False))
            if i>=2 and ev is not None:
                parts.append(ev.expand(-1,-1,*size))
            fused.append(self.drop(self.fuse[i](torch.cat(parts,1))))
        f = self.up16(torch.cat([up(fused[3],fused[2]),fused[2]],1))
        f = self.up8(torch.cat([up(f,fused[1]),fused[1]],1))
        f4 = self.up4(torch.cat([up(f,fused[0]),fused[0]],1))
        f = self.up2(torch.cat([up(f4,po[0]),po[0],ps[0]],1))
        raw=x if not self.damage_sar_only else torch.cat([torch.zeros_like(opt),sar],1)
        f = self.up1(torch.cat([up(f,x),raw],1))
        logits = self.head(f)
        if self.linear_damage:
            lp=self.linear_clf(torch.cat([pn-tn,pn],1).to(sf[-1].dtype))
            ld=up(lp,x).float()
        if self.factorized:
            damage=ld if self.linear_damage else logits[:,1:].float()
            logits=torch.cat([F.logsigmoid(-loc.float()),F.logsigmoid(loc.float())+F.log_softmax(damage,dim=1)],1)
        if auxiliary:
            aux=F.interpolate(logits,size=f4.shape[-2:],mode='bilinear',align_corners=False) if self.linear_damage else self.aux(f4)
            return logits, aux, self.building(l4 if self.factorized else f4)
        return logits


def small_state_dict(model):
    # Frozen foundation weights are available at the same path at inference time.
    trained = {k for k,v in model.named_parameters() if v.requires_grad}
    if model.tune_dino:
        layerprefix='dino.encoder.layer.' if model.foundation=='v2' else 'dino.model.layer.'
        normprefix='dino.layernorm.' if model.foundation=='v2' else 'dino.norm.'
        prefixes=tuple(f'{layerprefix}{i}.' for i in range(24-model.tune_dino,24))+(normprefix,)
        trained.update(k for k in model.state_dict() if k.startswith(prefixes))
    return {k:v.detach().cpu() for k,v in model.state_dict().items()
            if not k.startswith('dino.') or k in trained}
