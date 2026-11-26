"""Optical/SAR multiscale network with an optional satellite DINOv3 branch."""
import torch
import math
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34,resnet50,resnet101,swin_t

CKPT='/opt/checkpoints/torch/hub/checkpoints/'

def resize(x,size): return F.interpolate(x,size=size,mode='bilinear',align_corners=False)

def box_mean(x,k):
    return F.avg_pool2d(F.avg_pool2d(x,(k,1),1,(k//2,0)),(1,k),1,(0,k//2))

class Conv(nn.Sequential):
    def __init__(self,ci,co,k=3):
        super().__init__(nn.Conv2d(ci,co,k,padding=k//2,bias=False),nn.BatchNorm2d(co),nn.SiLU(inplace=True))

class ResBlock(nn.Module):
    def __init__(self,ci,co):
        super().__init__(); self.a=Conv(ci,co); self.b=nn.Sequential(nn.Conv2d(co,co,3,padding=1,bias=False),nn.BatchNorm2d(co)); self.skip=nn.Conv2d(ci,co,1,bias=False) if ci!=co else nn.Identity()
    def forward(self,x):return F.silu(self.b(self.a(x))+self.skip(x),inplace=True)

class LocalCrossAttention(nn.Module):
    """Let each optical location gather nearby SAR features despite layover."""
    def __init__(self,opt_channels,sar_channels,out_channels,kernel=9):
        super().__init__();self.kernel=kernel;self.heads=4;self.dim=64
        self.query=nn.Conv2d(opt_channels,self.dim,1)
        self.key=nn.Conv2d(sar_channels,self.dim,1)
        self.value=nn.Conv2d(sar_channels,self.dim,1)
        self.output=Conv(self.dim,out_channels,1)
        self.position=nn.Parameter(torch.zeros(self.heads,kernel*kernel))
        self.gain=nn.Parameter(torch.tensor(.1))
    def forward(self,opt,sar,position_bias=None):
        n,_,h,w=opt.shape;k=self.kernel;heads=self.heads;d=self.dim//heads
        q=self.query(opt).reshape(n,heads,d,h,w)
        key=F.unfold(self.key(sar),k,padding=k//2).reshape(n,heads,d,k*k,h,w)
        value=F.unfold(self.value(sar),k,padding=k//2).reshape(n,heads,d,k*k,h,w)
        attention=(torch.einsum('bhcxy,bhckxy->bhkxy',q,key)*(d**-.5)).float()+self.position[None,:,:,None,None]
        if position_bias is not None:attention=attention+position_bias
        attention=attention.softmax(2).to(value.dtype)
        out=torch.einsum('bhkxy,bhckxy->bhcxy',attention,value).reshape(n,self.dim,h,w)
        return self.gain.tanh()*self.output(out)

class Encoder(nn.Module):
    def __init__(self,kind='r34',pretrained=True):
        super().__init__()
        self.kind=kind
        if kind=='vmamba':
            import sys
            from types import SimpleNamespace
            if '/opt/reference/ChangeMamba' not in sys.path:sys.path.insert(0,'/opt/reference/ChangeMamba')
            from changedetection.configs.config import get_config
            from changedetection.script.script_utils import get_vssm_kwargs
            from changedetection.models.builders import build_backbone
            cfg=get_config(SimpleNamespace(cfg='/opt/reference/ChangeMamba/changedetection/configs/vssm1/vssm_tiny_224_0229flex.yaml',opts=None))
            kwargs=get_vssm_kwargs(cfg)
            # The supplied 0230 checkpoint contains five blocks in stage three.
            kwargs['depths']=[2,2,5,2]
            path='/opt/checkpoints/vmamba/vssm_tiny_0230_ckpt_epoch_262.pth'
            self.features=build_backbone(pretrained=path if pretrained else None,**kwargs)
            if pretrained:
                state=torch.load(path,map_location='cpu',weights_only=False)['model']
                self.features.outnorm3.load_state_dict({'weight':state['classifier.norm.weight'],'bias':state['classifier.norm.bias']})
            self.shallow=nn.Sequential(nn.Conv2d(3,48,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(48),nn.SiLU(inplace=True))
            self.channels=[48,96,192,384,768]
            return
        if kind=='swin':
            n=swin_t(weights=None)
            if pretrained:n.load_state_dict(torch.load(CKPT+'swin_t-704ceda3.pth',map_location='cpu',weights_only=True))
            self.features=n.features
            self.shallow=nn.Sequential(nn.Conv2d(3,48,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(48),nn.SiLU(inplace=True))
            self.channels=[48,96,192,384,768]
            return
        builders={'r34':resnet34,'r50':resnet50,'r101':resnet101}
        files={'r34':'resnet34-b627a593.pth','r50':'resnet50-11ad3fa6.pth','r101':'resnet101-cd907fc2.pth'}
        n=builders[kind](weights=None)
        if pretrained:n.load_state_dict(torch.load(CKPT+files[kind],map_location='cpu',weights_only=True))
        self.stem=nn.Sequential(n.conv1,n.bn1,n.relu);self.pool=n.maxpool
        self.stages=nn.ModuleList([n.layer1,n.layer2,n.layer3,n.layer4])
        self.channels=[64,64,128,256,512] if kind=='r34' else [64,256,512,1024,2048]
    def forward(self,x):
        if self.kind=='vmamba':return [self.shallow(x)]+self.features(x)
        if self.kind=='swin':
            f=[self.shallow(x)]
            for i,layer in enumerate(self.features):
                x=layer(x)
                if i in [1,3,5,7]:f.append(x.permute(0,3,1,2).contiguous(memory_format=torch.channels_last))
            return f
        x=self.stem(x);f=[x];x=self.pool(x)
        for s in self.stages:x=s(x);f.append(x)
        return f

class BrightNet(nn.Module):
    def __init__(self,dino=True,kind='r34',train_dino=6,pretrained=True,events=14,geo=False,sar_norm=False,geo_min=.5,geo_prior=False,geo_strength=1.,prior_width=128,sar_dino=0,cross_attn=False,dino_version=3,optical_only=False,event_film=False,sar_kind=None,dino_pyramid=False):
        super().__init__();self.config=dict(dino=dino,kind=kind,train_dino=train_dino,events=events,geo=geo,sar_norm=sar_norm,geo_min=geo_min,geo_prior=geo_prior,geo_strength=geo_strength,prior_width=prior_width,sar_dino=sar_dino,cross_attn=cross_attn,dino_version=dino_version,optical_only=optical_only,event_film=event_film,sar_kind=sar_kind,dino_pyramid=dino_pyramid)
        self.optical_only=optical_only
        if optical_only and (sar_dino or cross_attn):raise ValueError('Optical-only models cannot contain SAR branches')
        self.dino_version=dino_version
        self.sar_norm=sar_norm
        self.geo_prior=geo_prior
        self.geo_strength=geo_strength
        self.loc_blend=0.
        if geo_prior and not geo:raise ValueError('A geographic damage prior requires geographic inputs')
        self.opt=Encoder(kind,pretrained);self.sar=None if optical_only else Encoder(sar_kind or kind,pretrained)
        if self.sar is not None and self.sar.channels!=self.opt.channels:
            raise ValueError('Optical and SAR encoder feature widths must match')
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225])[None,:,None,None])
        self.register_buffer('sat_mean',torch.tensor([.430,.411,.296])[None,:,None,None])
        self.register_buffer('sat_std',torch.tensor([.213,.156,.143])[None,:,None,None])
        self.dino=None;extra=0
        self.dino_shallow=None
        if dino_pyramid:
            if not dino:raise ValueError('DINO pyramid requires the optical transformer')
            self.dino_shallow=nn.ModuleList([nn.Conv2d(1024,96,1),nn.Conv2d(1024,160,1)])
            for projection in self.dino_shallow:
                nn.init.zeros_(projection.weight);nn.init.zeros_(projection.bias)
        if dino:
            from transformers import AutoModel,AutoConfig
            path='/opt/checkpoints/hf/'+('dinov3-vitl16-pretrain-sat493m' if dino_version==3 else 'dinov2-large')
            if pretrained:self.dino=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa')
            else:self.dino=AutoModel.from_config(AutoConfig.from_pretrained(path,local_files_only=True),attn_implementation='sdpa')
            for p in self.dino.parameters():p.requires_grad=False
            if train_dino:
                layers=self.dino.model.layer if dino_version==3 else self.dino.encoder.layer
                for layer in list(layers)[-train_dino:]:
                    for p in layer.parameters():p.requires_grad=True
                norm=self.dino.norm if dino_version==3 else self.dino.layernorm
                for p in norm.parameters():p.requires_grad=True
            self.dproj=Conv(2048,256,1);extra=256
        self.dino_sar=None
        if sar_dino:
            from transformers import AutoModel,AutoConfig
            path='/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'
            self.dino_sar=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa') if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(path,local_files_only=True),attn_implementation='sdpa')
            for p in self.dino_sar.parameters():p.requires_grad=False
            for layer in list(self.dino_sar.model.layer)[-sar_dino:]:
                for p in layer.parameters():p.requires_grad=True
            for p in self.dino_sar.norm.parameters():p.requires_grad=True
            if sar_dino>=24:
                # Full SAR adaptation includes its optical-pretrained patch projection.
                for p in self.dino_sar.embeddings.patch_embeddings.parameters():p.requires_grad=True
            self.sdproj=Conv(2048,256,1)
            self.sar_aux=nn.Conv2d(256,3,1)
            self.sdgain=nn.Parameter(torch.zeros(2))
        c=self.opt.channels
        self.event=nn.Embedding(events+1,64)
        self.fuse=nn.ModuleList([Conv((1 if optical_only else 2)*ci+(extra if i>=3 else 0),co,1) for i,(ci,co) in enumerate(zip(c,[64,96,160,256,256]))])
        self.event_film=None;self.modality_gate=None
        if event_film:
            self.event_film=nn.ModuleList([nn.Linear(64,co*2) for co in [64,96,160,256,256]])
            self.modality_gate=nn.ModuleList([nn.Linear(64,ci*(1 if optical_only else 2)) for ci in c])
            for layer in list(self.event_film)+list(self.modality_gate):
                nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.cross=nn.ModuleList([LocalCrossAttention(c[i]+(extra if i>=3 else 0),c[i],[160,256,256][i-2]) for i in [2,3,4]]) if cross_attn else None
        self.cross_geo=None
        if cross_attn and geo:
            # Event and geographic image orientation can identify the SAR look direction.
            self.cross_geo=nn.Sequential(nn.Linear(68,128),nn.SiLU(),nn.Linear(128,3*4*81))
            nn.init.zeros_(self.cross_geo[-1].weight);nn.init.zeros_(self.cross_geo[-1].bias)
        self.event32=nn.Linear(64,256);self.event16=nn.Linear(64,256)
        self.center=ResBlock(256,256)
        self.up=nn.ModuleList([ResBlock(512,256),ResBlock(416,160),ResBlock(256,96),ResBlock(160,64)])
        self.refine=nn.Sequential(Conv(64+(3 if optical_only else 4),32),Conv(32,32))
        self.head=nn.Conv2d(32,4,1)
        self.loc_low=Conv(c[1],64,1);self.loc_high=Conv(c[4]+extra,64,1)
        self.loc_head=nn.Sequential(ResBlock(128,64),nn.Conv2d(64,1,1))
        self.aux_head=nn.Conv2d(160,4,1)
        self.event_class=nn.Linear(64,4)
        nn.init.zeros_(self.event_class.weight);nn.init.zeros_(self.event_class.bias)
        self.geo=geo
        if geo:
            waves=torch.tensor([geo_min*2**i for i in range(round(math.log2(512/geo_min))+1)])
            self.register_buffer('geo_freq',2*torch.pi/waves)
            self.geo_net=nn.Sequential(Conv(4*len(waves)+64,128,1),Conv(128,128,1),nn.Conv2d(128,256,1))
            nn.init.zeros_(self.geo_net[-1].weight);nn.init.zeros_(self.geo_net[-1].bias)
            if geo_prior:
                self.geo_prior_net=nn.Sequential(Conv(4*len(waves)+64,prior_width,1),Conv(prior_width,prior_width//2,1),nn.Conv2d(prior_width//2,3,1))
                nn.init.zeros_(self.geo_prior_net[-1].weight);nn.init.zeros_(self.geo_prior_net[-1].bias)
                self.register_buffer('event_damage_logprior',torch.full((events+1,3),-math.log(3)))

    def forward(self,x,event=None,aux=False):
        # Input is optical RGB and one calibrated SAR amplitude channel, in [0,1].
        coordinates=x[:,4:6] if self.geo else None
        x=x[:,:4]
        rgb=x[:,:3]; s=x[:,3:4]
        opt=self.opt((rgb-self.rgb_mean)/self.rgb_std)
        # Three SAR views: calibrated amplitude, log amplitude, and local contrast.
        local=F.avg_pool2d(s,15,1,7)
        sx=torch.cat([s,torch.log1p(9*s)/2.302585,(s-local)*1.5+.45],1)
        if self.sar_norm:
            valid=(s>0).float();count=valid.sum((2,3),keepdim=True).clamp_min(1)
            mean=s.sum((2,3),keepdim=True)/count
            std=(s.square().sum((2,3),keepdim=True)/count-mean.square()).clamp_min(.0001).sqrt()
            global_contrast=((s-mean)/(3*std)+.5).clamp(0,1)*valid
            density=box_mean(valid,31).clamp_min(.01)
            lm=box_mean(s,31)/density
            ls=(box_mean(s.square(),31)/density-lm.square()).clamp_min(.0001).sqrt()
            local_contrast=((s-lm)/(4*ls)+.5).clamp(0,1)*valid
            sx=torch.cat([torch.log1p(9*s)/2.302585,global_contrast,local_contrast],1)
        sar=[None]*len(opt) if self.optical_only else self.sar((sx-self.rgb_mean)/self.rgb_std)
        df=None;shallow_dino=None
        if self.dino is not None:
            if self.dino_version==3:
                pixels=(rgb-self.sat_mean)/self.sat_std;skip=5
            else:
                pixels=resize(rgb,(x.shape[-2]//16*14,x.shape[-1]//16*14))
                pixels=(pixels-self.rgb_mean)/self.rgb_std;skip=1
            result=self.dino(pixel_values=pixels,output_hidden_states=True)
            mid=F.layer_norm(result.hidden_states[12],(1024,))
            feat=torch.cat([mid[:,skip:],result.last_hidden_state[:,skip:]],dim=-1)
            feat=feat.transpose(1,2).reshape(x.shape[0],2048,x.shape[-2]//16,x.shape[-1]//16)
            df=self.dproj(feat)
            if self.dino_shallow is not None:
                shallow_dino=[]
                for depth,projection in zip([6,12],self.dino_shallow):
                    feature=F.layer_norm(result.hidden_states[depth],(1024,))[:,skip:]
                    feature=feature.transpose(1,2).reshape(x.shape[0],1024,x.shape[-2]//16,x.shape[-1]//16)
                    shallow_dino.append(projection(feature))
        if event is None:event=torch.full((x.shape[0],),14,device=x.device,dtype=torch.long)
        emb=self.event(event)
        fs=[]
        for i,(o,s,layer) in enumerate(zip(opt,sar,self.fuse)):
            features=[o] if self.optical_only else [o,s]
            if self.modality_gate is not None:
                gates=self.modality_gate[i](emb).tanh().split(o.shape[1],dim=1)
                features=[f*(1+.5*g[:,:,None,None]) for f,g in zip(features,gates)]
            if df is not None and i>=3:features.append(resize(df,o.shape[-2:]))
            fused=layer(torch.cat(features,1))
            if shallow_dino is not None and i in [1,2]:
                fused=fused+resize(shallow_dino[i-1],fused.shape[-2:])
            if self.event_film is not None:
                gamma,beta=self.event_film[i](emb).chunk(2,dim=1)
                fused=fused*(1+.5*gamma.tanh()[:,:,None,None])+beta[:,:,None,None]
            fs.append(fused)
        if self.cross is not None:
            biases=None
            if self.cross_geo is not None:
                vx=coordinates[:,:,0,-1]-coordinates[:,:,0,0]
                vy=coordinates[:,:,-1,0]-coordinates[:,:,0,0]
                orientation=torch.cat([F.normalize(vx.float(),dim=1),F.normalize(vy.float(),dim=1)],1)
                biases=self.cross_geo(torch.cat([emb,orientation],1)).reshape(x.shape[0],3,4,81,1,1)
            for j,(i,layer) in enumerate(zip([2,3,4],self.cross)):
                query=opt[i] if df is None or i<3 else torch.cat([opt[i],resize(df,opt[i].shape[-2:])],1)
                fs[i]=fs[i]+layer(query,sar[i],None if biases is None else biases[:,j])
        sar_aux_logits=None
        if self.dino_sar is not None:
            result=self.dino_sar(pixel_values=(sx-self.sat_mean)/self.sat_std,output_hidden_states=True)
            mid=F.layer_norm(result.hidden_states[12],(1024,))
            feature=torch.cat([mid[:,5:],result.last_hidden_state[:,5:]],dim=-1)
            feature=feature.transpose(1,2).reshape(x.shape[0],2048,x.shape[-2]//16,x.shape[-1]//16)
            feature=self.sdproj(feature)
            if aux:sar_aux_logits=resize(self.sar_aux(feature),x.shape[-2:])
            for k in [3,4]:fs[k]=fs[k]+self.sdgain[k-3].tanh()*resize(feature,fs[k].shape[-2:])
        fs[4]=fs[4]+self.event32(emb)[:,:,None,None]
        fs[3]=fs[3]+self.event16(emb)[:,:,None,None]
        if self.geo:
            coordinates=resize(coordinates,fs[3].shape[-2:])
            phase=(coordinates[:,:,None]*self.geo_freq[None,None,:,None,None]).flatten(1,2)
            geofeat=torch.cat([phase.sin(),phase.cos(),emb[:,:,None,None].expand(-1,-1,*coordinates.shape[-2:])],1)
            prior=self.geo_prior_net(geofeat) if self.geo_prior else None
            geofeat=self.geo_net(geofeat)
            fs[3]=fs[3]+geofeat
            fs[4]=fs[4]+resize(geofeat,fs[4].shape[-2:])
        y=self.center(fs[4]);aux_logits=None
        for j,i in enumerate([3,2,1,0]):
            y=self.up[j](torch.cat([resize(y,fs[i].shape[-2:]),fs[i]],1))
            if i==2 and aux:aux_logits=self.aux_head(y)
        y=self.refine(torch.cat([resize(y,x.shape[-2:]),rgb if self.optical_only else x],1))
        logits=self.head(y)+self.event_class(emb)[:,:,None,None]
        if self.geo_prior:
            prior=resize(prior,x.shape[-2:])
            foreground=torch.logsumexp(logits[:,1:].float(),1,keepdim=True)-logits[:,:1].float()
            conditional=F.log_softmax(logits[:,1:].float()+self.geo_strength*prior.float(),dim=1)
            logits=torch.cat([F.logsigmoid(-foreground),F.logsigmoid(foreground)+conditional],1)
        if aux or self.loc_blend:
            high=opt[4] if df is None else torch.cat([opt[4],resize(df,opt[4].shape[-2:])],1)
            loc=self.loc_head(torch.cat([self.loc_low(opt[1]),resize(self.loc_high(high),opt[1].shape[-2:])],1))
            loc=resize(loc,x.shape[-2:])
        if self.loc_blend:
            probabilities=logits.float().softmax(1)
            building=(1-self.loc_blend)*(1-probabilities[:,:1])+self.loc_blend*loc.float().sigmoid()
            conditional=logits[:,1:].float().softmax(1)
            logits=torch.cat([1-building,building*conditional],1).clamp_min(1e-7).log()
        if not aux:return logits
        result=(logits,loc,resize(aux_logits,x.shape[-2:]))
        if self.geo_prior:result=result+(prior+self.event_damage_logprior[event][:,:,None,None],)
        if sar_aux_logits is not None:result=result+(sar_aux_logits,)
        return result
