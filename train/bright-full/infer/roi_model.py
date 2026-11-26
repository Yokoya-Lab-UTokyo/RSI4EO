"""Paired-image neural damage classifier for predicted building regions."""
import torch
from torch import nn
import torch.nn.functional as F
from net import Encoder,box_mean

class RegionClassifier(nn.Module):
    def __init__(self,train_dino=6,pretrained=True,sar_norm=True,fusion=False,num_classes=3,sar_detail=False,sar_transformer=False):
        super().__init__();self.config={'train_dino':train_dino,'sar_norm':sar_norm,'fusion':fusion,'num_classes':num_classes,'sar_detail':sar_detail,'sar_transformer':sar_transformer}
        if sar_detail and not fusion:raise ValueError('SAR detail requires region transformer fusion')
        self.sar_norm=sar_norm;self.fusion=fusion
        from transformers import AutoModel,AutoConfig
        path='/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m'
        self.opt=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa') if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(path,local_files_only=True),attn_implementation='sdpa')
        for p in self.opt.parameters():p.requires_grad=False
        for layer in list(self.opt.model.layer)[-train_dino:] if train_dino else []:
            for p in layer.parameters():p.requires_grad=True
        for p in self.opt.norm.parameters():p.requires_grad=bool(train_dino)
        self.sar=Encoder('r34',pretrained)
        self.sar_transformer=None
        if sar_transformer:
            self.sar_transformer=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa') if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(path,local_files_only=True),attn_implementation='sdpa')
            for parameter in self.sar_transformer.parameters():parameter.requires_grad=False
            for layer in list(self.sar_transformer.model.layer)[-train_dino:] if train_dino else []:
                for parameter in layer.parameters():parameter.requires_grad=True
            for parameter in self.sar_transformer.norm.parameters():parameter.requires_grad=bool(train_dino)
            self.sar_transformer_project=nn.Conv2d(1024,512,1)
            nn.init.zeros_(self.sar_transformer_project.weight);nn.init.zeros_(self.sar_transformer_project.bias)
        self.event=nn.Embedding(15,32)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        self.register_buffer('sat_mean',torch.tensor([.430,.411,.296])[None,:,None,None]);self.register_buffer('sat_std',torch.tensor([.213,.156,.143])[None,:,None,None])
        self.register_buffer('freq',2*torch.pi/torch.tensor([.5,1.,2.,4.,8.,16.,32.,64.,128.,256.,512.]))
        extra=0
        if fusion:
            self.opt_project=nn.Conv2d(1024,192,1);self.sar_project=nn.Conv2d(512,192,1)
            self.sar_detail_project=nn.Conv2d(256,192,1) if sar_detail else None
            if self.sar_detail_project is not None:
                nn.init.zeros_(self.sar_detail_project.weight);nn.init.zeros_(self.sar_detail_project.bias)
            self.mask_project=nn.Linear(1,384);self.meta_project=nn.Linear(32+44+4,384)
            self.position=nn.Parameter(torch.randn(1,384,16,16)*.02)
            self.cls_token=nn.Parameter(torch.zeros(1,1,384))
            layer=nn.TransformerEncoderLayer(384,6,1536,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
            self.transformer=nn.TransformerEncoder(layer,2,enable_nested_tensor=False,norm=nn.LayerNorm(384));extra=768
        width=2048+1536+32+44+4+extra
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,512),nn.SiLU(),nn.Dropout(.25),nn.Linear(512,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,num_classes))
    def masked_mean(self,f,mask):
        m=F.interpolate(mask.float(),size=f.shape[-2:],mode='area')
        return (f.float()*m).sum((2,3))/m.sum((2,3)).clamp_min(.01)
    def forward(self,x,mask,event,geom,coords):
        rgb=x[:,:3];s=x[:,3:4]
        o=self.opt(pixel_values=(rgb-self.sat_mean)/self.sat_std).last_hidden_state[:,5:].transpose(1,2).reshape(x.shape[0],1024,x.shape[-2]//16,x.shape[-1]//16)
        valid=(s>0).float();n=valid.sum((2,3),keepdim=True).clamp_min(1);mean=s.sum((2,3),keepdim=True)/n
        std=(s.square().sum((2,3),keepdim=True)/n-mean.square()).clamp_min(.0001).sqrt()
        density=box_mean(valid,15).clamp_min(.01);lm=box_mean(s,15)/density
        ls=(box_mean(s.square(),15)/density-lm.square()).clamp_min(.0001).sqrt()
        sar=torch.cat([torch.log1p(9*s)/2.302585,((s-mean)/(3*std)+.5).clamp(0,1)*valid,((s-lm)/(4*ls)+.5).clamp(0,1)*valid],1)
        if not self.sar_norm:
            local=F.avg_pool2d(s,15,1,7)
            sar=torch.cat([s,torch.log1p(9*s)/2.302585,(s-local)*1.5+.45],1)
        sar_pyramid=self.sar((sar-self.mean)/self.std)
        radar_tokens=None
        if self.sar_transformer is not None:
            radar_tokens=self.sar_transformer(pixel_values=(sar-self.sat_mean)/self.sat_std).last_hidden_state[:,5:]
            radar_tokens=radar_tokens.transpose(1,2).reshape(x.shape[0],1024,x.shape[-2]//16,x.shape[-1]//16)
        sar=sar_pyramid[-1]
        if radar_tokens is not None:
            sar=sar+F.interpolate(self.sar_transformer_project(radar_tokens),size=sar.shape[-2:],mode='bilinear',align_corners=False)
        phase=(coords[:,:,None]*self.freq[None,None,:]).flatten(1)
        metadata=torch.cat([self.event(event),phase.sin(),phase.cos(),geom],1)
        if self.training:
            keep=(torch.rand(len(x),1,device=x.device)>.2).float();metadata=metadata*keep
        feats=[self.masked_mean(o,mask),o.float().mean((2,3)),self.masked_mean(sar,mask),sar.float().mean((2,3)),sar.float().amax((2,3)),metadata]
        if self.fusion:
            radar=F.interpolate(self.sar_project(sar),size=o.shape[-2:],mode='bilinear',align_corners=False)
            if self.sar_detail_project is not None:
                radar=radar+F.interpolate(self.sar_detail_project(sar_pyramid[-2]),size=o.shape[-2:],mode='bilinear',align_corners=False)
            spatial=torch.cat([self.opt_project(o),radar],1)
            spatial=spatial+F.interpolate(self.position,size=spatial.shape[-2:],mode='bilinear',align_corners=False)
            patches=spatial.flatten(2).transpose(1,2)
            m=F.interpolate(mask.float(),size=o.shape[-2:],mode='area').flatten(2).transpose(1,2)
            patches=patches+self.mask_project(m)
            cls=self.cls_token+self.meta_project(metadata)[:,None]
            tokens=self.transformer(torch.cat([cls,patches],1))
            feats.extend([tokens[:,0].float(),(tokens[:,1:].float()*m).sum(1)/m.sum(1).clamp_min(.01)])
        feat=torch.cat(feats,1)
        return self.head(feat)
