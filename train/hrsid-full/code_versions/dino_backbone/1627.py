"""Satellite DINOv3 context fused into a high-resolution CNN feature pyramid."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from detectron2.layers import ShapeSpec
from detectron2.modeling import BACKBONE_REGISTRY, Backbone
from detectron2.modeling.backbone import FPN, build_resnet_backbone
from detectron2.modeling.backbone.fpn import LastLevelMaxPool


class DinoCNN(Backbone):
    def __init__(self, cfg, input_shape):
        super().__init__()
        self.cnn = build_resnet_backbone(cfg, input_shape)
        self.kind=cfg.MODEL.DINO_KIND
        path='/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m' if self.kind=='sat' else '/opt/checkpoints/hf/dinov2-large'
        self.dino = AutoModel.from_pretrained(path,
                                             local_files_only=True, attn_implementation='sdpa')
        self.freeze_blocks = cfg.MODEL.DINO_FREEZE
        if self.freeze_blocks >= 0:
            for p in self.dino.embeddings.parameters(): p.requires_grad=False
        layers=self.dino.model.layer if self.kind=='sat' else self.dino.encoder.layer
        for i,layer in enumerate(layers):
            if i < self.freeze_blocks:
                for p in layer.parameters(): p.requires_grad=False
        if self.freeze_blocks >= 24:
            for p in self.dino.parameters(): p.requires_grad=False
        channels=[256,512,1024,2048]
        self.projections=nn.ModuleList([nn.Sequential(nn.Conv2d(1024,c,1,bias=False),nn.GroupNorm(32,c)) for c in channels])
        # Each channel can learn its own contribution immediately. A single
        # zero scalar gate over a random projection cancels most gradients.
        self.gates=nn.Parameter(torch.ones(4))
        self.fixed_fusion=float(cfg.MODEL.DINO_FIXED_FUSION)
        for projection in self.projections:
            nn.init.zeros_(projection[1].weight)
            nn.init.zeros_(projection[1].bias)
        if self.fixed_fusion:
            self.gates.requires_grad=False
            for projection in self.projections:
                for p in projection[1].parameters():p.requires_grad=False
        self.register_buffer('dino_scale',torch.tensor([.229/.213,.224/.156,.225/.143])[None,:,None,None],persistent=False)
        self.register_buffer('dino_shift',torch.tensor([(.485-.430)/.213,(.456-.411)/.156,(.406-.296)/.143])[None,:,None,None],persistent=False)
        self._out_feature_channels={f'res{i+2}':c for i,c in enumerate(channels)}
        self._out_feature_strides={f'res{i+2}':2**(i+2) for i in range(4)}
        self._out_features=list(self._out_feature_channels)

    def forward(self,x):
        cnn=self.cnn(x)
        h,w=x.shape[-2:]
        if self.kind=='sat':
            dx=x*self.dino_scale+self.dino_shift;ph,pw=h//16,w//16;skip=5;norm=self.dino.norm
        else:
            ph,pw=max(1,round(h/14)),max(1,round(w/14));skip=1;norm=self.dino.layernorm
            dx=F.interpolate(x,size=(ph*14,pw*14),mode='bilinear',align_corners=False)
        # Frozen transformer blocks remain deterministic. Frozen parameters need
        # no backward graph until the first trainable block.
        states=self.dino(dx,output_hidden_states=True).hidden_states
        outputs={}
        for i,k in enumerate(self._out_features):
            tokens=norm(states[(i+1)*6])[:,skip:]
            fmap=tokens.transpose(1,2).reshape(x.shape[0],1024,ph,pw)
            if self.fixed_fusion:
                fmap=F.group_norm(self.projections[i][0](fmap),32)*self.fixed_fusion
            else:
                fmap=self.projections[i](fmap)*self.gates[i].tanh()
            fmap=F.interpolate(fmap,size=cnn[k].shape[-2:],mode='bilinear',align_corners=False)
            outputs[k]=cnn[k]+fmap
        return outputs


@BACKBONE_REGISTRY.register()
def build_dino_hybrid_fpn(cfg,input_shape):
    return FPN(bottom_up=DinoCNN(cfg,input_shape),in_features=cfg.MODEL.FPN.IN_FEATURES,
               out_channels=cfg.MODEL.FPN.OUT_CHANNELS,norm=cfg.MODEL.FPN.NORM,
               top_block=LastLevelMaxPool(),fuse_type=cfg.MODEL.FPN.FUSE_TYPE)
