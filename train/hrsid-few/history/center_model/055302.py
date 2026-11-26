"""Dense neural ship centers and boxes, complemented by a semantic mask loss."""
import torch
from torch import nn
from seg_model import ShipUNet
class CenterNet(ShipUNet):
    def __init__(self,pretrained=True):
        super().__init__(pretrained,'r34')
        del self.raw,self.up0,self.head
        self.head=nn.Sequential(nn.Conv2d(48,64,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(64,6,1))
        nn.init.constant_(self.head[-1].bias,0);self.head[-1].bias.data[0]=-4.6
    def forward(self,x):
        x=(x-self.mean)/self.std;e=self.enc
        x0=e.relu(e.bn1(e.conv1(x)));x1=e.layer1(e.maxpool(x0));x2=e.layer2(x1);x3=e.layer3(x2);x4=e.layer4(x3)
        return self.head(self.up1(self.up2(self.up3(self.up4(x4,x3),x2),x1),x0))

class DinoCenterNet(CenterNet):
    def __init__(self,pretrained=True):
        super().__init__(pretrained)
        from transformers import AutoModel
        self.dino=AutoModel.from_pretrained('/opt/checkpoints/hf/dinov3-vitl16-pretrain-sat493m',local_files_only=True,dtype=torch.bfloat16).requires_grad_(False).eval()
        for layer in self.dino.model.layer[18:]:layer.float().requires_grad_(True)
        self.proj=nn.ModuleList([nn.Sequential(nn.Conv2d(1024,64,1,bias=False),nn.GroupNorm(8,64),nn.GELU()) for _ in range(4)]);self.fusion=nn.Conv2d(256,256,1);nn.init.zeros_(self.fusion.weight);nn.init.zeros_(self.fusion.bias)
        self.register_buffer('sat_mean',torch.tensor([.430,.411,.296])[None,:,None,None]);self.register_buffer('sat_std',torch.tensor([.213,.156,.143])[None,:,None,None])
    def train(self,mode=True):super().train(mode);self.dino.eval();return self
    def forward(self,x):
        from torch.nn import functional as F
        xn=(x-self.mean)/self.std;e=self.enc;x0=e.relu(e.bn1(e.conv1(xn)));x1=e.layer1(e.maxpool(x0));x2=e.layer2(x1);x3=e.layer3(x2);x4=e.layer4(x3)
        with torch.set_grad_enabled(self.training):out=self.dino(pixel_values=((x-self.sat_mean)/self.sat_std).to(torch.bfloat16),output_hidden_states=True)
        feats=[]
        for proj,layer in zip(self.proj,[6,12,18,24]):
            feat=out.hidden_states[layer][:,5:].float();feat=F.layer_norm(feat,(feat.shape[-1],));feats.append(proj(feat.transpose(1,2).reshape(x.shape[0],1024,x.shape[-2]//16,x.shape[-1]//16)))
        x3=x3+self.fusion(torch.cat(feats,1))
        return self.head(self.up1(self.up2(self.up3(self.up4(x4,x3),x2),x1),x0))
    def load_state_dict(self,state_dict,strict=True,assign=False):return super().load_state_dict(state_dict,strict=False,assign=assign)

def build_center(pretrained=True,arch='r34'):return DinoCenterNet(pretrained) if arch=='dino_ft' else CenterNet(pretrained)
