"""Learn the conditional distribution of stereo residuals and optimize 3-pixel inlier probability."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from refinement_model import FusionRefiner

def distribution_decision(prob,radius=16):
    padded=F.pad(prob,(0,0,0,0,3,3));mass=sum(padded[:,j:j+prob.shape[1]+1] for j in range(6))
    index=mass.argmax(1,keepdim=True)
    centre=mass.gather(1,index);before=mass.gather(1,(index-1).clamp_min(0));after=mass.gather(1,(index+1).clamp_max(mass.shape[1]-1))
    offset=(.5*(before-after)/(before-2*centre+after-1e-8)).clamp(-.5,.5)
    return index.float()-radius-.5+offset

class DistributionRefiner(FusionRefiner):
    def __init__(self,teachers=2,norm='batch',radius=16,width=1,confidence=False,matching=False,semantic_channels=2048,sgm=False,base_teachers=None):
        if matching and not confidence:raise ValueError('Matching evidence requires the confidence input layout')
        if sgm and not (confidence and matching):raise ValueError('Auxiliary correspondence evidence requires the full input layout')
        super().__init__(teachers,norm,width,(teachers if confidence else 0)+(9 if matching else 0)+(2 if sgm else 0),semantic_channels);self.config.update(radius=radius);self.radius=radius;self.use_confidence=confidence;self.use_matching=matching;self.use_sgm=sgm
        if confidence:self.config['confidence']=True
        if matching:self.config['matching']=True
        if sgm:self.config['sgm']=True
        if base_teachers is not None and not 1<=base_teachers<=teachers:raise ValueError('Invalid residual-reference teacher count')
        self.base_teachers=base_teachers
        if base_teachers is not None:self.config['base_teachers']=base_teachers
        self.out=nn.Conv2d(24*width,2*radius+1,3,padding=1)
        self.register_buffer('candidates',torch.arange(-radius,radius+1,dtype=torch.float32).reshape(1,-1,1,1),persistent=False)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():self.out.bias.copy_(-torch.arange(-radius,radius+1,dtype=torch.float32).abs()/2)
        self.decision='d1'
    def reference(self,preds):
        return preds[:,:self.base_teachers].float().mean(1,keepdim=True)
    def forward(self,left,warped,physical,preds,dino,uncertainty=None,matching=None,auxiliary=None):
        x=torch.cat([left,warped,left-warped,physical/64,preds/64,preds[:,:self.base_teachers].std(1,keepdim=True,unbiased=False)/8],1)
        if self.use_confidence:
            if uncertainty is None:raise ValueError('This head requires per-matcher uncertainty')
            x=torch.cat([x,(uncertainty.float()/4).clamp(0,4)],1)
        if self.use_sgm:
            if auxiliary is None:raise ValueError('This head requires auxiliary correspondence evidence')
            x=torch.cat([x,auxiliary.float()],1)
        if self.use_matching:
            if matching is None:raise ValueError('This head requires local image-matching evidence')
            x=torch.cat([x,matching.float().clamp(0,4)],1)
        a=self.enc0(x);b=self.enc1(a);c=self.enc2(b);d=self.enc3(c);e=self.enc4(d);di=self.dino(dino)
        if di.shape[-2:]!=e.shape[-2:]:di=F.interpolate(di,size=e.shape[-2:],mode='bilinear',align_corners=False)
        e=self.fuse(torch.cat([e,di],1))
        for skip,layer in [(d,self.dec3),(c,self.dec2),(b,self.dec1),(a,self.dec0)]:e=layer(torch.cat([F.interpolate(e,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        logits=self.out(e).float();prob=logits.softmax(1);base=self.reference(preds)
        if not self.training and self.decision=='probability':return prob
        mean=base+(prob*self.candidates).sum(1,keepdim=True)
        # Six-pixel windows centred on half bins. Their centres maximize the
        # posterior probability of an error within the task's three-pixel tolerance.
        mode=distribution_decision(prob,self.radius)
        decision=base+mode
        if self.training:return {'pred':mean,'logits':logits,'base':base,'d1pred':decision}
        if self.decision=='mean':return mean
        if self.decision=='blend':return .5*(mean+decision)
        return decision
