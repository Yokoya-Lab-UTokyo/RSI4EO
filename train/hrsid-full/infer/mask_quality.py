"""Learned quality estimation conditioned on an image and its neural mask."""
import numpy as np,cv2,torch
from torchvision.models import resnet18,resnet50
from torch.nn import functional as F
from refiner import crop_geometry,crop_patch,make_input

class MaskQuality(torch.nn.Module):
    def __init__(self,pretrained=False,encoder='resnet18',size=128,task_init=''):
        super().__init__();self.size=size;self.net={'resnet18':resnet18,'resnet50':resnet50}[encoder](weights=None)
        if pretrained:
            filename={'resnet18':'resnet18-f37072fd.pth','resnet50':'resnet50-11ad3fa6.pth'}[encoder]
            self.net.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/'+filename,map_location='cpu',weights_only=True))
        state=None
        if task_init:
            state=torch.load(task_init,map_location='cpu',weights_only=False)['model']
            self.net.conv1=torch.nn.Conv2d(4,64,7,2,3,bias=False)
            missing,unexpected=self.net.load_state_dict({k.removeprefix('encoder.'):v for k,v in state.items() if k.startswith('encoder.')},strict=False)
            assert set(missing)=={'fc.weight','fc.bias'} and not unexpected
        old=self.net.conv1;self.net.conv1=torch.nn.Conv2d(6,64,7,2,3,bias=False)
        with torch.no_grad():self.net.conv1.weight.zero_();self.net.conv1.weight[:,:old.in_channels].copy_(old.weight)
        self.net.fc=torch.nn.Linear(self.net.fc.in_features,10)
        if state is not None:
            with torch.no_grad():
                self.net.fc.weight.copy_(state['classification_head.3.weight'].repeat(10,1)*2)
                self.net.fc.bias.copy_(2*(state['classification_head.3.bias']-torch.logit(torch.arange(.5,.951,.05))))
    def forward(self,x,mask):
        entropy=4*mask*(1-mask)
        z=torch.cat([x,mask,entropy],1)
        z=F.interpolate(z,size=(self.size,self.size),mode='bilinear',align_corners=False)
        return self.net(z)


def quality_input(gray,box,prob,extent,size=256):
    crop=crop_geometry(box,min_side=96.)
    im,prompt,_,_=crop_patch(gray,box,crop,size=size)
    # Cached masks use output-image pixel centers; return them to canonical
    # crop coordinates, including the same half-pixel contour alignment.
    scale=size/float(crop[2]-crop[0])
    matrix=np.array([[scale,0,(extent[0]+1.-crop[0])*scale-.5],[0,scale,(extent[1]+1.-crop[1])*scale-.5]],np.float32)
    mask=cv2.warpAffine(prob.astype(np.float32),matrix,(size,size),flags=cv2.INTER_LINEAR,borderValue=0)
    return make_input(im,prompt),mask[None]
