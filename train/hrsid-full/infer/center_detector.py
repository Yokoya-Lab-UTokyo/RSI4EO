"""An anchor-free dense ship detector trained from an ImageNet encoder."""
import torch
from torch import nn
from torch.nn import functional as F
import segmentation_models_pytorch as smp
from torchvision.ops import nms,roi_align

class CenterDetector(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        self.net=smp.Unet(encoder_name='resnet34',encoder_weights=None,in_channels=3,classes=1,decoder_channels=(256,128,64,32,24))
        if pretrained:
            self.net.encoder.load_state_dict(torch.load('/opt/checkpoints/torch/hub/checkpoints/resnet34-b627a593.pth',map_location='cpu',weights_only=True))
        def head(n):return nn.Sequential(nn.Conv2d(24,64,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(64,n,1))
        self.center=head(1);self.size=head(2);self.offset=head(2)
        nn.init.constant_(self.center[-1].bias,-2.19)
        nn.init.zeros_(self.size[-1].weight);nn.init.constant_(self.size[-1].bias,3.)
        nn.init.zeros_(self.offset[-1].weight);nn.init.constant_(self.offset[-1].bias,.5)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
    def forward(self,image):
        x=(image.float()/255.-self.mean)/self.std
        features=self.net.encoder(x);decoded=self.net.decoder(features)
        semantic=self.net.segmentation_head(decoded)
        coarse=F.avg_pool2d(decoded,2)
        return self.center(coarse),self.size(coarse),self.offset(coarse),semantic
    @torch.inference_mode()
    def inference(self,inputs,do_postprocess=False):
        from detectron2.structures import Boxes,Instances
        batch=torch.stack([x['image'] for x in inputs]);h,w=batch.shape[-2:]
        logits,wh,offset,semantic=self(batch)
        scores=logits.float().sigmoid();scores=scores*(scores==F.max_pool2d(scores,3,1,1));outputs=[]
        for i in range(len(inputs)):
            score,index=scores[i,0].flatten().topk(min(300,scores[i,0].numel()))
            keep=score>.005;score,index=score[keep],index[keep]
            size=wh[i].float().flatten(1)[:,index].T.clamp(0,7).exp()
            off=offset[i].float().flatten(1)[:,index].T.clamp(-.5,1.5)
            center=torch.stack([index%(w//2),index//(w//2)],1).float();center=(center+off)*2
            boxes=torch.cat([center-size/2,center+size/2],1);boxes[:,0::2].clamp_(0,w);boxes[:,1::2].clamp_(0,h)
            keep=nms(boxes,score,.5)[:150];boxes,score=boxes[keep],score[keep]
            out=Instances((h,w));out.pred_boxes=Boxes(boxes);out.scores=score;out.pred_classes=torch.zeros(len(score),dtype=torch.int64,device=score.device)
            out.pred_masks=roi_align(semantic[i:i+1].float().sigmoid(),[boxes],(56,56),spatial_scale=1.,sampling_ratio=2,aligned=True)
            outputs.append(out)
        return outputs
