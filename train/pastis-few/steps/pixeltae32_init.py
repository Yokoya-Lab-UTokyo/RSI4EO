# Stage pixeltae32_init of tools/stages.py.
import torch
from torch.nn import functional as F
from pixeltae import PixelTAE
old=torch.load('weights/pixeltae_semi3.pt',map_location='cpu',weights_only=False)
cfg=dict(old['config'],type='pixeltae',width=32,heads=32)
m=PixelTAE(**cfg);sd=m.state_dict()
with torch.no_grad():
 for k,v in old['model'].items():
  if k in sd and sd[k].shape==v.shape:sd[k].copy_(v)
 for k in ['centers','log_width','keys.bias']:
  sd[k].copy_(F.interpolate(old['model'][k][None,None],size=32,mode='linear',align_corners=True)[0,0])
 sd['log_width'].fill_(torch.tensor(14.).log().item())
 k='keys.weight';w=old['model'][k][:,:,0,0].T[None];sd[k].copy_(F.interpolate(w,size=32,mode='linear',align_corners=True)[0].T[:,:,None,None])
 k='spatial.stem.0.0.weight';w=old['model'][k][:,:,0,0].reshape(128,16,32).permute(0,2,1).reshape(128*32,1,16)
 w=F.interpolate(w,size=32,mode='linear',align_corners=True).reshape(128,32,32).permute(0,2,1).reshape(128,1024,1,1)*.5
 sd[k].copy_(w)
torch.save({'model':sd,'config':cfg,'step':0,'args':{'source':'weights/pixeltae_semi3.pt'}},'weights/pixeltae32_init.pt')
print('initialized 32 temporal heads')
