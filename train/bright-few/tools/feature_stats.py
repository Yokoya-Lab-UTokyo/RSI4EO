import sys
sys.path.insert(0,'.')
import torch,numpy as np,cv2,json
from advanced_model import AdvancedNet

torch.set_num_threads(4);cv2.setNumThreads(0)
m=AdvancedNet(aligned=True).cuda().eval()
ck=torch.load('weights/sar_pretrained.pt',map_location='cpu',weights_only=False)
m.sar.load_state_dict(ck['sar']);m.align_head.load_state_dict(ck['head'])
x=np.load('/app/cache/unlabeled.npy',mmap_mode='r')
rng=np.random.default_rng(5)
features=[];posts=[];preds=[]
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for start in range(0,256,16):
  batch=[]
  for _ in range(16):
   i=int(rng.integers(len(x)));t,l=rng.integers(513,size=2)
   batch.append(cv2.resize(x[i,t:t+512,l:l+512],(256,256)))
  z=torch.from_numpy(np.stack(batch).transpose(0,3,1,2).copy()).cuda().float()/255
  opt=z[:,:3];raw=z[:,3:];mu=raw.mean((-2,-1),keepdim=True);sd=raw.std((-2,-1),keepdim=True).clamp_min(.06)
  sar=torch.cat([raw,((raw-mu)/sd*.2+.45).clamp(0,1),torch.nn.functional.avg_pool2d(raw,5,1,2)],1)
  f=torch.nn.functional.avg_pool2d(m.dino_features(opt)[-1],2)
  s=torch.nn.functional.avg_pool2d(m.dino_features(sar)[-1],2)
  fs=m.sar((sar-m.mean)/m.std)
  ps=m.align_head(torch.cat([torch.nn.functional.avg_pool2d(fs[3],2),fs[4]],1))
  features.append(f.float().permute(0,2,3,1).reshape(-1,1024).cpu())
  posts.append(s.float().permute(0,2,3,1).reshape(-1,1024).cpu())
  preds.append(ps.float().permute(0,2,3,1).reshape(-1,1024).cpu())
f=torch.cat(features);s=torch.cat(posts);ps=torch.cat(preds)
mean=f.mean(0);std=f.std(0)
for name,g in [('post',s),('regressed',ps)]:
 for center in [False,True]:
  f2=f-mean if center else f;g2=g-mean if center else g
  print(name,center,'paired',torch.nn.functional.cosine_similarity(f2,g2).mean().item(),'unpaired',torch.nn.functional.cosine_similarity(f2,g2.roll(501,0)).mean().item())
print('feature RMS',f.square().mean().sqrt().item(),'mean RMS',mean.square().mean().sqrt().item(),'std RMS',std.square().mean().sqrt().item())
torch.save({'mean':mean,'std':std},'weights/feature_stats.pt')
