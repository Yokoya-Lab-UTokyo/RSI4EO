"""Widen a learned stereo cost-aggregation network without changing its initial function."""
import argparse,torch
from stereo_aligned_dino import StereoAlignedDino

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',default='weights/champion_dino3_fine.pt');ap.add_argument('--out',default='weights/wide_stereo_init.pt');args=ap.parse_args();torch.set_num_threads(4);torch.manual_seed(2410)
 ck=torch.load(args.source,map_location='cpu',weights_only=False);config=dict(ck['config']);config['channels']*=2
 small=StereoAlignedDino(**ck['config'],pretrained=False).eval();small.load_state_dict(ck['model']);large=StereoAlignedDino(**config,pretrained=False).eval();state={}
 transpose={n+'.weight' for n,m in large.named_modules() if isinstance(m,torch.nn.ConvTranspose3d)}
 for key,target in large.state_dict().items():
  source=ck['model'][key]
  if source.shape==target.shape:state[key]=source.clone();continue
  if target.ndim==1:state[key]=source.repeat_interleave(target.numel()//source.numel());continue
  if target.ndim!=5:raise ValueError((key,source.shape,target.shape))
  factors=[target.shape[j]//source.shape[j] for j in [0,1]];assert all(target.shape[j]==source.shape[j]*factors[j] for j in [0,1])
  input_factor=factors[0] if key in transpose else factors[1]
  state[key]=source.repeat_interleave(factors[0],0).repeat_interleave(factors[1],1)/input_factor
 large.load_state_dict(state)
 from train_aligned_dino import Pairs
 values=Pairs('/app/data/train',['KM_1'],crop=(64,256))[0];inputs=[values[j][None].float() for j in [0,1,3,4]]
 with torch.inference_mode():error=(small(*inputs)-large(*inputs)).abs().max().item()
 print('Initial disparity maximum difference',error,flush=True)
 if error>.02:raise RuntimeError('Widening did not preserve disparity')
 for key,value in state.items():
  if value.ndim==5:value.add_(torch.randn_like(value)*value.std()*.002)
 torch.save({'model':state,'config':config,'kind':'aligned_dino','step':0,'initialization':args.source},args.out);print('Saved',args.out,config,flush=True)
if __name__=='__main__':main()
