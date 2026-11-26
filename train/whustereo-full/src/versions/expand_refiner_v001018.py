"""Initialize a wider refiner by duplicating filters while preserving its function."""
import argparse,torch
from refinement_distribution import DistributionRefiner

def expand_state(old,target):
    state={}
    for key,value in target.items():
        source=old[key]
        if source.shape==value.shape:state[key]=source.clone()
        elif value.ndim==1:
            assert value.numel()%source.numel()==0
            state[key]=source.repeat_interleave(value.numel()//source.numel())
        elif value.ndim==4:
            out_factor=value.shape[0]//source.shape[0];in_factor=value.shape[1]//source.shape[1]
            assert value.shape[0]==source.shape[0]*out_factor and value.shape[1]==source.shape[1]*in_factor
            state[key]=source.repeat_interleave(out_factor,0).repeat_interleave(in_factor,1)/in_factor
        else:raise ValueError((key,source.shape,value.shape))
    return state

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);ap.add_argument('--width',type=int,default=2);ap.add_argument('--noise',type=float,default=.002);ap.add_argument('--teachers',nargs='+',default=['/app/refine_teachers_v2/cnn','/app/refine_teachers_v2/aligned','/app/refine_teachers_v2/dino_relative']);ap.add_argument('--physical',default='/app/teacher_aligned_v2');ap.add_argument('--confidences',nargs='+');ap.add_argument('--sgm-dir');args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(1233)
    source=torch.load(args.source,map_location='cpu',weights_only=False)
    small=DistributionRefiner(**source['config']).eval();small.load_state_dict(source['model']);small.decision='probability'
    config=dict(source['config'],width=args.width);large=DistributionRefiner(**config).eval();large.decision='probability'
    state=expand_state(source['model'],large.state_dict());large.load_state_dict(state)
    # Check preservation on a real provided training crop before breaking symmetry.
    from refinement_data import RefinePairs
    batch=RefinePairs(['KM_1'],args.teachers,args.physical,crop=(128,128),confidences=args.confidences,matching=config.get('matching',False),dual_dino=config.get('semantic_channels',2048)==4096,sgm_dir=args.sgm_dir)[0]
    with torch.inference_mode():
        inputs=[x[None].float() for x in batch[:-1]];error=(small(*inputs)-large(*inputs)).abs().max().item()
    print('Probability preservation maximum error:',error,flush=True)
    if error>1e-4:raise RuntimeError('Widening did not preserve the original head')
    for key,value in state.items():
        if value.ndim==4:value.add_(torch.randn_like(value)*value.std()*args.noise)
    torch.save({'model':state,'config':large.config,'kind':'distribution','step':source['step'],'initialization':'duplicated learned channels with small symmetry-breaking noise'},args.out)
    print('Saved wider initialization',flush=True)
if __name__=='__main__':main()
