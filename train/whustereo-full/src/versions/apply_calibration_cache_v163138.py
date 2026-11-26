import argparse,numpy as np,torch,tifffile,json
from pathlib import Path
from calibration import Calibration
ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--pred',required=True);ap.add_argument('--weights',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
torch.set_num_threads(4);data=np.load(args.data);ck=torch.load(args.weights,map_location='cpu',weights_only=False);net=Calibration(**ck['config']).eval();net.load_state_dict(ck['model'])
with torch.inference_mode():bias=net(torch.from_numpy(data['x'])).numpy()
out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
for i,b in zip(data['ids'],bias):
 p=tifffile.imread(Path(args.pred)/(i+'.tif')).astype(np.float32);tifffile.imwrite(out/(i+'.tif'),p+b)
json.dump({str(i):float(b) for i,b in zip(data['ids'],bias)},open(out/'biases.json','w'))
print('corrected',len(bias),'pairs',flush=True)
