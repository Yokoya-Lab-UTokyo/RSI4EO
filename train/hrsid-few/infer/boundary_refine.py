import cv2,numpy as np,torch
from boundary_model import build_boundary

class BoundaryEnsemble(torch.nn.Module):
    def __init__(self,models):
        super().__init__();self.models=torch.nn.ModuleList(models)
    def forward(self,x):
        probability=torch.stack([model(x).float().sigmoid() for model in self.models]).mean(0)
        return torch.logit(probability.clamp(1e-6,1-1e-6))

def load_boundary(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    members=ck.get('members',[ck]);models=[]
    for member in members:
        model=build_boundary(member.get('args',{}).get('arch','small'));model.load_state_dict(member['model']);models.append(model)
    model=BoundaryEnsemble(models) if len(models)>1 else models[0]
    return model.cuda().eval()

@torch.inference_mode()
def correct_boundary(model,image,prob,strength=.5,tta=4):
    yy,xx=np.where(prob>.05)
    if len(xx)<4:return prob
    side=int(np.ceil(max(128,xx.max()-xx.min()+25,yy.max()-yy.min()+25)/8)*8)
    cx=(xx.min()+xx.max()+1)/2;cy=(yy.min()+yy.max()+1)/2;left=int(round(cx-side/2));top=int(round(cy-side/2));h,w=prob.shape
    x0=max(0,left);y0=max(0,top);x1=min(w,left+side);y1=min(h,top+side)
    a=x0-left;b=y0-top;c=left+side-x1;d=top+side-y1
    gray=image[y0:y1,x0:x1,0].astype(np.float32)/255
    gray=cv2.copyMakeBorder(gray,b,d,a,c,cv2.BORDER_REFLECT_101)
    prior=cv2.copyMakeBorder(prob[y0:y1,x0:x1],b,d,a,c,cv2.BORDER_CONSTANT,value=0)
    inp=torch.from_numpy(np.stack([gray,prior])).cuda()[None]
    inp=torch.cat([torch.rot90(inp,k,(-2,-1)) for k in range(tta)],0)
    with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(inp).float().sigmoid()
    pred=torch.stack([torch.rot90(pred[k,0],-k,(-2,-1)) for k in range(tta)]).mean(0).cpu().numpy()
    result=prob.copy();result[y0:y1,x0:x1]=prob[y0:y1,x0:x1]*(1-strength)+pred[b:b+y1-y0,a:a+x1-x0]*strength
    return result
