"""Motion-guided probabilistic radar nowcasting networks, trained from scratch."""
import math
import torch
from torch import nn
from torch.nn import functional as F

THRESHOLDS = [16, 74, 133, 160, 181, 219]

class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(16, cout // 8), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(16, cout // 8), cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cout, max(16, cout//8), 1), nn.SiLU(), nn.Conv2d(max(16,cout//8), cout, 1), nn.Sigmoid())
    def forward(self, x):
        z = F.silu(self.norm1(self.conv1(x)))
        z = self.norm2(self.conv2(z))
        return F.silu(self.skip(x) + z * self.se(z))

class Attention(nn.Module):
    def __init__(self, channels, heads=8):
        super().__init__()
        self.norm = nn.GroupNorm(16, channels)
        self.qkv = nn.Conv2d(channels, channels*3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.heads = heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        b,c,h,w = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,3,self.heads,c//self.heads,h*w).unbind(1)
        z = F.scaled_dot_product_attention(q.transpose(-1,-2), k.transpose(-1,-2), v.transpose(-1,-2))
        return x + self.proj(z.transpose(-1,-2).reshape(b,c,h,w))


def warp(last, flow, steps=12, correction=None):
    """Backward flow is at half resolution and spans two observed timesteps."""
    b,_,h,w = last.shape
    yy,xx = torch.meshgrid(torch.linspace(-1,1,h,device=last.device), torch.linspace(-1,1,w,device=last.device), indexing='ij')
    grid = torch.stack((xx,yy),-1)[None,None]
    f = F.interpolate(flow.float(), (h,w), mode='bilinear',align_corners=False)
    leads = torch.arange(1, steps+1,device=last.device,dtype=torch.float32)[None,:,None,None,None]
    # half-resolution pixels / two observed timesteps -> full-resolution pixels / timestep
    f = f[:,None]*leads
    if correction is not None:
        corr = F.interpolate(correction.float(), (h,w), mode='bilinear',align_corners=False)
        f = f + corr.reshape(b,steps,2,h,w) * leads.sqrt()
    scale = torch.tensor([2/(w-1),2/(h-1)],device=last.device).view(1,1,1,1,2)
    g = grid + f.permute(0,1,3,4,2)*scale
    # expand is safe: each image is independent, including every time lead.
    y = F.grid_sample(last.float()[:,None].expand(-1,steps,-1,-1,-1).reshape(b*steps,1,h,w),g.reshape(b*steps,h,w,2),mode='bilinear',padding_mode='zeros',align_corners=True)
    return y.reshape(b,steps,h,w)

def align_history(x,flow):
    """Align seven recent observations to the last observed location, using input-only flow."""
    b,_,h,w=x.shape
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
    grid=torch.stack((xx,yy),-1)[None,None]
    f=F.interpolate(flow.float(),(h,w),mode='bilinear',align_corners=False)
    times=torch.tensor([12,10,8,6,4,2,1],device=x.device,dtype=torch.float32)
    scale=torch.tensor([2/(w-1),2/(h-1)],device=x.device).view(1,1,1,1,2)
    g=grid+f.permute(0,2,3,1)[:,None]*times[None,:,None,None,None]*scale
    inp=x[:,[0,2,4,6,8,10,11]].float().reshape(b*7,1,h,w)
    return F.grid_sample(inp,g.reshape(b*7,h,w,2),align_corners=True,padding_mode='zeros').reshape(b,7,h,w)


class TemporalHead(nn.Module):
    """Shared spatial refinement with feature exchange between adjacent lead times."""
    def __init__(self, cin, channels=32, depth=3, downsample=1):
        super().__init__()
        self.channels=channels
        self.downsample=downsample
        self.project=nn.Conv2d(cin,12*channels,1)
        self.time=nn.Parameter(torch.zeros(12,channels))
        self.blocks=nn.ModuleList([ResBlock(channels,channels) for _ in range(depth)])
        self.head=nn.Conv2d(channels,7*4,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,x):
        original_size=x.shape[-2:]
        if self.downsample>1:x=F.avg_pool2d(x,self.downsample)
        b,_,h,w=x.shape
        z=self.project(x).reshape(b,12,self.channels,h,w)+self.time[None,:,:,None,None]
        for block in self.blocks:
            c=self.channels//4
            # Exchange information in time, retaining a large unshifted component.
            left=torch.cat((z[:,1:,:c],z[:,-1:,:c]),1)
            right=torch.cat((z[:,:1,c:2*c],z[:,:-1,c:2*c]),1)
            mixed=torch.cat((left,right,z[:,:,2*c:]),2)
            z=block(mixed.reshape(b*12,self.channels,h,w)).reshape(b,12,self.channels,h,w)
        out=self.head(z.reshape(b*12,self.channels,h,w)).reshape(b,12*7*4,h,w)
        if self.downsample>1:out=F.interpolate(out,size=original_size,mode="bilinear",align_corners=False)
        return out


class Nowcaster(nn.Module):
    def __init__(self, width=48, motion=True, blocks=2, attention=True, temporal_channels=0, aligned=False, temporal_downsample=1, global_blocks=0, global_positions=False):
        super().__init__()
        self.config = dict(width=width,motion=motion,blocks=blocks,attention=attention,temporal_channels=temporal_channels,aligned=aligned,temporal_downsample=temporal_downsample,global_blocks=global_blocks,global_positions=global_positions)
        self.motion = motion
        self.aligned = aligned
        ch = [width,width*2,width*4,width*6,width*8]
        cin = 13*4 + (12*4+2 if motion else 0) + (7*4 if aligned else 0)
        self.stem = nn.Sequential(nn.Conv2d(cin,ch[0],3,padding=1,bias=False),nn.GroupNorm(8,ch[0]),nn.SiLU())
        self.enc = nn.ModuleList([nn.Sequential(*[ResBlock(c,c) for _ in range(blocks)]) for c in ch])
        self.down = nn.ModuleList([nn.Conv2d(a,b,3,stride=2,padding=1) for a,b in zip(ch[:-1],ch[1:])])
        self.attn = Attention(ch[-1]) if attention else nn.Identity()
        self.global_blocks=global_blocks
        if global_blocks:
            from multiscale_attention import SpatialTransformer
            self.global_mid=nn.Sequential(*[SpatialTransformer(ch[3],positional=global_positions) for _ in range(global_blocks)])
            self.global_deep=nn.Sequential(*[SpatialTransformer(ch[4],positional=global_positions) for _ in range(global_blocks)])
        self.up = nn.ModuleList([nn.Sequential(ResBlock(ch[i+1]+ch[i],ch[i]),*[ResBlock(ch[i],ch[i]) for _ in range(blocks-1)]) for i in range(3,-1,-1)])
        self.head = nn.Conv2d(ch[0],12*7*4,1)
        self.temporal = TemporalHead(ch[0],temporal_channels,downsample=temporal_downsample) if temporal_channels else None
        self.flowhead = nn.Conv2d(ch[0],24,1) if motion else None
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)
        if motion:
            nn.init.zeros_(self.flowhead.weight)
            nn.init.zeros_(self.flowhead.bias)
        else:
            with torch.no_grad():
                # Initial rainfall climatology, one bias per threshold, time and subpixel.
                b=self.head.bias.reshape(12,7,4)
                b[:,:6] = torch.tensor([-1.,-2.,-3.2,-4.,-4.6,-6.])[None,:,None]
        self.register_buffer('thresholds',torch.tensor(THRESHOLDS,dtype=torch.float32)/255)
    def forward(self, x, flow=None):
        b,_,h,w=x.shape
        if self.motion:
            base = warp(x[:,-1:],flow)
            z = torch.cat((F.pixel_unshuffle(x,2),F.pixel_unshuffle(base.to(x.dtype),2),flow.to(x.dtype)/8),1)
        else:
            base=None
            z=F.pixel_unshuffle(x,2)
        if self.aligned:
            z=torch.cat((z,F.pixel_unshuffle(align_history(x,flow).to(x.dtype),2)),1)
        z=self.stem(z)
        skips=[]
        for i,enc in enumerate(self.enc):
            z=enc(z)
            if self.global_blocks and i==3:z=self.global_mid(z)
            if self.global_blocks and i==4:z=self.global_deep(z)
            skips.append(z)
            if i<4: z=self.down[i](z)
        z=self.attn(z)
        for up,s in zip(self.up,reversed(skips[:-1])):
            z=up(torch.cat((F.interpolate(z,size=s.shape[-2:],mode='bilinear',align_corners=False),s),1))
        raw=self.head(z)
        if self.temporal is not None:raw=raw+self.temporal(z)
        out=F.pixel_shuffle(raw,2).reshape(b,12,7,h,w)
        if self.motion:
            correction = torch.tanh(self.flowhead(z))*8
            adv = warp(x[:,-1:],flow,correction=correction)
            baseline = ((adv[:,:,None]-self.thresholds.view(1,1,6,1,1))/0.10).clamp(-4,4)
            # Retain crisp recent observed structures, while allowing learned growth/decay.
            decay=torch.linspace(1.0,0.65,12,device=x.device).view(1,12,1,1,1)
            logits=out[:,:,:6]+baseline*decay
            mean=out[:,:,6]*0.25+adv
        else:
            adv=None
            logits=out[:,:,:6]
            mean=out[:,:,6]
        return logits,mean,adv


def loss_function(outputs, target, dice_weight=0.6, mode="original", threshold_start=0):
    logits,mean,adv=outputs
    logits=logits.float()
    thresholds=torch.tensor(THRESHOLDS,device=target.device).view(1,1,6,1,1)/255
    truth=(target[:,:,None]>=thresholds).float()
    weights=torch.tensor([1.,1.5,2.,2.5,3.,5.],device=target.device).view(1,1,6,1,1)
    logits=logits[:,:,threshold_start:]
    truth=truth[:,:,threshold_start:]
    weights=weights[:,:,threshold_start:]
    if mode=='balanced':
        # Positive weighting gives rare, long-lead cells a useful likelihood gradient.
        pos_weight=torch.tensor([1.,2.,4.,6.,8.,12.],device=target.device).view(1,1,6,1,1)
        pos_weight=pos_weight[:,:,threshold_start:]
        bce=(F.binary_cross_entropy_with_logits(logits,truth,reduction='none',pos_weight=pos_weight)*weights).mean()
    else:
        bce=(F.binary_cross_entropy_with_logits(logits,truth,reduction='none')*weights).mean()
    p=logits.sigmoid()
    inter=(p*truth).sum((0,1,3,4))
    den=(p+truth).sum((0,1,3,4))
    dice=(1-(2*inter+1)/(den+1)).mean()
    if mode in ('temporal','balanced'):
        ip=(p*truth).sum((0,3,4)).reshape(-1,3,6-threshold_start).sum(1)
        dd=(p+truth).sum((0,3,4)).reshape(-1,3,6-threshold_start).sum(1)
        dice=.5*dice+.5*(1-(2*ip+1)/(dd+1)).mean()
    if mode=='csi':
        # A sharper overlap surrogate concentrates gradient near the forecast decision.
        centers=logits.new_tensor([.40,.35,.30,.28,.26,.23])[threshold_start:]
        margin=logits-torch.logit(centers)[None,None,:,None,None]
        soft=(margin/.5).sigmoid()
        hit=(soft*truth).sum((0,1,3,4))
        union=(truth+soft*(1-truth)).sum((0,1,3,4))
        dice=.5*dice+.5*(1-(hit+1)/(union+1)).mean()
    w=1+2*(target>=74/255)+3*(target>=133/255)+4*(target>=160/255)+5*(target>=181/255)+5*(target>=219/255)
    reg=((mean.float()-target).square()*w).mean()
    # Weak motion supervision preserves useful gradients in the learned flow corrections.
    flowloss = ((adv-target).abs()*(1+2*(target>=74/255))).mean() if adv is not None else target.new_zeros(())
    total=bce+dice_weight*dice+2*reg+0.05*flowloss
    return total,torch.stack((bce.detach(),dice.detach(),reg.detach(),flowloss.detach()))


def probabilities_to_vil(probs, cutoffs=None):
    """Apply fixed held-out calibration and enforce nested exceedance decisions."""
    if cutoffs is None:
        cutoffs=[0.40,0.35,0.30,0.28,0.26,0.23]
    cuts=torch.as_tensor(cutoffs,device=probs.device,dtype=torch.float32)
    if cuts.ndim==1: cuts=cuts[None,None,:,None,None]
    elif cuts.ndim==2: cuts=cuts[None,:,:,None,None]
    yes=probs>=cuts
    # A higher rainfall category necessarily includes all the lower thresholds.
    level=torch.where(yes,torch.arange(1,7,device=probs.device).view(1,1,6,1,1),0).amax(2)
    vals=torch.tensor([0,40,100,146,170,195,235],device=probs.device,dtype=torch.uint8)
    return vals[level]


def build_model(config):
    config=dict(config)
    architecture=config.pop('architecture','unet')
    if architecture=='wide':
        from wide_model import WideNowcaster
        return WideNowcaster(**config)
    if architecture=='wide_simvp':
        from wide_simvp_model import WideSimNowcaster
        return WideSimNowcaster(**config)
    if architecture=='simvp':
        from simvp_model import SimNowcaster
        return SimNowcaster(**config)
    if architecture=='advective':
        from advective_model import AdvectiveNowcaster
        return AdvectiveNowcaster(**config)
    return Nowcaster(**config)
