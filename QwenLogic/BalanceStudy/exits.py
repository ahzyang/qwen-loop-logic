"""Small heads over a frozen trajectory. Only the first two exits add parameters."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def last_state(h,end):
    # No future token, future layer or target is used by a live gate.
    u=h[torch.arange(len(h),device=h.device),end].float()
    return F.rms_norm(u,(u.shape[-1],),eps=1e-6)

class Heads(nn.Module):
    def __init__(self,x):
        super().__init__()
        self.register_buffer('center',x.mean(0))
        self.register_buffer('scale',x.std(0).clamp(min=.01))
        self.w=nn.Parameter(torch.zeros((2,x.shape[-1],4),device=x.device))
        self.b=nn.Parameter(torch.zeros((2,4),device=x.device))
    def predict(self,x,j):
        with torch.autocast('cuda',enabled=False):
            return (x.float()-self.center[j])/self.scale[j]@self.w[j]+self.b[j]
    def forward(self,x):
        return torch.stack([self.predict(x[:,j],j) for j in range(2)],1)

def fit_heads(x,y,teacher,seed,distill):
    assert not x.requires_grad and not teacher.requires_grad
    assert tuple(x.shape)==(12126,2,1024)
    heads=Heads(x)
    opt=torch.optim.AdamW(heads.parameters(),lr=.002,weight_decay=.05)
    rng=torch.Generator().manual_seed(seed+5600)
    temperature=2.
    target=(teacher/temperature).softmax(-1)
    history=[]
    for ep in range(10):
        opt.param_groups[0]['lr']=.002*(1-.09*ep)
        total=torch.zeros((),device=x.device)
        for ix in torch.randperm(len(y),generator=rng).to(x.device).split(256):
            opt.zero_grad(set_to_none=True)
            z=heads(x[ix])
            loss=F.cross_entropy(z.flatten(0,1),y[ix].repeat_interleave(2))
            if distill:
                kl=F.kl_div((z/temperature).log_softmax(-1),
                            target[ix,None,:].expand_as(z),reduction='none').sum(-1).mean()
                loss=(loss+temperature**2*kl)*.5
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ix)
        history.append(round(float(total)/len(y),6))
    assert np.isfinite(history).all()
    return heads.eval().requires_grad_(False),history
