"""A separate, roughly scale-matched reference: Qwen2.5-0.5B-Instruct."""
import sys,random,math,time
from device import ROOT,Q,OUT,pin
if __name__=='__main__':pin(int(sys.argv[1]))
from evaluate_joint import eval_rows,record,load
from common import corpus,batches,prepare,init,save,save_net,score,loss
import torch
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer

class Choice(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm=AutoModelForCausalLM.from_pretrained(str(ROOT/'model'),local_files_only=True,
                      dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').requires_grad_(True)
    def forward(self,x,end):
        h=self.lm.model(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
        with torch.autocast('cuda',enabled=False):
            return h[torch.arange(len(h),device=x.device),end].float()@self.lm.lm_head.weight[32:36].float().T

def reference_batches(tr,tok):
    # Reuse Qwen3 batch membership/order so both models make exactly 267 updates per epoch.
    old=AutoTokenizer.from_pretrained(str(Q/'model'),local_files_only=True)
    bs,y,_=batches(tr,old)
    seq=prepare(tr,tok)
    out=[]
    for _,_,idx in bs:
        ii=idx.tolist()
        length=max(len(seq[j][0]) for j in ii)
        x=torch.tensor([seq[j][0]+[0]*(length-len(seq[j][0])) for j in ii],device='cuda')
        end=torch.tensor([len(seq[j][0])-1 for j in ii],device='cuda')
        out.append((x,end,idx))
    return out,y,sum(len(r[0]) for r in seq)

@torch.no_grad()
def predict(net,ds):
    bs,y,_=ds
    z=torch.empty(len(y),4,device=y.device)
    net.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x,end,ix in bs:z[ix]=net(x,end)
    return z

def train(tok,seed,tr,ds,rows,raw):
    init(seed)
    net=Choice()
    valid=ds['dev']
    if raw:
        for k,r in rows.items():record('q25-original',k,r,predict(net,ds[k])[:,None])
    bs,y,nt=reference_batches(tr,tok)
    net.train()
    torch.manual_seed(seed)
    rng=random.Random(seed)
    budget_rng=random.Random(2026+seed)
    name='q25-'+str(seed)
    p=[v for v in net.parameters() if v.requires_grad]
    n=sum(v.numel() for v in p)
    master=[nn.Parameter(v.detach().float().clone()) for v in p]
    opt=torch.optim.AdamW(master,lr=1e-5,weight_decay=.02,fused=True)
    total=len(bs)*3
    assert total==801 and len(tr)==12126
    w=max(1,int(.06*total))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/w if i<w else .1+.9*.5*(1+math.cos(math.pi*(i-w)/(total-w))))
    best=(-1,-1e9)
    cfg=dict(method='Qwen2.5-0.5B-Instruct',seed=seed,updates=total,params=n,train_tokens=nt,
             dev_depth=1,history=[],physical_gpu=int(sys.argv[1]))
    print('start',name,n,len(bs),nt,flush=True)
    torch.cuda.reset_peak_memory_stats()
    for ep in (1,2,3):
        net.train()
        ids=list(range(len(bs)));rng.shuffle(ids)
        num=0; layercost=0
        torch.cuda.synchronize()
        t=time.perf_counter()
        for j,b in enumerate(ids):
            x,end,ix=bs[b]
            layercost+=int(x.numel())*24
            budget=budget_rng.randint(1,4)
            size=max(1,[0,7600,5400,4200,3500][budget]//x.shape[1])
            opt.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
            for start in range(0,len(ix),size):
                sel=slice(start,start+size)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=net(x[sel],end[sel])
                    val=loss(z,y[ix[sel]]).sum()/len(ix)
                val.backward()
                num=num+val.detach()*len(ix)
            with torch.no_grad():
                for v,f in zip(p,master):
                    f.grad=v.grad.float()
                    v.grad=None
            grad=torch.nn.utils.clip_grad_norm_(master,1.,error_if_nonfinite=True)
            opt.step();sch.step()
            with torch.no_grad():torch._foreach_copy_(p,master)
            if j in (0,9,len(bs)-1) or j%60==59:
                print(ep,j,'loss',round(float(num)/sum(len(bs[idx][0]) for idx in ids[:j+1]),4),
                      'grad',round(float(grad),3),'mem',round(torch.cuda.max_memory_allocated()/2**30,2),
                      'sec',round(time.perf_counter()-t,1),flush=True)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-t
        met=score(predict(net,valid),valid[1])
        q=(met['correct'],-met['nll'])
        if q>best:
            best=q;cfg['chosen']=ep;save_net(net,OUT/(name+'.pt'))
        record1=dict(epoch=ep,layer_tokens=layercost,loss=float(num)/len(y),dev=met,
                     seconds=round(seconds,3),peak=round(torch.cuda.max_memory_allocated()/2**30,3))
        cfg['history'].append(record1)
        save(OUT/(name+'.json'),cfg)
        print('epoch',record1,flush=True)
    load(net,OUT/(name+'.pt'))
    for k,r in rows.items():
        z=predict(net,ds[k])
        if k=='dev':
            assert score(z,valid[1])['correct']==best[0]
        record(name,k,r,z[:,None])
    print('DONE',name,cfg['chosen'],flush=True)

if __name__=='__main__':
    init(42)
    rows=eval_rows()
    tok=AutoTokenizer.from_pretrained(str(ROOT/'model'),local_files_only=True)
    assert [tok.encode(s,add_special_tokens=False) for s in 'ABCD']==[[32],[33],[34],[35]]
    tr=corpus.load()[0]
    ds={k:batches(v,tok) for k,v in rows.items()}
    for seed in map(int,sys.argv[2:]):
        train(tok,seed,tr,ds,rows,seed==42)
        torch.cuda.empty_cache()
