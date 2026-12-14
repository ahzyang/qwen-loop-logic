"""Full-parameter supervised K=1 and K=3 branches on the same questions."""
import sys,random,math,time
from device import pin,Q,OUT
if __name__=='__main__':
    pin(int(sys.argv[1]))
import torch
from torch import nn
from inner import Damped,predict
from common import init,corpus,batches,base,score,save,save_net,loss

def train(seed):
    init(seed)
    tok,lm=base()
    tr,dv,_=corpus.load()
    bs,y,nt=batches(tr,tok)
    valid=batches(dv,tok)
    net=Damped(lm)
    torch.manual_seed(seed)
    rng=random.Random(seed)
    test=predict(net,valid,[1])[:,0]
    ref=torch.load(Q/'cache/dev.pt',map_location='cpu',weights_only=True)['z'].cuda()
    gap=float((test-ref).abs().max())
    assert gap<.05
    name='joint13-'+str(seed)
    p=[v for v in net.parameters() if v.requires_grad]
    n=sum(v.numel() for v in p)
    assert n==596049920
    master=[nn.Parameter(v.detach().float().clone()) for v in p]
    opt=torch.optim.AdamW(master,lr=1e-5,weight_decay=.02,fused=True)
    total=len(bs)*3
    assert total==801 and len(tr)==12126
    w=max(1,int(.06*total))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/w if i<w else .1+.9*.5*(1+math.cos(math.pi*(i-w)/(total-w))))
    best=(-1,-1e9)
    cfg=dict(method='joint13',seed=seed,updates=total,params=n,max_initial_diff=gap,train_tokens=nt,
             dev_depth=3,history=[],physical_gpu=int(sys.argv[1]))
    print('start',name,n,len(bs),gap,score(test,valid[1]),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for ep in (1,2,3):
        net.train()
        ids=list(range(len(bs)));rng.shuffle(ids)
        num=0; layercost=0
        torch.cuda.synchronize()
        t=time.perf_counter()
        for j,b in enumerate(ids):
            x,end,ix=bs[b]
            layercost+=int(x.numel())*(9+19+39)
            size=max(1,3200//x.shape[1])
            opt.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
            for start in range(0,len(ix),size):
                sel=slice(start,start+size)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pre=net.prefix(x[sel])
                    z1=net.run_budget(*pre,end[sel],1)
                    z3=net.run_budget(*pre,end[sel],3)
                    val=(loss(z1,y[ix[sel]])+loss(z3,y[ix[sel]])).sum()/(2*len(ix))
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
        v=predict(net,valid,[1,3])
        met=score(v[:,1],valid[1])
        q=(met['correct'],-met['nll'])
        if q>best:
            best=q;cfg['chosen']=ep;save_net(net,OUT/(name+'.pt'))
        record=dict(epoch=ep,layer_tokens=layercost,loss=float(num)/len(y),dev=met,
                    dev1=score(v[:,0],valid[1]),seconds=round(seconds,3),
                    peak=round(torch.cuda.max_memory_allocated()/2**30,3))
        cfg['history'].append(record)
        save(OUT/(name+'.json'),cfg)
        print('epoch',record,flush=True)
    print('DONE',name,cfg['chosen'],flush=True)
if __name__=='__main__':
    for seed in map(int,sys.argv[2:]):
        train(seed)
        torch.cuda.empty_cache()
