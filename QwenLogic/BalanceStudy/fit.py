"""One random schedule, independent training at exactly K=1 or exactly K=3."""
import sys, math, hashlib, re, random, time, json
from paths import Q,HERE,RUN,init_card
if __name__=='__main__':init_card(int(sys.argv[1]))
from inner import Damped,predict
from common import torch,np,nn,base,init,corpus,batches,loss,score,save,save_net
from extract import prompt

ORIG=(0,1,2,3)
KEEP=re.compile(r'选项[A-DＡ-Ｄ]|[A-DＡ-Ｄ]选项|[A-DＡ-Ｄ][项、和与][A-DＡ-Ｄ]|以上(?:都|各|选项|皆)|前[两三]项|上述(?:各项|选项)')
MICRO=4100

def schedules(tr,seed):
    rng=random.Random(100003+seed)
    initial=[tuple(rng.sample(range(4),4)) for _ in tr]
    keep=[any(KEEP.search(o) for o in r['options']) for r in tr]
    for offset in (0,1,2):
        yield [ORIG if guard else o[offset:]+o[:offset] for o,guard in zip(initial,keep)],keep

def make_epoch(tr,tok,groups,order,sched,keep,cuts=None):
    prompts=[prompt(r,tok,p)[0] for r,p in zip(tr,sched)]
    seq=tok(prompts,add_special_tokens=False,padding=False,truncation=False)['input_ids']
    targets=[p.index(r['answer']) for r,p in zip(tr,sched)]
    assert all(p[y]==r['answer'] and sorted(p)==list(ORIG) for r,p,y in zip(tr,sched,targets))
    h=hashlib.sha256()
    h.update(np.array(sched,dtype='u1').tobytes())
    h.update(np.array(targets,dtype='u1').tobytes())
    packed=[]; padded=0; micro=0
    for i in order:
        ids=groups[i]
        n=max(len(seq[j]) for j in ids)
        v=np.zeros((len(ids),n),dtype='<i8')
        for a,j in enumerate(ids):v[a,:len(seq[j])]=seq[j]
        ends=np.array([len(seq[j])-1 for j in ids],dtype='<i8')
        size=max(1,MICRO//n) if cuts is None else cuts[len(packed)]
        h.update(np.array([i,len(ids),n,size,*ids],dtype='<i8').tobytes())
        h.update(v.tobytes());h.update(ends.tobytes())
        padded+=v.size;micro+=math.ceil(len(ids)/size)
        packed.append((torch.from_numpy(v).cuda(),torch.from_numpy(ends).cuda(),
                       torch.tensor([targets[j] for j in ids],device='cuda'),size))
    info=dict(sha256=h.hexdigest(),protected=sum(keep),changed=sum(p!=ORIG for p in sched),
              positions=np.bincount(targets,minlength=4).tolist(),tokens=sum(map(len,seq)),
              padded=padded,microbatches=micro,updates=len(packed))
    return packed,info

def fit(k,seed,card,control=False):
    assert k in [1,3] and seed in [42,43,44]
    if control:assert k==1
    name=f'noaug-{seed}' if control else f'k{k}-{seed}'
    path=RUN/(name+'.json')
    if path.exists() or (RUN/(name+'.pt')).exists():raise FileExistsError(name)
    init(seed)
    tok,lm=base()
    tr,dv,_=corpus.load()
    bs,_,_=batches(tr,tok)
    groups=[x[2].tolist() for x in bs]
    del bs
    assert len(groups)==267 and sorted(sum(groups,[]))==list(range(12126))
    valid=batches(dv,tok)
    net=Damped(lm)
    ref=torch.load(Q/'cache/dev.pt',map_location='cpu',weights_only=True)['z'].cuda()
    gap=float((predict(net,valid,[1])[:,0]-ref).abs().max())
    assert gap<.05
    torch.manual_seed(seed)
    rng=random.Random(seed)
    params=[p for p in net.parameters() if p.requires_grad]
    n=sum(p.numel() for p in params)
    assert n==596049920
    master=[nn.Parameter(v.detach().float().clone()) for v in params]
    opt=torch.optim.AdamW(master,lr=1e-5,weight_decay=.02,fused=True)
    total=801; w=int(.06*total)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/w if i<w else .1+.9*.5*(1+math.cos(math.pi*(i-w)/(total-w))))
    cfg=dict(name=name,seed=seed,k=k,params=n,physical_gpu=card,initial_gap=gap,micro=MICRO,
             torch=str(torch.__version__),history=[],chosen=3)
    step=0
    torch.cuda.reset_peak_memory_stats()
    print('START',name,'same-checkpoint maxdiff',gap,flush=True)
    for ep,(sched,keep) in enumerate(schedules(tr,seed),1):
        order=list(range(len(groups)));rng.shuffle(order)
        train,info=make_epoch(tr,tok,groups,order,sched,keep)
        if control:
            # Rebuild and verify the original randomized batches, then only restore the
            # option order and its labels. Reuse row groups and every microbatch cut.
            ref=json.loads((RUN/f'k1-{seed}.json').read_text('utf-8'))['history'][ep-1]['plan']
            assert ref==info
            cuts=[item[-1] for item in train]
            del train
            train,info=make_epoch(tr,tok,groups,order,[ORIG]*len(tr),keep,cuts)
            assert info['changed']==0 and info['microbatches']==ref['microbatches']
            info['paired_augmented_sha256']=ref['sha256']
        print('PLAN',name,ep,info,flush=True)
        net.train()
        seen=0; num=torch.zeros((),device='cuda')
        torch.cuda.synchronize(); start=time.perf_counter()
        for x,end,y,size in train:
            opt.zero_grad(set_to_none=True);net.zero_grad(set_to_none=True)
            for j in range(0,len(y),size):
                sub=slice(j,j+size)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=net(x[sub],end[sub],k)
                    val=loss(z,y[sub]).sum()/len(y)
                val.backward()
                num+=val.detach()*len(y)
            with torch.no_grad():
                for v,f in zip(params,master):
                    f.grad=v.grad.float()
                    v.grad=None
            grad=torch.nn.utils.clip_grad_norm_(master,1.,error_if_nonfinite=True)
            opt.step();sch.step()
            with torch.no_grad():torch._foreach_copy_(params,master)
            seen+=len(y); step+=1
            if step%40==0 or step%267 in (1,10,0):
                print(name,ep,step,'loss',round(float(num)/seen,4),'grad',round(float(grad),3),
                      'gib',round(torch.cuda.max_memory_allocated()/2**30,2),'sec',round(time.perf_counter()-start,1),flush=True)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        assert seen==12126
        dev=score(predict(net,valid,[k])[:,0],valid[1])
        cfg['history'].append(dict(ep=ep,step=step,plan=info,dev=dev,loss=round(float(num)/seen,7),
                       seconds=round(seconds,3),peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3)))
        print('DEV',name,ep,dev,flush=True)
        save(path,cfg)
        del train
    assert step==801
    save_net(net,RUN/(name+'.pt'))
    print('DONE',name,flush=True)

if __name__=='__main__':
    for task in sys.argv[2:]:
        method,seed=task.split('-')
        fit(1 if method=='noaug' else int(method),int(seed),int(sys.argv[1]),control=method=='noaug')
        torch.cuda.empty_cache()
