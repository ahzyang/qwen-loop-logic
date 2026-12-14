"""Run matched endpoint tests, feedback diagnostics, and genuine conditional execution.
Usage: python measure.py 2 main 1-42 3-42  or  python measure.py 7 diag 3-42
"""
import sys,hashlib,time
from paths import Q,HERE,RUN,init_card
if __name__=='__main__':init_card(int(sys.argv[1]))
from evaluate_joint import eval_rows,init,base,Damped,load,predict,batches
from common import np,torch,corpus,score,store_scores,save,get
from reverse import reordered_batches
from exits import last_state,fit_heads
from gate import choose,apply,LAYERS

SPLITS=('dev','test','exam','national','reserve','fresh')
BETAS=(0.,-.25,.25,-.50,.50)

def data(tok):
    rows=eval_rows()
    f=HERE/'data/exam.json'
    catalog=get(HERE/'exam_index.json')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==catalog['sha256']
    rows['exam']=get(f)
    assert [r['example_id'] for r in rows['exam']]==[r['id'] for r in catalog['items']]
    rows={s:rows[s] for s in SPLITS}
    sets={k:batches(v,tok) for k,v in rows.items()}
    return rows,sets

def main_eval(name,net,k,rows,sets,rot):
    folder=RUN/name
    cfg=get(RUN/(name+'.json'))
    assert cfg['history'][-1]['step']==801 and cfg['k']==k
    for split,ds in sets.items():
        depths=[1,3]
        if k==3 and split in ('test','dev'):depths+=[2,4]
        z=predict(net,ds,depths)
        stats=[score(u,ds[1])['correct'] for u in z.unbind(1)]
        if split=='dev':
            assert stats[depths.index(k)]==cfg['history'][-1]['dev']['correct'],stats
        store_scores(folder,split,rows[split],z)
        print('RESULT',name,split,depths,stats,flush=True)
    for offset,(dev,inv) in rot.items():
        z=predict(net,dev,[k])[...,inv]
        store_scores(folder,'rot'+str(offset),rows['test'],z)
        print('ROTATE',name,offset,score(z[:,0],dev[1])['correct'],flush=True)
    print('DONE main',name,flush=True)

def step(net,h,pe,pos,prev=None,beta=0.):
    q=net.segment(h,9,19,pe,pos)
    u=torch.lerp(h.float(),q.float(),1./3)
    delta=None
    if beta!=0:
        delta=q.float()-h.float()
        if prev is not None:u.add_(delta-prev,alpha=beta/3)
    return u.to(q.dtype),delta

def tail(net,h,pe,pos,end):
    h=net.segment(h,19,28,pe,pos)
    h=net.base.model.norm(h[torch.arange(len(h),device=h.device),end])
    with torch.autocast('cuda',enabled=False):
        return h.float()@net.base.lm_head.weight[32:36].float().T

@torch.no_grad()
def trace(net,ds,beta=0.,extract=False):
    bs,y,_=ds
    z=torch.empty((len(y),4),device='cuda')
    feats=torch.empty((len(y),2,1024),device='cuda') if extract else None
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x,end,ids in bs:
            h,pe,pos=net.prefix(x)
            d=None
            for j in range(3):
                h,d=step(net,h,pe,pos,d,beta)
                if extract and j<2:feats[ids,j]=last_state(h,end)
            z[ids]=tail(net,h,pe,pos,end)
    return z,feats

@torch.no_grad()
def live(net,ds,heads,thresholds):
    """Physically discard rows at their first accepted early exit. No tail at exits 1 or 2."""
    bs,y,_=ds
    z=torch.empty((len(y),4),device='cuda')
    exits=torch.full((len(y),),2,device='cuda',dtype=torch.long)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x,end,ids in bs:
            h,pe,pos=net.prefix(x)
            assert pe[0].shape[0]==1
            for j in range(3):
                h,_=step(net,h,pe,pos)
                if j==2:
                    z[ids]=tail(net,h,pe,pos,end)
                    break
                if thresholds[j]>1:continue
                logits=heads.predict(last_state(h,end),j)
                stop=logits.softmax(-1).amax(-1)>=thresholds[j]
                out=ids[stop]
                z[out]=logits[stop]
                exits[out]=j
                keep=~stop
                ids=ids[keep]
                if len(ids)==0:break
                h=h[keep];end=end[keep]
    return z,exits

def metrics(z,y,stage):
    code=np.bincount(stage,minlength=3)
    return dict(correct=score(z,y)['correct'],exits=code.tolist(),
                mean_layers=round(float(code@np.array(LAYERS)/len(y)),6))

def benchmark(net,ds,heads,thresholds,folder,rows):
    tasks={'one':lambda:predict(net,ds,[1]),'three':lambda:predict(net,ds,[3]),
           'early':lambda:live(net,ds,heads,thresholds)}
    durations={s:[] for s in tasks}
    labels=list(tasks)
    small=(ds[0][:1],ds[1],ds[2])
    live(net,small,heads,thresholds)
    repeats=[]
    for i in range(3):
        for tag in labels[i:]+labels[:i]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            out=tasks[tag]()
            torch.cuda.synchronize()
            durations[tag].append(round(time.perf_counter()-start,5))
            if tag=='early':
                z,idx=out
                repeats.append((z.argmax(-1).cpu().numpy(),idx.cpu().numpy()))
            elif tag=='three':
                ref=out[:,0].argmax(-1).cpu().numpy()
    assert all(np.array_equal(x,rep) for a in repeats[1:] for x,rep in zip(a,repeats[0]))
    # Record the measured route, including any small BF16 batch-shape differences.
    store_scores(folder,'live',rows,z[:,None])
    np.save(folder/'live_stage.npy',repeats[0][1].astype('u1'),allow_pickle=False)
    return dict(seconds=durations,full_correct=int((ref==ds[1].cpu().numpy()).sum()),
                measured=metrics(z,ds[1],repeats[0][1]))

def diagnostic(name,net,seed,train,rows,sets):
    folder=RUN/('diag-'+str(seed))
    folder.mkdir(exist_ok=True)
    cfg=dict(seed=seed,train_features=len(train[1]),head_trainable=2*(1024+1)*4,device=int(sys.argv[1]))
    net.requires_grad_(False).eval()
    ztr,xtr=trace(net,train,extract=True)
    cfg['teacher_train_correct']=score(ztr,train[1])['correct']
    heads={}
    for key in ['hard','soft']:
        heads[key],cfg[key+'_loss']=fit_heads(xtr,train[1],ztr,seed,key=='soft')
    del xtr,ztr
    torch.save({key:m.state_dict() for key,m in heads.items()},RUN/f'heads-{seed}.pt')
    print('HEADS',name,cfg['teacher_train_correct'],flush=True)
    for split in ('dev','test','exam','reserve','national','fresh'):
        ds=sets[split]
        final,feats=trace(net,ds,extract=True)
        y=ds[1]
        with np.load(RUN/name/(split+'.npz'),allow_pickle=False) as raw:
            assert np.array_equal(final.cpu().numpy(),raw['logits'][:,1]),split
        if split=='dev':
            candidates=[final]+[trace(net,ds,beta)[0] for beta in BETAS[1:]]
            store_scores(folder,'grid',rows[split],torch.stack(candidates,1))
            trials=[dict(beta=b,**score(z,y)) for b,z in zip(BETAS,candidates)]
            chosen=max(range(len(trials)),key=lambda i:(trials[i]['correct'],-abs(BETAS[i]),-trials[i]['nll']))
            beta=BETAS[chosen];cfg.update(beta=beta,grid=trials)
            corrected=candidates[chosen]
        else:corrected=trace(net,ds,beta)[0] if beta else final
        fields=[corrected,final]
        stats=dict(beta_correct=score(corrected,y)['correct'])
        for key,m in heads.items():
            z=m(feats)
            fields+=list(z.unbind(1))
            logits=torch.cat([z,final[:,None]],1)
            arr=logits.cpu().numpy()
            if split=='dev':
                cfg[key+'_gate']=choose(arr,y.cpu().numpy())
            codes=apply(arr,cfg[key+'_gate']['thresholds'])
            policy_z=logits[torch.arange(len(y),device=y.device),torch.as_tensor(codes,device=y.device)]
            stats[key]=metrics(policy_z,y,codes)
        store_scores(folder,split,rows[split],torch.stack(fields,1))
        cfg[split]=stats
        save(RUN/f'diag-{seed}.json',cfg)
        print('POLICY',name,split,'beta',beta,stats,flush=True)
    cfg['timing']=benchmark(net,sets['test'],heads['soft'],cfg['soft_gate']['thresholds'],folder,rows['test'])
    save(RUN/f'diag-{seed}.json',cfg)
    print('DONE diag',name,cfg['timing'],flush=True)

def run(mode,tasks):
    assert mode in ('diag','main')
    init(42)
    tok,lm=base()
    net=Damped(lm).eval()
    rows,sets=data(tok)
    rot={}
    if mode=='main':
        for offset in (1,2,3):
            order=[(i+offset)%4 for i in range(4)]
            inv=[order.index(j) for j in range(4)]
            rot[offset]=(reordered_batches(rows['test'],tok,order),inv)
    else:train=batches(corpus.load()[0],tok)
    for pair in tasks:
        k,s=map(int,pair.split('-'))
        name=f'k{k}-{s}'
        load(net,RUN/(name+'.pt'))
        print('BEGIN',mode,name,flush=True)
        if mode=='main':main_eval(name,net,k,rows,sets,rot)
        else:
            assert k==3
            diagnostic(name,net,s,train,rows,sets)

if __name__=='__main__':run(sys.argv[2],sys.argv[3:])
