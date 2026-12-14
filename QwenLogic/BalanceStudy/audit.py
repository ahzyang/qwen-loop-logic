"""Recompute paired results from the saved scores. CPU only, NumPy and stdlib."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,hashlib,io,json
import numpy as np
from gate import apply,choose,LAYERS

ROOT=Path(__file__).resolve().parent
JOINT=ROOT.parent/'JointStudy'
LAB=ROOT.parent/'LoopLab'
RUN=ROOT/'runs'
SEEDS=(42,43,44)
SPLITS=('dev','test','exam','national','reserve','fresh')
LETTERS=np.array(list('ABCD'))

def read(path):
    return json.loads(path.read_text('utf-8-sig'))

def dataset_index():
    idx=defaultdict(list)
    path=LAB/'data/eval_index.csv'
    if not path.is_file():path=JOINT/'data/eval_index.csv'
    with path.open(encoding='utf-8-sig',newline='') as fp:
        for r in csv.DictReader(fp):
            if r['split'] in SPLITS:
                idx[r['split']].append((r['id'],'ABCD'.index(r['gold']),int(r['stem_group'])))
    manifest=read(ROOT/'exam_index.json')
    assert manifest['n']==222 and sum(manifest['excluded'].values())+manifest['n']==870
    for split,ids in [('exam',[r['id'] for r in manifest['items']]),('reserve',read(JOINT/'reserve_index.json')['ids'])]:
        main=RUN/'k1-42/exam.npz' if split=='exam' else JOINT/'runs/one-42/reserve.npz'
        with np.load(main,allow_pickle=False) as ref:
            assert ref['ids'].tolist()==ids and len(set(ids))==len(ids)
            idx[split]=[(q,int(y),i) for i,(q,y) in enumerate(zip(ids,ref['gold']))]
    assert [len(idx[s]) for s in SPLITS]==[1562,1594,222,93,474,1024]
    return idx

def load(root,model,split,rows,n):
    path=root/model/(split+'.npz')
    with np.load(path,allow_pickle=False) as dat:
        assert set(dat.files)=={'ids','gold','logits'} and dat['ids'].tolist()==[r[0] for r in rows],path
        assert np.array_equal(dat['gold'],[r[1] for r in rows]),path
        assert dat['logits'].shape==(len(rows),n,4) and np.isfinite(dat['logits']).all(),path
        return dat['logits']

def acc(hit):
    return dict(pct=round(float(hit.mean()*100),4),per_seed_pct=(100*hit.mean(-1)).round(4).tolist(),
                counts=hit.sum(-1).astype(int).tolist())

def comparisons(events,pairs,groups):
    """Resample clusters after averaging the matched seeds and (where present) permutations."""
    rng=np.random.default_rng(62194)
    _,gi=np.unique(groups,return_inverse=True)
    sizes=np.bincount(gi)
    m=len(sizes)
    w=[];out={}
    for left,right in pairs:
        a,b=events[left],events[right]
        assert a.shape==b.shape==(3,len(groups))
        d=a.astype(float)-b.astype(float)
        rec=dict(pp=round(float(d.mean()*100),4),per_seed_pp=(d.mean(1)*100).round(4).tolist())
        if a.dtype==b.dtype==bool:
            fixed=(a&~b).sum(1);spoiled=(b&~a).sum(1)
            rec.update(fixed=fixed.tolist(),spoiled=spoiled.tolist(),net=(fixed-spoiled).tolist())
            assert np.array_equal(fixed-spoiled,d.sum(1))
        tag=left+'-'+right
        assert tag not in out
        out[tag]=rec
        # Every entry is a multiple of 1/12 (three seeds x up to four orders).
        per=np.rint(d.mean(0)*12)
        assert np.allclose(per/12,d.mean(0))
        w.append(np.bincount(gi,weights=per))
    sums=np.stack(w)
    draws=[]
    for _ in range(50):
        ind=rng.integers(0,m,(200,m))
        denom=sizes[ind].sum(1)
        draws.append(np.stack([100*v[ind].sum(1)/(12*denom) for v in sums]))
    ci=np.quantile(np.concatenate(draws,axis=1),[.025,.975],axis=1).T.round(4).tolist()
    for r,bounds in zip(out.values(),ci):r['ci95']=bounds
    return out

def training(control=False):
    results={};dev={}
    for k in (1,3):
        details=[]
        for s in SEEDS:
            x=read(RUN/f'k{k}-{s}.json')
            assert (x['k'],x['seed'],x['chosen'],x['params'],x['micro'])==(k,s,3,596049920,4100)
            assert x['initial_gap']<.05 and x['physical_gpu'] in (2,7)
            history=x['history']
            assert [h['step'] for h in history]==[267,534,801]
            for t in history:
                p=t['plan']
                assert p['protected']==25 and sum(p['positions'])==12126 and p['updates']==267
                assert len(p['sha256'])==64
            dev[k,s]=history[-1]['dev']['correct']
            if k==3:
                ref=read(RUN/f'k1-{s}.json')
                assert all(a['plan']==b['plan'] for a,b in zip(ref['history'],history))
                assert x['initial_gap']==ref['initial_gap']
            details.append(dict(seed=s,physical_gpu=x['physical_gpu'],dev_pct=[h['dev']['pct'] for h in history],
                                seconds=round(sum(h['seconds'] for h in history),3),
                                peak_gib=max(h['peak_gib'] for h in history),
                                train_tokens=sum(h['plan']['tokens'] for h in history)))
        results['k'+str(k)]=dict(details=details,mean_seconds=round(float(np.mean([r['seconds'] for r in details])),3),
                                   peak_gib=max(r['peak_gib'] for r in details))
    results['matched_epoch_hashes']=9
    if control:
        details=[]
        for s in SEEDS:
            ref=read(RUN/f'k1-{s}.json')
            x=read(RUN/f'noaug-{s}.json')
            assert x['k']==1 and x['params']==596049920 and x['seed']==s
            assert x['initial_gap']==ref['initial_gap'] and x['chosen']==3 and x['physical_gpu'] in (2,7)
            assert len(x['history'])==3
            for src,r in zip(ref['history'],x['history']):
                p=r['plan']
                assert p['changed']==0 and p['updates']==267 and src['step']==r['step']
                assert src['plan']['sha256']==p['paired_augmented_sha256']
                assert src['plan']['microbatches']==p['microbatches']
            dev[0,s]=x['history'][-1]['dev']['correct']
            details.append(dict(seed=s,physical_gpu=x['physical_gpu'],dev_pct=[h['dev']['pct'] for h in x['history']],
                          seconds=round(sum(h['seconds'] for h in x['history']),3),
                          peak_gib=max(h['peak_gib'] for h in x['history'])))
        results['noaug']=dict(details=details,mean_seconds=round(float(np.mean([r['seconds'] for r in details])),3),
                              peak_gib=max(r['peak_gib'] for r in details))
    return results,dev

def diagnostics(rows,split,y,seed,last):
    path=RUN/f'diag-{seed}.json'
    d=read(path)
    assert d['head_trainable']==8200 and d['train_features']==12126 and d['seed']==seed
    folder='diag-'+str(seed)
    z=load(RUN,folder,split,rows,6)
    assert np.array_equal(z[:,1],last)
    assert d[split]['beta_correct']==int((z[:,0].argmax(-1)==y).sum())
    if split=='dev':
        grid=load(RUN,folder,'grid',rows,5)
        assert np.array_equal(grid[:,0],last)
        for i,r in enumerate(d['grid']):
            assert r['correct']==int((grid[:,i].argmax(-1)==y).sum())
        best=max(range(5),key=lambda i:(d['grid'][i]['correct'],-abs(d['grid'][i]['beta']),-d['grid'][i]['nll']))
        assert d['beta']==d['grid'][best]['beta'] and np.array_equal(z[:,0],grid[:,best])
    result=dict(corrected=z[:,0].argmax(-1))
    gates={}
    for label,cols in [('hard',[2,3,1]),('soft',[4,5,1])]:
        routes=z[:,cols]
        gate=d[label+'_gate']
        if split=='dev':assert gate==choose(routes,y)
        idx=apply(routes,gate['thresholds'])
        pred=routes.argmax(-1)
        result[label+'1']=pred[:,0]
        result[label+'2']=pred[:,1]
        result[label]=pred[np.arange(len(y)),idx]
        gates[label]=idx
        assert d[split][label]['exits']==np.bincount(idx,minlength=3).tolist()
        assert d[split][label]['correct']==int((result[label]==y).sum())
    if split=='test':
        result['live']=load(RUN,folder,'live',rows,1)[:,0].argmax(-1)
        route=np.load(RUN/folder/'live_stage.npy',allow_pickle=False)
        assert route.shape==(len(y),) and set(route.tolist())<={0,1,2}
        assert d['timing']['measured']['exits']==np.bincount(route,minlength=3).tolist()
        assert d['timing']['measured']['correct']==int((result['live']==y).sum())
        assert d['timing']['full_correct']==int((last.argmax(-1)==y).sum())
        gates['live']=route
    return result,gates

def evaluate(split,rows,dev,extra,control):
    y=np.array([r[1] for r in rows]);groups=np.array([r[2] for r in rows])
    assert len({r[0] for r in rows})==len(y) and set(y.tolist())<={0,1,2,3}
    vals=defaultdict(list);stages=defaultdict(list);rot=defaultdict(list)
    for s in SEEDS:
        a=load(RUN,f'k1-{s}',split,rows,2)
        b=load(RUN,f'k3-{s}',split,rows,4 if split in ('dev','test') else 2)
        if split=='dev':
            for k,logits in [(1,a[:,0]),(3,b[:,1])]:
                assert dev[k,s]==int((logits.argmax(-1)==y).sum())
        out=dict(single=a[:,0].argmax(-1),singleK3=a[:,1].argmax(-1),
                 loopK1=b[:,0].argmax(-1),loop=b[:,1].argmax(-1))
        if control:
            ref=load(RUN,f'noaug-{s}',split,rows,1)[:,0]
            out['noaug']=ref.argmax(-1)
            if split=='dev':assert (out['noaug']==y).sum()==dev[0,s]
            if split=='test':
                shifts=[load(RUN,f'noaug-{s}',f'rot{j}',rows,1)[:,0] for j in [1,2,3]]
                rot['noaug'].append(np.stack([ref]+shifts))
        if split in ('dev','test'):
            out.update(loopK2=b[:,2].argmax(-1),loopK4=b[:,3].argmax(-1))
        if split!='exam':
            oldroot=JOINT/'runs' if split=='reserve' else LAB/'runs'
            out['prior1']=load(oldroot,f'one-{s}',split,rows,1)[:,0].argmax(-1)
            out['priorJoint']=load(JOINT/'runs',f'joint13-{s}',split,rows,2)[:,1].argmax(-1)
        elif extra:
            for tag in ('prior1','priorJoint'):
                out[tag]=load(RUN,f'{tag}-{s}',split,rows,1)[:,0].argmax(-1)
        if split=='test':
            for key,k,z in [('single',1,a[:,0]),('loop',3,b[:,1])]:
                seq=np.stack([z]+[load(RUN,f'k{k}-{s}',f'rot{j}',rows,1)[:,0] for j in (1,2,3)])
                rot[key].append(seq)
            # Historical control uses the same rows and shifts but differs in microbatch size.
            prev=load(LAB/'runs',f'one-{s}',split,rows,1)[:,0]
            prior=[load(JOINT/'runs',f'rot{j}-one-{s}',split,rows,1)[:,0] for j in (1,2,3)]
            rot['prior1'].append(np.stack([prev]+prior))
            selected=sorted(range(len(y)),key=lambda j:hashlib.sha256(rows[j][0].encode()).digest())[:round(len(y)*5/7)]
            mix=a[:,0].copy()
            mix[selected]=(mix[selected]+rot['single'][-1][2,selected])*.5
            out['budget']=mix.argmax(-1)
        if extra:
            diag,ids=diagnostics(rows,split,y,s,b[:,1])
            out.update(diag)
            for k,t in ids.items():stages[k].append(t)
        for key,v in out.items():vals[key].append(v)
    vals={key:np.stack(items) for key,items in vals.items()}
    hit={key:v==y for key,v in vals.items()}
    res=dict(n=len(y),stems=len(np.unique(groups)),metrics={k:acc(v) for k,v in hit.items()})
    pairs=[('loop','single'),('loop','loopK1'),('singleK3','single'),('loop','singleK3')]
    if 'prior1' in hit:pairs.extend([('single','prior1'),('loop','priorJoint')])
    if control:pairs.append(('single','noaug'))
    if split in ('test','dev'):pairs.extend([('loop','loopK2'),('loopK4','loop')])
    if extra:
        pairs.extend([('corrected','loop'),('corrected','single'),('soft','loop'),('hard','loop'),('soft','hard'),
                      ('soft1','hard1'),('soft2','hard2')])
        res['exits']={}
        for k,all_ids in stages.items():
            ids=np.stack(all_ids)
            res['exits'][k]=dict(stage_counts=np.bincount(ids.ravel(),minlength=3).tolist(),
                                   mean_layers=round(float(np.array(LAYERS)[ids].mean()),5),
                                   mean_rounds=round(float(ids.mean()+1),5))
        if split=='test':
            res['live_vs_replay']=dict(stage_mismatch=int((np.stack(stages['soft'])!=np.stack(stages['live'])).sum()),
                                        answer_mismatch=int((vals['soft']!=vals['live']).sum()))
            pairs.append(('live','loop'))
    if split=='test':
        res['budget']=dict(extra_calls=len(selected),average_layers=round(28*(1+len(selected)/len(y)),5))
        pairs.extend([('loop','budget'),('budget','single')])
        res['orders']={}
        for key,items in rot.items():
            z=np.stack(items)
            choice=z.argmax(-1)
            ok=choice==y
            assert np.array_equal(choice[:,0],vals[key])
            same=(choice==choice[:,0:1]).all(1)
            events=dict(mean=ok.mean(1),consistent=same,all=ok.all(1),ensemble=z.mean(1).argmax(-1)==y)
            for tag,v in events.items():hit[key+'_'+tag]=v
            res['orders'][key]={'by_order_pct':(ok.mean((0,2))*100).round(4).tolist(),
                                 **{tag:round(float(v.mean()*100),4) for tag,v in events.items()}}
        pairs += [('loop_'+t,'single_'+t) for t in ['mean','consistent','all','ensemble']]
        pairs += [('single_'+t,'prior1_'+t) for t in ['mean','consistent','all','ensemble']]
        if control:
            pairs += [('single_'+t,'noaug_'+t) for t in ['mean','consistent','all','ensemble']]
            pairs += [('noaug_mean','noaug')]
        pairs += [('loop_mean','loop'),('single_mean','single')]
    if split=='exam':
        if extra:
            res['fixed_external']={}
            for tag in ('raw','numeric','jev'):
                z=load(RUN,tag,split,rows,1)[:,0].argmax(-1)
                res['fixed_external'][tag]=acc((z==y)[None])
        info=read(ROOT/'exam_index.json')['items']
        res['cuts']={}
        for name,mask in [('recent',[q['year']>=2025 for q in info]),('key_match',[q['key_match'] for q in info])]+[
                         (k,[q['kind']==k for q in info]) for k in ['strengthen','weaken','other']]:
            res['cuts'][name]=dict(n=sum(mask),**{k:acc(hit[k][:,mask]) for k in ['single','loop']})
    res['paired']=comparisons(hit,pairs,groups)
    return res,vals,{k:np.stack(t) for k,t in stages.items()}

def audit(extra=True,control=True):
    out=dict(seeds=list(SEEDS),bootstrap=dict(seed=62194,replicates=10000,unit='stem'),datasets={})
    out['training'],dev=training(control)
    buffer=[]
    for split,rows in dataset_index().items():
        d,vals,stages=evaluate(split,rows,dev,extra,control)
        out['datasets'][split]=d
        m=d['metrics'];p=d['paired']['loop-single']
        print(split,d['n'],m['single']['pct'],m['loop']['pct'],p['pp'],p['ci95'],p['net'],flush=True)
        for j,s in enumerate(SEEDS):
            for i,(item,gold,_) in enumerate(rows):
                buffer.append(dict(split=split,id=item,seed=s,gold=LETTERS[gold],
                     **{k:LETTERS[v[j,i]] for k,v in vals.items()},
                     **{k+'_round':int(v[j,i])+1 for k,v in stages.items()}))
    if extra:
        devices=[read(RUN/f'diag-{s}.json') for s in SEEDS]
        timings={k:[round(float(np.median(d['timing']['seconds'][k])),5) for d in devices] for k in ('one','three','early')}
        out['diagnostics']=dict(betas=[d['beta'] for d in devices],median_seconds=timings,
           elapsed_ratio=round(sum(timings['early'])/sum(timings['three']),5),
           stage_thresholds=[{k:d[k+'_gate']['thresholds'] for k in ('hard','soft')} for d in devices])
    fields=list(dict.fromkeys(k for row in buffer for k in row))
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
    writer.writerows(buffer)
    return out,stream.getvalue()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--main-only',action='store_true')
    ns=cli.parse_args()
    if not __debug__:raise ValueError('Keep assertions enabled')
    results,rows=audit(not ns.main_only,not ns.main_only)
    if not ns.main_only:
        metrics=ROOT/'summary.json'; pred=ROOT/'predictions.csv'
        if ns.write:
            metrics.write_bytes((json.dumps(results,indent=1,ensure_ascii=False)+'\n').encode())
            pred.write_bytes(rows.encode('utf-8-sig'))
        assert results==read(metrics) and rows==pred.read_text('utf-8-sig')
        print('Verified',len(rows.splitlines())-1,'prediction rows, 9 paired schedules and all contrasts.')
