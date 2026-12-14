"""CPU-only re-score, with question-cluster pairing. Never reads question text or checkpoints."""
from pathlib import Path
import csv,io,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent/'LoopLab'
RUN=ROOT/'runs'
SEEDS=(42,43,44)
PAIRS=(('joint3','one'),('joint3','joint1'),('joint3','damp3'),('damp3','one'),
       ('joint1','one'),('one','q25'),('joint3','q25'),('damp3','q25'),('one','raw3'),('q25','raw25'))
EXTRA=('jev_raw','jev_adapter')
JEVAL=('test','national','reserve')
FULL=('one','damp3','joint1','joint3','q25')
RAW=('raw3','raw25')
ABC=np.array(list('ABCD'))
def read(p):return json.loads(p.read_text('utf-8'))
def index():
    data={}
    table=LAB/'data/eval_index.csv'
    if not table.is_file():table=ROOT/'data/eval_index.csv'
    with table.open(encoding='utf-8-sig',newline='') as fp:
        for r in csv.DictReader(fp):
            data.setdefault(r['split'],[]).append((r['id'],'ABCD'.index(r['gold']),int(r['stem_group'])))
    ids=read(ROOT/'reserve_index.json')['ids']
    with np.load(RUN/'one-42/reserve.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==ids and len(ids)==len(set(ids))==len(f['gold'])
        data['reserve']=[(sid,int(a),i) for i,(sid,a) in enumerate(zip(ids,f['gold']))]
    assert not set(ids)&{i for s,rows in data.items() if s!='reserve' for i,g,c in rows}
    return data

def load(path,ids,gold,n,raw=False):
    with np.load(path,allow_pickle=False) as a:
        assert set(a.files)=={'ids','gold','logits'} and a['ids'].tolist()==ids
        assert np.array_equal(a['gold'],gold)
        z=a['logits']
        assert z.shape==(len(ids),n,4) and np.isfinite(z).all(),path
        return z if raw else z.argmax(-1)

def read_predictions(split,ids,y):
    choices={k:[] for k in FULL}
    def file(root,model,n=1):return load(root/model/(split+'.npz'),ids,y,n)
    for s in SEEDS:
        old=RUN if split=='reserve' else LAB/'runs'
        choices['one'].append(file(old,f'one-{s}')[:,0])
        choices['damp3'].append(file(old,f'damp-{s}',1 if split=='reserve' else 4)[:,0 if split=='reserve' else 2])
        pair=file(RUN,f'joint13-{s}',2)
        choices['joint1'].append(pair[:,0])
        choices['joint3'].append(pair[:,1])
        choices['q25'].append(file(RUN,f'q25-{s}')[:,0])
    for k,model in [('raw3','q3-original'),('raw25','q25-original')]:
        choices[k]=[file(RUN,model)[:,0]]
    if split in JEVAL:
        for k in EXTRA:
            choices[k]=[file(RUN,k.replace('_','-'))[:,0]]
    return {k:np.stack(rows) for k,rows in choices.items()}

def bootstrap(hits,groups,pairs=None):
    # The same sampled stems and seeds are used for every contrast.
    rng=np.random.default_rng(62194)
    _,gi=np.unique(groups,return_inverse=True)
    sizes=np.bincount(gi)
    m=len(sizes)
    results={};weights={}
    if pairs is None:
        pairs=PAIRS+((('jev_adapter','jev_raw'),('jev_raw','raw3')) if 'jev_raw' in hits else ())
    for a,b in pairs:
        x,y=hits[a],hits[b]
        tag=a+'-'+b
        d=x.astype(float)-y.astype(float)
        weights[tag]=np.bincount(gi,weights=d.mean(0))
        results[tag]=dict(pp=round(100*d.mean(),4),per_seed_pp=np.round(d.mean(1)*100,4).tolist(),
                          fixed=(x&~y).sum(1).tolist(),spoiled=(y&~x).sum(1).tolist(),
                          net=d.sum(1).astype(int).tolist())
    samples={tag:[] for tag in results}
    for _ in range(50):
        pick=rng.integers(0,m,(200,m))
        denom=sizes[pick].sum(1)
        for tag,w in weights.items():
            samples[tag].append(100*w[pick].sum(1)/denom)
    for tag,pieces in samples.items():
        results[tag]['ci95']=np.quantile(np.concatenate(pieces),[.025,.975]).round(4).tolist()
    return results

def paired_means(events,groups,pairs):
    """Pair complete seed-by-question grids, including repeated orders, before sampling stems."""
    rng=np.random.default_rng(62194)
    _,gi=np.unique(groups,return_inverse=True)
    sizes=np.bincount(gi)
    m=len(sizes)
    out={}
    weights=[]
    for a,b in pairs:
        d=events[a].astype(float)-events[b].astype(float)
        out[a+'-'+b]=dict(pp=round(float(100*d.mean()),4),per_seed_pp=np.round(d.mean(1)*100,4).tolist())
        weights.append(np.bincount(gi,weights=d.mean(0)))
    draws=[]
    for _ in range(50):
        pick=rng.integers(0,m,(200,m))
        denom=sizes[pick].sum(1)
        draws.append(np.stack([100*w[pick].sum(1)/denom for w in weights]))
    ci=np.quantile(np.concatenate(draws,axis=1),[.025,.975],axis=1).round(4).T.tolist()
    for vals,bounds in zip(out.values(),ci):
        vals['ci95']=bounds
    return out

def stress_test(split,ids,y,groups,pred):
    # Restoring scores before argmax also fixes the tie convention across orders.
    stats={}; events={}; rotation={}
    for key,model,j,n in [('one','one',0,1),('joint1','joint13',0,2),('joint3','joint13',1,2)]:
        root=LAB/'runs' if model=='one' and split!='reserve' else RUN
        def scores(base,pre):
            return np.stack([load(base/(pre+model+'-'+str(s))/(split+'.npz'),ids,y,n,True)[:,j] for s in SEEDS])
        orig=scores(root,'')
        rev=scores(RUN,'reverse-')
        a=orig.argmax(-1); b=rev.argmax(-1)
        assert np.array_equal(a,pred[key])
        correct=(a==y); flipped=(b==y)
        paired=((orig+rev).argmax(-1)==y)
        pct=lambda mask:round(100*float(mask.mean()),4)
        stats[key]=dict(reversed_pct=pct(flipped),same_choice_pct=pct(a==b),both_right_pct=pct(correct&flipped),
                        both_orders_avg_logit_pct=pct(paired),changed=(a!=b).sum(1).tolist(),
                        fixed=(~correct & flipped).sum(1).tolist(),spoiled=(correct & ~flipped).sum(1).tolist(),
                        reverse_hits=flipped.sum(1).tolist())
        events[key]=correct
        events[key+'_reverse']=flipped
        events[key+'_same']=(a==b)
        events[key+'_avg']=paired
        # Every option occupies each position once. Exclude the separate DCBA probe.
        z=np.stack([orig]+[scores(RUN,f'rot{r}-') for r in (1,2,3)])
        options=z.argmax(-1)
        hits=options==y
        constant=(options==a).all(0)
        ensemble=z.mean(0).argmax(-1)==y
        rotation[key]=hits.mean(0)
        rotation[key+'_change']=hits.mean(0)-correct
        rotation[key+'_same']=constant
        rotation[key+'_all']=hits.all(0)
        rotation[key+'_ensemble']=ensemble
        rotation[key+'_base']=correct
        assert np.all(hits.all(0)==(constant&correct))
        stats[key]['cyclic']=dict(pct_by_order=(hits.mean((1,2))*100).round(4).tolist(),
                    mean_pct=pct(hits),same_choice_pct=pct(constant),all_right_pct=pct(hits.all(0)),
                    ensemble_pct=pct(ensemble),by_order_and_seed=hits.sum(-1).tolist())
    stats['paired']=bootstrap(events,groups,[('joint3_reverse','joint3'),('one_reverse','one'),
        ('joint3_same','one_same'),('joint3_same','joint1_same'),('joint3_reverse','one_reverse'),
        ('one_avg','joint3'),('one_avg','one')])
    stats['cyclic_paired']=paired_means(rotation,groups,[
        ('joint3','one'),('joint3','joint1'),('joint3_same','one_same'),('joint3_all','one_all'),
        ('joint3_change','one_change'),('joint3_ensemble','one_ensemble'),('one_ensemble','joint3_base'),
        ('joint3_ensemble','joint3_base'),('joint3','joint3_base'),('one','one_base')])
    return stats

def summary():
    out=dict(seeds=list(SEEDS),bootstrap=dict(seed=62194,replicates=10000,unit='stem'),datasets={},training={})
    old=read(LAB/'summary.json')['datasets']
    stream=io.StringIO(newline='')
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(['split','id','seed','gold',*FULL,*RAW,*EXTRA])
    for split,rows in index().items():
        ids=[r[0] for r in rows]
        y=np.array([r[1] for r in rows])
        groups=np.array([r[2] for r in rows])
        pred=read_predictions(split,ids,y)
        hits={k:z==y[None] for k,z in pred.items()}
        metrics={k:dict(pct=round(100*v.mean(),4),counts=v.sum(1).tolist(),
                        per_seed_pct=np.round(100*v.mean(1),4).tolist()) for k,v in hits.items()}
        if split!='reserve':
            for k,prior in [('one','one'),('damp3','d3')]:
                assert metrics[k]['counts']==old[split]['metrics'][prior]['counts']
        paired=bootstrap(hits,groups)
        for name,delta in paired.items():
            a,b=name.split('-')
            assert abs(metrics[a]['pct']-metrics[b]['pct']-delta['pp'])<.00016
            assert np.array_equal(np.subtract(delta['fixed'],delta['spoiled']),delta['net'])
        out['datasets'][split]=dict(n=len(y),stems=len(np.unique(groups)),metrics=metrics,paired=paired)
        if split in JEVAL:
            out['datasets'][split]['order_stress']=stress_test(split,ids,y,groups,pred)
        print(split,len(y),{k:round(float(v['pct']),2) for k,v in metrics.items()},paired['joint3-one']['ci95'])
        for j,seed in enumerate(SEEDS):
            for i,sid in enumerate(ids):
                writer.writerow([split,sid,seed,ABC[y[i]]]+[ABC[pred[k][j,i]] for k in FULL]+
                                [ABC[pred[k][0,i]] if k in pred else '' for k in RAW+EXTRA])
    for model in ('one','damp','joint13','q25'):
        records=[]
        for j,s in enumerate(SEEDS):
            root=LAB/'runs' if model in ('one','damp') else RUN
            t=read(root/f'{model}-{s}.json')
            assert len(t['history'])==3 and t['updates']==801 and t['seed']==s
            best=max(t['history'],key=lambda x:(x['dev']['correct'],-x['dev']['nll']))
            assert best['epoch']==t['chosen']
            key={'one':'one','joint13':'joint3','q25':'q25','damp':'damp3'}[model]
            expected=(old['dev']['metrics']['d4'] if model=='damp' else out['datasets']['dev']['metrics'][key])
            assert best['dev']['correct']==expected['counts'][j]
            if model=='joint13':
                assert best['dev1']['correct']==out['datasets']['dev']['metrics']['joint1']['counts'][j]
                assert t['physical_gpu'] in (2,7)
                assert t['train_tokens']==read(LAB/'runs'/f'one-{s}.json')['train_tokens']
            if model=='q25':assert t['physical_gpu'] in (2,7) and t['params']==494032768
            if model!='q25':assert t['params']==596049920
            records.append(dict(seed=s,params=t['params'],chosen=t['chosen'],tokens=t['train_tokens'],
                            seconds=round(sum(r['seconds'] for r in t['history']),3),
                            peak_gib=max(r['peak'] for r in t['history']),
                            layer_tokens=sum(r['layer_tokens'] for r in t['history'])))
        out['training'][model]=dict(runs=records,mean_seconds=round(float(np.mean([v['seconds'] for v in records])),3),
                  peak_gib=max(v['peak_gib'] for v in records))
    return out,stream.getvalue()

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    results,rows=summary()
    metrics=ROOT/'summary.json'
    predictions=ROOT/'predictions.csv'
    if '--write' in sys.argv:
        metrics.write_bytes((json.dumps(results,indent=1,ensure_ascii=False)+'\n').encode())
        predictions.write_bytes(rows.encode('utf-8-sig'))
    else:
        assert results==read(metrics)
        assert rows==predictions.read_text(encoding='utf-8-sig')
    print('Verified',len(rows.splitlines())-1,'predictions and all comparison intervals.')
