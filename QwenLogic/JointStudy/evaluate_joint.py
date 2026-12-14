"""Keep raw choice scores for the two prespecified endpoints and an unseen evaluation."""
import sys,hashlib
from device import ROOT, Q, OUT, pin
if __name__=='__main__':pin(int(sys.argv[1]))
import torch
from common import base,batches,corpus,get,store_scores,init,score
from inner import Damped,predict

def eval_rows():
    _,dev,test=corpus.load()
    lab=Q/'LoopLab/data'
    ext=Q/'RecurStudy/external'
    source=ROOT/'data/reserve.json'
    meta=get(ROOT/'reserve_index.json')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['sha256']
    rows=dict(dev=dev,test=test,national=get(Q/'data/external.json')+get(Q/'data/extra.json'),
              fresh=get(lab/'fresh.json'),mtr=get(ext/'mtr.json'),ceval=get(ext/'ceval.json'),
              reserve=get(source))
    assert [r['example_id'] for r in rows['reserve']]==meta['ids']
    return rows

def load(net,path):
    state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    net.load_state_dict(state,strict=True)
    net.eval()

def record(name,split,rows,z):
    store_scores(OUT/name,split,rows,z)
    y=torch.tensor([r['answer'] for r in rows],device=z.device)
    print(name,split,[score(zz,y)['correct'] for zz in z.unbind(1)],flush=True)

def evaluate(seeds):
    init(42)
    tok,lm=base()
    net=Damped(lm)
    rows=eval_rows()
    ds={k:batches(v,tok) for k,v in rows.items()}
    for seed in seeds:
        for kind in ('one','damp','joint13'):
            name=kind+'-'+str(seed)
            folder=OUT if kind=='joint13' else Q/'LoopLab/runs'
            cfg=get(folder/(name+'.json'))
            assert len(cfg['history'])==3
            load(net,folder/(name+'.pt'))
            depths=[1,3] if kind=='joint13' else ([3] if kind=='damp' else [1])
            for k,r in rows.items():
                if kind!='joint13' and k!='reserve':continue
                z=predict(net,ds[k],depths)
                if k=='dev':
                    epoch=cfg['history'][cfg['chosen']-1]
                    assert [score(x,ds[k][1])['correct'] for x in z.unbind(1)]==[
                        epoch['dev1']['correct'],epoch['dev']['correct']]
                record(name,k,r,z)
    print('DONE evaluation',seeds,flush=True)

if __name__=='__main__':evaluate(list(map(int,sys.argv[2:])))
