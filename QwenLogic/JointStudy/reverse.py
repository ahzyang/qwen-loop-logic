"""Exploratory DCBA and cyclic-order stress tests. Always restore content indices before comparing."""
import sys
from device import Q,OUT,pin
if __name__=='__main__':pin(int(sys.argv[1]))
import torch
from evaluate_joint import base,init,record,eval_rows,predict,load,Damped
from common import prepare

def reordered_batches(rows,tok,order,limit=9500):
    sequences=[ids for ids,_ in prepare(rows,tok,order=order)]
    left=sorted(range(len(rows)),key=lambda i:len(sequences[i]))
    entries=[]
    while left:
        n=1
        while n<len(left) and (n+1)*len(sequences[left[n]])<=limit:n+=1
        ix,left=left[:n],left[n:]
        length=len(sequences[ix[-1]])
        x=torch.tensor([sequences[j]+[0]*(length-len(sequences[j])) for j in ix],device='cuda')
        ends=torch.tensor([len(sequences[j])-1 for j in ix],device='cuda')
        entries.append((x,ends,torch.tensor(ix,device='cuda')))
    return entries,torch.tensor([r['answer'] for r in rows],device='cuda'),sum(map(len,sequences))

def test(seeds,rotate=False):
    init(42)
    tok,lm=base()
    net=Damped(lm)
    rows=eval_rows()
    orders={'reverse':(3,2,1,0)}
    if rotate:
        orders={f'rot{i}':tuple((j+i)%4 for j in range(4)) for i in (1,2,3)}
    sets={(tag,s):reordered_batches(rows[s],tok,order) for tag,order in orders.items()
          for s in ('test','reserve','national')}
    for seed in seeds:
        for kind,folder,depths in [('one',Q/'LoopLab/runs',[1]),('joint13',OUT,[1,3])]:
            name=kind+'-'+str(seed)
            load(net,folder/(name+'.pt'))
            for (tag,k),ds in sets.items():
                z=predict(net,ds,depths)
                inv=[orders[tag].index(j) for j in range(4)]
                assert [orders[tag][i] for i in inv]==list(range(4))
                record(tag+'-'+name,k,rows[k],z[...,inv])
    print('DONE',list(orders),seeds,flush=True)

if __name__=='__main__':test([int(s) for s in sys.argv[2:] if s!='--rotate'],'--rotate' in sys.argv)
