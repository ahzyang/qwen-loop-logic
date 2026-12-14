"""Single-pass order augmentation ablation. Same evaluation batches and restored content labels."""
import sys
from paths import RUN,init_card
if __name__=='__main__':init_card(int(sys.argv[1]))
from measure import base,data,Damped,load,init,predict,store_scores,score,get,reordered_batches

def run(seeds):
    init(42)
    tok,lm=base()
    net=Damped(lm).eval()
    rows,sets=data(tok)
    rots={}
    for r in (1,2,3):
        order=[(i+r)%4 for i in range(4)]
        rots[r]=reordered_batches(rows['test'],tok,order),[order.index(i) for i in range(4)]
    for s in seeds:
        name='noaug-'+str(s)
        load(net,RUN/(name+'.pt'))
        for split,ds in sets.items():
            z=predict(net,ds,[1])
            count=score(z[:,0],ds[1])['correct']
            if split=='dev':assert count==get(RUN/(name+'.json'))['history'][2]['dev']['correct']
            store_scores(RUN/name,split,rows[split],z)
            print(name,split,count,flush=True)
        for r,(ds,inv) in rots.items():
            z=predict(net,ds,[1])[...,inv]
            store_scores(RUN/name,'rot'+str(r),rows['test'],z)
            print(name,r,score(z[:,0],ds[1])['correct'],flush=True)
        print('DONE control',name,flush=True)

if __name__=='__main__':run(list(map(int,sys.argv[2:])))
