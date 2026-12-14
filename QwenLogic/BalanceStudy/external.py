"""Check prior and independently published same-base models on the fixed 222 questions.
The public adapter was trained on other tasks. These rows do not enter the main comparison.
"""
import sys,hashlib
from paths import Q,HERE,RUN,init_card
if __name__=='__main__':init_card(int(sys.argv[1]))
from evaluate_joint import base,load,init,batches,Damped,predict
from common import get,store_scores,score
from jev import merge,scores,encode

def evaluate():
    init(42)
    src=HERE/'data/exam.json'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==get(HERE/'exam_index.json')['sha256']
    rows=get(src)
    tok,lm=base()
    net=Damped(lm).eval().requires_grad_(False)
    ds=batches(rows,tok)
    def save(name,z):
        store_scores(RUN/name,'exam',rows,z)
        print(name,score(z[:,0],ds[1]),flush=True)
    save('raw',predict(net,ds,[1]))
    seq=[encode(tok,r) for r in rows]
    save('numeric',scores(lm,tok,seq)[:,None])
    merge(lm)
    save('jev',scores(lm,tok,seq)[:,None])
    for seed in (42,43,44):
        for old,root,k,tag in [('one','LoopLab',1,'prior1'),('joint13','JointStudy',3,'priorJoint')]:
            load(net,Q/root/'runs'/f'{old}-{seed}.pt')
            save(f'{tag}-{seed}',predict(net,ds,[k]))
    print('DONE external',flush=True)

if __name__=='__main__':evaluate()
