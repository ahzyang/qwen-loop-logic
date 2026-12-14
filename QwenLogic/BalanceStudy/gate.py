"""Routing policy shared by model evaluation and the independent CPU audit."""
import numpy as np

TRIALS=(.50,.60,.70,.80,.85,.90,.925,.95,.975,.99,.995,.999,1.01)
LAYERS=(19,29,48)

def confidence(z):
    return 1/np.exp(z.astype(float)-z.max(-1,keepdims=True)).sum(-1)

def apply(z,thresholds):
    c=confidence(z[:,:2])
    return np.where(c[:,0]>=thresholds[0],0,np.where(c[:,1]>=thresholds[1],1,2))

def choose(z,y):
    assert z.shape==(len(y),3,4)
    ok=(z.argmax(-1)==y[:,None])
    last=int(ok[:,2].sum())
    c=confidence(z[:,:2])
    best=None
    for a in TRIALS:
        for b in TRIALS:
            t=np.where(c[:,0]>=a,0,np.where(c[:,1]>=b,1,2))
            count=int(ok[np.arange(len(t)),t].sum())
            if count+len(y)*.003<last:continue
            cost=int(np.array(LAYERS)[t].sum())
            rank=(cost,-count,-a,-b)
            if best is None or rank<best[0]:
                best=rank,dict(thresholds=[a,b],correct=count,full_correct=last,
                                exit_counts=np.bincount(t,minlength=3).tolist(),layer_sum=cost)
    return best[1]
