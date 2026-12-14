"""Score the untuned Qwen3 chat checkpoint with the same input and answer selection as the joint models."""
import sys
from device import pin
if __name__=='__main__':pin(int(sys.argv[1]))
from evaluate_joint import init,eval_rows,record,base,Damped,predict,batches

if __name__=='__main__':
    init(42)
    tok,lm=base()
    net=Damped(lm).eval()
    for split,rows in eval_rows().items():
        record('q3-original',split,rows,predict(net,batches(rows,tok),[1]))
    print('DONE original',flush=True)
