"""Pin one process to physical GPU 2 or 7 before importing torch, without editing older studies."""
import os
import sys
from pathlib import Path
from subprocess import check_output

ROOT = Path(__file__).resolve().parent
Q = ROOT.parent
OUT = ROOT / 'runs'
sys.path[:0] = [str(Q/'LoopLab'),str(Q/'RecurStudy'),str(Q),str(Q/'DepthStudy')]
import gpu_policy

def pin(card):
    if card not in (2, 7):
        raise ValueError('This run only permits physical GPU 2 or 7')
    table=check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    records=[[s.strip() for s in line.split(',')] for line in table.splitlines()]
    gpu_policy.ALLOWED=(2,7)
    idx,uid=gpu_policy.choose(str(card),records)
    assert idx==card
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    gpu_policy.select()
    assert os.environ['CUDA_VISIBLE_DEVICES']==uid
    OUT.mkdir(exist_ok=True)
    print('Physical GPU',card,flush=True)
