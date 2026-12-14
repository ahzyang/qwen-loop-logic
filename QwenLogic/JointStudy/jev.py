"""External Qwen3-0.6B adapter, original decision format and a matched unadapted baseline.
Download pinned safetensors locally (see README). No external modeling code is executed.
"""
import hashlib, json, re, sys
from device import ROOT,pin
if __name__=='__main__':pin(int(sys.argv[1]))
import torch
from safetensors.torch import load_file
from evaluate_joint import init,base,eval_rows,record

SRC=ROOT/'model/jev'
REVISION='92727826acf82f170d3c05da74e5784907d3ea5c'
FILES={'adapter_config.json':'d105f2e05ff6715e8c8e9c89265a80f92422f06d1daf21719dbc7add6b1d74ec',
       'adapter_model.safetensors':'64e3e162a3d8b0ca6e29dfea3a76223b7495d0e1e52cb1e156409aafd13adef2'}
TAIL='<|im_start|>assistant\n<think>\n\n</think>\n\nBest answer: ['

@torch.no_grad()
def merge(lm):
    for name,digest in FILES.items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest
    cfg=json.loads((SRC/'adapter_config.json').read_text())
    assert cfg['base_model_name_or_path']=='Qwen/Qwen3-0.6B' and cfg['r']==16 and cfg['lora_alpha']==32
    assert not any(cfg.get(k) for k in ['use_rslora','use_dora','fan_in_fan_out','rank_pattern','alpha_pattern'])
    sd=load_file(str(SRC/'adapter_model.safetensors'),device='cpu')
    n=sum(v.numel() for v in sd.values())
    count=0
    for key,w in lm.named_parameters():
        if not key.endswith('.weight'):continue
        name='base_model.model.'+key[:-7]+'.lora_'
        if name+'A.weight' not in sd:continue
        assert key.split('.')[-2] in cfg['target_modules']
        a,b=[sd.pop(name+s+'.weight').to('cuda',torch.float32) for s in 'AB']
        assert a.shape[0]==b.shape[1]==16
        w.copy_(w.float()+(cfg['lora_alpha']/cfg['r'])*(b@a))
        count+=1
    assert not sd and count==196
    print('LoRA tensors merged into',count,'matrices;',n,'adapter parameters',flush=True)

def encode(tok,r):
    opts=[re.sub('^'+c+r'\s*[.．、:：)）]\s*','',s.strip(),flags=re.I) for c,s in zip('ABCD',r['options'])]
    content='State: '+r['text']+'\n\n'+r['question']+'\nOptions:\n'
    content+=''.join(f'[{i+1}] {s}\n' for i,s in enumerate(opts))
    content+='Select one option. Answer only with its bracketed numeric identifier.'
    prompt=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)+'Best answer: ['
    assert prompt.endswith(TAIL)
    return tok.encode(prompt,add_special_tokens=False)

@torch.inference_mode()
def scores(lm,tok,seq):
    encode_text=lambda s:tok.encode(s,add_special_tokens=False)
    ids=encode_text(TAIL)
    targets=[]
    for i in range(1,5):
        full=encode_text(TAIL+str(i)+']')
        assert full[:-2]==ids
        targets.append(full[-2:])
    order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    ans=torch.empty(len(seq),4,device='cuda')
    while order:
        b=1
        while b<len(order) and b<20 and 4*(b+1)*(len(seq[order[b]])+1)<=9500:b+=1
        chosen=order[:b];order=order[b:]
        length=len(seq[chosen[-1]])+1
        x=torch.tensor([seq[i]+[digit]+[0]*(length-len(seq[i])-1) for i in chosen for digit,_ in targets],device='cuda')
        end=torch.tensor([len(seq[i]) for i in chosen for _ in targets],device='cuda')
        # No attention to future padding. Score both the digit and the closing bracket.
        h=lm.model(input_ids=x,use_cache=False).last_hidden_state
        cols=torch.stack([end-1,end],dim=1)
        h=h[torch.arange(b*4,device='cuda')[:,None],cols]
        logp=lm.lm_head(h).float().log_softmax(-1)
        y=torch.tensor(targets*b,device='cuda')
        ans[chosen]=logp.gather(2,y[...,None]).squeeze(-1).sum(1).view(b,4)
    return ans

def main():
    init(42)
    tok,lm=base()
    lm.eval()
    rows=eval_rows()
    prompts={s:[encode(tok,r) for r in rows[s]] for s in ('test','national','reserve')}
    for model in ['jev-raw','jev-adapter']:
        if model=='jev-adapter':merge(lm)
        for s,seq in prompts.items():
            record(model,s,rows[s],scores(lm,tok,seq)[:,None])
    print('DONE jev',flush=True)

if __name__=='__main__':main()
