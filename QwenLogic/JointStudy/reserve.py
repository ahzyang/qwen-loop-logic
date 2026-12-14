"""Build a disjoint holdout from unused MTR-QA logic examples, without touching previous splits."""
from pathlib import Path
import sys,json,runpy,hashlib,tempfile,shutil
from collections import Counter

HERE=Path(__file__).resolve().parent
Q=HERE.parent
sys.path.insert(0,str(Q))
import corpus

def read(f):return json.loads(f.read_text('utf-8'))
def main(raw):
    lab=Q/'LoopLab'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'LoopLab').mkdir()
        (root/'RecurStudy/external').mkdir(parents=True)
        for rel in ('LoopLab/split_extra.py','RecurStudy/external/ceval.json','RecurStudy/external/mtr.json'):
            shutil.copyfile(Q/rel,root/rel)
        old=sys.argv
        try:
            sys.argv=['split_extra.py',str(raw)]
            groups=runpy.run_path(str(root/'LoopLab/split_extra.py'),run_name='__main__')
        finally:sys.argv=old
        for key,rows in groups['parts'].items():
            p=lab/'data'/f'{key}.json'
            if key=='aux' and not p.exists():p=p.with_name('aux_train.json')
            assert read(p)==rows
    seen=groups['ref']+groups['old']+groups['parts']['fresh']+groups['parts']['aux']
    used={str(r['example_id']) for r in seen}
    stems={corpus.key(r) for r in seen}
    rem=groups['logic'][4096:]
    keep=[]
    for r in rem:
        k=corpus.key(r)
        if k and k not in stems and str(r['example_id']) not in used:
            keep.append(r)
            stems.add(k)
            used.add(str(r['example_id']))
    assert len(keep)>300 and all(r['group']=='logic' for r in keep)
    target=HERE/'data'
    target.mkdir(exist_ok=True)
    rawbytes=json.dumps(keep,ensure_ascii=False,indent=1).encode()
    info=dict(source=read(lab/'data/source.json')['source'],source_md5=hashlib.md5(raw.read_bytes()).hexdigest(),
              pool=len(rem),n=len(keep),sha256=hashlib.sha256(rawbytes).hexdigest(),
              selection='Unused logic tail after 1024+3072, remove prior or duplicate IDs and normalized stems',
              ids=[r['example_id'] for r in keep])
    manifest=HERE/'reserve_index.json'
    if manifest.exists():assert read(manifest)==info
    (target/'reserve.json').write_bytes(rawbytes)
    manifest.write_bytes((json.dumps(info,indent=1)+'\n').encode())
    print('New holdout',len(keep),info['sha256'])
if __name__=='__main__':main(Path(sys.argv[1]))
