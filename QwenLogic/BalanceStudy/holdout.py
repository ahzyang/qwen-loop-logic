"""Build the 2022-26 text-only external check, excluding overlaps before inference.
Use original data locally. No source scripts, explanations or HTML are used as inputs.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json, sqlite3, sys, hashlib, re, unicodedata

HERE=Path(__file__).resolve().parent
Q=HERE.parent
AB='ABCD'
DB_SHA='43a52be2cb6b004be7f037cbe0b74c64cefffef1022b7da2769118fff2284bf6'
OTHER_SHA='43c63da5a40ac5098ac80d9008aa7367a47470726bcb6b1aaddfc726be30e723'
def digest(v):return hashlib.sha256(v).hexdigest()
def norm(v):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',v).lower())
def option(v):return norm(re.sub(r'^[A-D]\s*[.．、:：）)]\s*','',v.strip()))
def choices(q):return '|'.join(sorted(map(option,q['options'])))
def grams(v):return {v[j:j+6] for j in range(len(v)-5)}
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def reference(root):
    import importlib.util
    spec=importlib.util.spec_from_file_location('corpus',root/'corpus.py')
    corpus=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corpus)
    for split in corpus.load():yield from split
    for path in ('data/external.json','data/extra.json','RecurStudy/external/ceval.json',
                 'RecurStudy/external/mtr.json','LoopLab/data/fresh.json'):
        yield from read(root/path)
    p=root/'LoopLab/data/aux_train.json'
    if not p.exists():p=p.with_name('aux.json')
    yield from read(p)
    p=Q/'JointStudy/data/reserve.json'
    assert digest(p.read_bytes())==read(Q/'JointStudy/reserve_index.json')['sha256']
    yield from read(p)

def main(db,other,root=Q):
    assert digest(db.read_bytes())==DB_SHA and digest(other.read_bytes())==OTHER_SHA
    conn=sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    conn.execute('PRAGMA trusted_schema=OFF')
    conn.execute('PRAGMA query_only=ON')
    conn.row_factory=sqlite3.Row
    rows=list(conn.execute("""SELECT qid,year,stem,options,answer,kadian,has_image,doubt,material,material_ref,qtype
             FROM questions WHERE category='逻辑判断' AND year BETWEEN '2022' AND '2026' ORDER BY qid"""))
    conn.close()
    assert len(rows)==870
    # Secondary source can only flag suspect keys; it never supplies extra questions.
    alt=defaultdict(list)
    for row in map(json.loads,other.read_text('utf-8-sig').splitlines()):
        if row['code']!='PD-LJ' or set(row['opts'])!=set(AB) or row['ans'] not in tuple(AB):continue
        k=choices(dict(options=list(row['opts'].values())))
        if len(k)>=19:alt[k].append((grams(norm(row['stem'])),option(row['opts'][row['ans']])))
    excluded=Counter();pool=[];meta=[];post=defaultdict(list)
    for row in rows:
        if row['has_image'] or row['doubt'] or row['material'] or row['material_ref'] or row['qtype']!='single':
            excluded['media_group_or_doubt']+=1;continue
        data=json.loads(row['options'])
        assert ''.join(o['key'] for o in data)==AB and [o['key'] for o in data if o['is_answer']]==[row['answer']]
        opts=[o['label'].strip() for o in data]
        stem=row['stem'].strip()
        if (len(norm(stem))<28 or not all(opts) or len(set(map(option,opts)))!=4 or
            re.search(r'如图所示|如下图|如上图|下图所示|如下表|下表中|上图中|上文材料|根据材料|上述材料|上述资料|所给材料|正确答案为|【答案】|答案[:：]\s*[A-D]|<img|https?://',' '.join([stem]+opts))):
            excluded['incomplete']+=1;continue
        a=AB.index(row['answer'])
        public_id='exam-'+digest(('kg-'+row['qid']).encode())[:15]
        q=dict(text=stem,question='',options=opts,answer=a,example_id=public_id)
        g=grams(norm(stem))
        matches=[v for h,v in alt[choices(q)] if len(g & h)>=.6*len(g | h)]
        if any(v!=option(opts[a]) for v in matches):
            excluded['keys_disagree']+=1;continue
        for t in g:post[t].append(len(pool))
        pool.append((q,g))
        sub=row['kadian']
        label='weaken' if '削弱' in sub else ('strengthen' if '加强' in sub else 'other')
        meta.append(dict(id=public_id,year=int(row['year']),kind=label,key_match=bool(matches)))
    # Inverted index restricted to candidate grams keeps memory low.
    rejected=set();seen=set();answers=set()
    def add(r,index=-1):
        x=norm(r['text']); s=norm(r['text']+r['question'])
        seen.add(s)
        if len(x)>=28:seen.add(x)
        c=choices(r)
        if len(c)>=19:answers.add(c)
        g=grams(s)
        counts=Counter()
        for t in g:counts.update(post.get(t,()))
        for j,common in counts.items():
            if j<=index:continue
            n=len(pool[j][1])
            if common>=.60*(n+len(g)-common) or common>=max(20,.80*min(n,len(g))):
                rejected.add(j)
    count=0
    for q in reference(root):add(q);count+=1
    fresh=[];keys=[]
    for i,(r,g) in enumerate(pool):
        if norm(r['text']) in seen or choices(r) in answers or i in rejected:
            excluded['duplicate_or_near']+=1;continue
        add(r,i);fresh.append(r);keys.append(meta[i])
    assert len(fresh)+sum(excluded.values())==len(rows) and len(fresh)==len({q['example_id'] for q in fresh})>0
    payload=json.dumps(fresh,ensure_ascii=False,separators=(',',':')).encode()
    attrs=dict(n=len(fresh),candidates=len(rows),reference=count,excluded=dict(excluded),sha256=digest(payload),
               corroborated=sum(k['key_match'] for k in keys),items=keys)
    out=HERE/'exam_index.json'
    if out.exists():assert read(out)==attrs
    (HERE/'data').mkdir(exist_ok=True)
    (HERE/'data/exam.json').write_bytes(payload)
    out.write_bytes((json.dumps(attrs,indent=1)+'\n').encode())
    print({k:v for k,v in attrs.items() if k!='items'})
    print(Counter(r['year'] for r in keys),Counter(r['kind'] for r in keys),Counter(r['answer'] for r in fresh))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
