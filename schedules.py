"""Rebuild the 31B schedules in memory. Running this file compares bytes without modifying the freeze."""
from pathlib import Path
import csv,hashlib,io,json,collections
ROOT=Path(__file__).resolve().parent
SEED="gemma-4-31b-binding-condition-2026-12-25-rayan-pal"
def encode(a):
    return json.dumps(a,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def key(x):return sha((SEED+'|'+x).encode())
def read(name):return [json.loads(x) for x in (ROOT/name).read_bytes().splitlines()]
def schedule():
    bank=read('rendered.jsonl')
    first=['B.en.E','B.en.G','B.en.H','B.en.F','C.en.dotted.removed_condition','C.en.dotted.removed_sun']
    def order(r):
        case=r['case_ids'][0]
        if not r['thinking'] and case in first:return (0,first.index(case))
        return (1,key('order|'+r['input_ids_sha256']))
    n=0
    for group,r in enumerate(sorted(bank,key=order),1):
        k=r['case_ids'][0]
        for i in range(101):
            n+=1
            mode='on' if r['thinking'] else 'off'
            yield dict(trial=n,group=group,batch=1 if i<=50 else 2,arm='sample' if i else 'greedy',
                       case=k,aliases=r['case_ids'][1:],thinking=mode,rep=i,
                       seed_hex=key(f'draw|{k}|{mode}|{i}') if i else None,temperature='0.7' if i else None,
                       max_new_tokens=512 if r['thinking'] else 128,input_tokens=r['token_count'],
                       message_sha256=r['message_sha256'],rendered_sha256=r['rendered_sha256'],ids_sha256=r['input_ids_sha256'])
def contrasts(frame):
    if frame=='D.en':
        E,G,H,F=['D.en.'+k for k in ('ORIGINAL.key','REVERSED.key','REVERSED.lock','ORIGINAL.lock')]
    else:E,G,H,F=[frame+'.'+j for j in 'EGHF']
    return [(E,G,H),(G,E,F),(H,F,E),(F,H,G)] # recipient, opposite-status fixed-input donor, same status
def jobs():
    # Each batch has an unmodified first row for the identical batch shape.
    n=0
    for d,(r,x,_) in enumerate(contrasts('B.en')):
        for layer in range(60):
            for head in [-1]+list(range(32)):
                n+=1
                yield dict(job=n,stage='discovery' if d<2 else 'reversal',recipient=r,donor=x,same=None,
                           site='residual' if head<0 else 'head',layer=layer,head=None if head<0 else head,
                           rows=['clean','self','swap'])
    roles=['selected_residual','selected_head','control_residual','control_head']
    for f in ['B.en','B.es','B.ru','B.ja','B.zh','D.en']:
        for r,x,s in contrasts(f):
            for site in roles:
                n+=1
                yield dict(job=n,stage='validation',site=site,layer=None,head=None,recipient=r,donor=x,
                          same=s,rows=['clean','self','swap','same','norm','previous'],norm_seed=key(f'norm|{n}'))
    for c in ['speech','something','value']:
        for x in ['B.en.E','B.en.G']:
            for site in roles:
                n+=1
                yield dict(job=n,stage='unrelated',site=site,layer=None,head=None,recipient='A.en.primary.matched_'+c,
                           donor=x,same=None,rows=['clean','self','swap'])
def tables():
    t=list(schedule());j=list(jobs())
    def lines(data):return b''.join(encode(i)+b'\n' for i in data)
    def sheet(data):
        s=io.StringIO(newline='');cols=list(dict.fromkeys(c for entry in data for c in entry))
        w=csv.DictWriter(s,fieldnames=cols,lineterminator='\n');w.writeheader()
        for e in data:w.writerow({k:' '.join(v) if isinstance(v,list) else v for k,v in e.items()})
        return s.getvalue().encode()
    index=[dict(group=i['group'],case=i['case'],aliases=i['aliases'],thinking=i['thinking'],start=i['trial'],end=i['trial']+100,
                greedy=1,samples=100,token_limit=i['max_new_tokens'],prompt_tokens=i['input_tokens'],ids_sha256=i['ids_sha256']) for i in t if i['rep']==0]
    return {'schedule.jsonl':lines(t),'trials.csv':sheet(t),'groups.csv':sheet(index),
            'causal_schedule.jsonl':lines(j),'causal.csv':sheet(j)}
if __name__=='__main__':
    for name,data in tables().items():
        if data!=(ROOT/name).read_bytes():raise SystemExit(name+' mismatch')
        print(name,sha(data))
