"""Offline validation. Reconstruct the donor census, schedule, captures, site locks and vector statistics."""
import json,csv,itertools,math
from collections import Counter
from functools import lru_cache
from formation_design import LANG,ID,WORD,PROBES,SHEEN,TARGET,T1,patches,cells,schedule,lines
from formation_plan import Sources,slots
from schedules import ROOT,read,sha,encode

def check_design(meta):
    e=meta['formation']
    cases=read('e_messages.jsonl')
    assert len(cases)==200 and cases==list(cells())
    idx={a['id']:a for a in cases}
    assert len(idx)==200 and len({a['message_sha256'] for a in cases})==200
    core=read('messages.jsonl')+read('ab_messages.jsonl')+read('ba_messages.jsonl')
    raw={x['id']:x['messages'] for x in core}
    assert set(raw)&set(idx)=={'D.'+k+'.book' for k in LANG}
    crossed=set()
    for x in cases:
        text,user=[m['content'] for m in x['messages']]
        i=x['identity']
        assert x['shared']==(x['id'] in raw)
        if x['shared']:assert x['messages']==raw[x['id']]
        assert user==WORD[x['supplied']] and text.count(WORD[x['required']])==1 and SHEEN not in text+user
        assert x['match']==(user in text) and not ('\u05e1' in user)
        if i=='none':assert not any(0x590<=ord(c)<=0x5ff for c in text)
        else:assert text.count(ID[i])==3
        crossed.add((x['language'],i,x['supplied'],x['required']))
    assert crossed==set(itertools.product(LANG,ID,('book','door'),('book','door')))|set(itertools.product(LANG,ID,('light','moon'),('light','moon')))
    ctx=read('e_rendered.jsonl')
    assert len(ctx)==390 and len({v['input_ids_sha256'] for v in ctx})==390
    assert {(v['case_ids'][0],v['thinking']) for v in ctx}==set(itertools.product(set(idx)-set(raw),(True,False)))
    for row in ctx:
        m=idx[row['case_ids'][0]]
        assert m['message_sha256']==row['message_sha256'] and row['input_ids_sha256']==sha(encode(row['input_ids']))
        assert row['input_ids'][-1]==(107 if row['thinking'] else 101)
        assert (row['rendered'].encode().hex(),sha(row['rendered'].encode()))==(row['utf8_hex'],row['rendered_sha256'])
    assert (ROOT/'e_schedule.jsonl').read_bytes()==lines(schedule(ctx))
    seeds=set()
    for n,r in enumerate(slots(),1):
        assert r['trial']==n and r['group']==1+(n-1)//101
        assert r['rep']==(n-1)%101 and r['batch']==1+int(r['rep']>50)
        if r['rep']:seeds.add(r['seed_hex'])
    assert n==65044 and len(seeds)==64400 and None not in seeds
    assert (ROOT/'formation_schedule.jsonl').read_bytes()==lines(patches())
    jobs=read('formation_schedule.jsonl')
    assert len(jobs)==47120 and sum(len(z['rows']) for z in jobs)==163920
    assert Counter(j['task'] for j in jobs)==dict(discovery=3960,replication=35640,identity=3200,rule=3200,path=960,shrt=160)
    panel=Counter()
    for s,j in enumerate(jobs,1):
        assert s==j['slot']
        if j['task']=='shrt':continue
        r=idx[j['recipient']]; d=idx[j['donor']]
        assert r['supplied']==d['supplied']
        if j['task']=='rule':assert r['identity']==d['identity'] and r['match']!=d['match']
        else:assert r['identity']!=d['identity'] and r['required']==d['required']
        if s<=39600:
            assert r['supplied']=='book' and {r['identity'],d['identity']}=={'shin','lamed'}
            panel[j['language'],j['mode'],r['identity'],j['layer'],j['head']]+=1
        else:
            assert j['norm_seed'] not in seeds
            seeds.add(j['norm_seed'])
    assert len(panel)==39600 and set(panel.values())=={1}
    assert e['generation_trials']==39390 and e['shared_cells']==5 and e['sites']==1980
    assert e['intervention_slots']==47120 and e['intervention_rows']==163920
    assert e['schedule_sha256']==sha((ROOT/'formation_schedule.jsonl').read_bytes())
    assert meta['predictions']==[True,True,True,False,False,True,False,True,True]

def nom(scores):
    result={}
    for name,kind in (('residual',[None]),('head',range(32))):
        l,h=min(itertools.product(range(59 if name=='residual' else 60),kind),
                key=lambda a:(-abs(scores[a][0]-scores[a][1]),a))
        pair=scores[l,h]
        result['selected_'+name]=dict(layer=l,head=h,discovery_gain=(pair[1]-pair[0])*.5)
        result['control_'+name]=dict(layer=(l+6)%59 if h is None else l,head=None if h is None else (h+16)%32)
    return result
def metrics(z):
    import numpy as np
    assert z.shape==(262144,) and np.isfinite(z).all()
    w=int(z.argmax())
    rival=w if w!=106 else max((int(z[:106].argmax()),int(z[107:].argmax())+107),key=lambda i:z[i])
    return dict(winner=w,ties=int(np.count_nonzero(z==z[w])),turn=float(z[106]),rival=rival,
                margin=float(z[106]-z[rival]),gap=float(z[236977]-z[237331]),targets=z[PROBES].tolist())
class Audit:
    def __init__(self,tok,vector,score,partial):
        self.partial=partial
        self.src=Sources(tok)
        self.vector=vector
        self.score=score
        self.planned=False
        self.lock=None
        self.scores={}
        self.traces={}
        self.measurements={}
        self.index=self.done=0
        self.results=[]
        self.measure=lru_cache(maxsize=64)(lambda b:metrics(vector(json.loads(b))))
        self.test=lru_cache(maxsize=32)(self.validate)
        self.special=set(tok.all_special_ids)
    def validate(self,b,size):
        import numpy as np
        ref=json.loads(b);assert ref['shape']==[size]
        assert np.isfinite(self.vector(ref)).all()
    def accept(self,v,locks):
        import numpy as np
        p=self.src;k=v['kind']
        extra=set(v)-{'when','i','kind'}
        if not self.planned:
            assert k=='formation_plan'
            expected=p.prepare(locks)
            assert extra==set(expected) and all(v[a]==b for a,b in expected.items())
            self.planned=True
            return
        if len(self.traces)<len(p.keys):
            assert k=='formation_trace' and v['index']==len(self.traces)+1
            assert extra=={'index','input_sha256','states','score','lens'}
            key=p.keys[len(self.traces)]
            assert key==v['input_sha256']
            self.score(v['score'])
            x=self.vector(v['lens'])
            assert x.shape==(60,len(PROBES)) and np.isfinite(x).all() and np.max(np.abs(x))<=30.01
            states=v['states']
            bands=['residual','head'] if key in p.patch_keys else ['residual']
            assert set(states)=={f'{i}.{t}' for i in range(0,60,10) for t in bands}
            for tag,ref in states.items():
                i,t=tag.split('.')
                width=sum(5376 if t=='residual' else (16384 if l%6==5 else 8192) for l in range(int(i),int(i)+10))
                self.test(encode(ref),width*2)
            self.traces[key]=states
            if not self.partial:
                self.measurements[key]=(v['lens'],self.measure(encode(v['score']['vector'])),v['score']['vector'])
            return
        if self.index==3960 and not self.lock:
            assert k=='formation_lock' and extra=={'sites'} and len(self.scores)==1980
            assert v['sites']==nom(self.scores)
            self.lock=v['sites']
            return
        assert self.index<len(p.probes) and k=='formation_job'
        j=p.probes[self.index]
        assert v['slot']==j['slot']==self.index+1
        loc=p.location(j,self.lock)
        results={}
        if loc is None:
            assert v['status']=='unavailable' and extra=={'status','reason','slot'}
            assert v['reason']==('history' if p.inputs[j['slot']] is None else 'termination_lock')
        else:
            assert extra=={'slot','status','results','layer','head'} and v['status']=='observed'
            assert (v['layer'],v['head'])==(loc['layer'],loc['head'])
            q=v['results']
            assert set(q)==set(j['rows']) and q['self']==q['clean']
            for tag,ref in q.items():
                results[tag]=dict(**self.measure(encode(ref)),sha256=ref['sha256'])
            if self.index<3960:
                a=v['layer'],v['head']
                self.scores.setdefault(a,[]).append(results['swap']['gap']-results['clean']['gap'])
            self.done+=1
        if not self.partial:self.results.append((j,loc,results))
        self.index+=1
    def complete(self,v):
        assert self.index==47120 and self.lock and self.done>=19800 and len(self.traces)==len(self.src.records)
        assert all(v[k]==x for k,x in self.src.summary_counts(self.index,self.done,len(self.traces)).items())
    def resume(self):
        return dict(next=self.index,traces=self.traces,done=self.done,planned=self.planned,scores=self.scores,lock=self.lock)

