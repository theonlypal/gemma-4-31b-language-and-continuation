"""Independent reconstruction from committed observations. No imports from the model or collector."""
from collections import Counter
import json
import hashlib
from pathlib import Path

ARMS=('natural','fixed_match','fixed_mismatch')
ROOT=Path(__file__).resolve().parent

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def rows(name):
    with (ROOT/name).open('rb') as f:
        for s in f:yield json.loads(s)

def location_lock(scores):
    if not scores:return None
    assert len(scores)==1980
    out={}
    for role in ('head','residual'):
        choices=[]
        for (i,h),v in scores.items():
            if (role=='head')!=(h is not None) or (h is None and i==59):continue
            assert set(v.keys())=={'B.en.E','B.en.G'}
            gain=.5*(v['B.en.E']-v['B.en.G'])
            choices.append((-abs(gain),i,h,gain))
        _,i,h,g=min(choices)
        out['selected_'+role]=dict(layer=i,head=h,discovery_gain=g)
        out['control_'+role]=dict(layer=i if role=='head' else (i+6)%59,
                                 head=(h+16)%32 if role=='head' else None)
    return out

def classify(ids,end):
    if ids[:3]!=[100,45518,107]:return 'no_channel'
    if end is None:return 'unclosed'
    if end+1>=len(ids):return 'no_next'
    if end==3:return 'empty_channel'
    if 100 in ids[3:end]:return 'nested'
    return 'eligible'

class Audit:
    def __init__(self,check_vector,check_score,partial,special):
        self.vector=check_vector
        self.audit=check_score
        self.partial=partial
        self.special=special
        self.prompts={case:r['input_ids'] for r in rows('rendered.jsonl') if r['thinking'] for case in r['case_ids']}
        self.expected={j[k] for j in rows('causal_schedule.jsonl') for k in ('recipient','donor','same') if j[k]}
        self.selected={k:None for k in sorted(self.expected)}
        self.counts={k:Counter() for k in self.selected}
        self.readouts={}
        self.tokens={}
        self.traces={}
        self.clean={}
        self.planned=False
        self.scores={a:{} for a in ARMS}
        self.locks=None
        self.index=self.done=0
        self.jobs=iter(rows('post_schedule.jsonl'))
        self.current=None
        self.effects=[]
        self.census=[]
        self.by_arm={arm:Counter() for arm in ARMS}
        self.observed_ids={}
        assert len(self.selected)==27

    def watch(self,t,v,end):
        k=t['case']
        if t['thinking']!='on' or k not in self.expected:return
        ids=v['generated_ids']
        tag=classify(ids,end)
        self.counts[k][tag]+=1
        pick=(tag=='eligible' and self.selected[k] is None)
        if tag=='eligible':
            prefix=ids[:end+1]
            assert prefix[-1]==101 and 5<=len(prefix)<=511 and v['post_thought'] is not None
            if pick:
                self.selected[k]=dict(trial=t['trial'],rep=t['rep'],n=end+1,sha256=digest(prefix))
                self.tokens[k]=prefix
                self.readouts[k]=v['post_thought']
                self.observed_ids[k]=ids[end+1]
        if not self.partial:
            q=v['post_thought']
            self.census.append(dict(case=k,trial=t['trial'],rep=t['rep'],history=tag,selected=pick,
                payload_ids=(end-3 if end is not None else None),outcome=v['outcome'],
                next_id=(ids[end+1] if q else None),winner=q['winner'] if q else None,
                delta=q['delta'] if q else None,vector_sha256=q['vector']['sha256'] if q else None))

    def accept(self,v):
        kind=v['kind']
        if not self.planned:
            assert kind=='post_plan' and all(sum(c.values())==101 for c in self.counts.values())
            assert v['sources']==self.selected and v['counts']==self.counts
            self.planned=True
            return
        if self.index==11880 and self.locks is None:
            assert kind=='post_lock'
            self.locks={a:location_lock(self.scores[a]) for a in ARMS}
            assert v['sites']==self.locks
            return
        assert self.index<24120
        if self.current is None:self.current=next(self.jobs)
        j=self.current
        assert j['slot']==self.index+1
        keys=list(dict.fromkeys(j['inputs'][field] for field in ('recipient','donor','same') if j['inputs'][field]))
        required=[k for k in keys if k not in self.traces and k.split('@')[1] in self.tokens]
        if required:
            assert kind=='post_trace' and v['case']==required[0]
            key=required[0]
            case,src=key.split('@')
            ids=self.prompts[case]+self.tokens[src]
            assert digest(ids)==v['input_sha256'] and v['source_trial']==self.selected[src]['trial']
            assert ids[-1]==101 and 0<len(ids)<=586
            self.audit(v['score'])
            refs=v['states']
            assert set(refs)=={f'{l}.{n}' for l in range(60) for n in ('head','residual')}
            import numpy as np
            for name,ref in refs.items():
                l,k=name.split('.')
                data=self.vector(ref)
                assert np.isfinite(data).all() and data.shape==(2,5376 if k=='residual' else 8192 if int(l)%6!=5 else 16384)
            self.traces[key]=refs
            self.clean[key]=v['score']
            return
        a=j['arm']
        assert kind=='post_job' and (v['slot'],v['arm'],v['job'])==(self.index+1,a,j['job'])
        if j['layer'] is None:
            assert self.locks is not None
            loc=(self.locks[a] or {}).get(j['site'])
        else:loc=j
        missing=sorted({k.split('@')[1] for k in keys if k.split('@')[1] not in self.tokens})
        base={'kind','when','i','arm','job','slot','status'}
        if missing or loc is None:
            assert set(v)==base|{'missing','unranked'} and v['status']=='unavailable'
            assert v['missing']==missing and v['unranked']==(loc is None)
        else:
            assert set(v)==base|{'results','layer','head'} and v['status']=='observed'
            assert (loc['layer'],loc['head'])==(v['layer'],v['head'])
            if a!='natural':
                owner=j['anchor']
                assert all(k.split('@')[1]==owner for k in keys)
                contexts=[self.prompts[k.split('@')[0]]+self.tokens[k.split('@')[1]] for k in keys]
                n=self.selected[owner]['n']
                assert all(c[-n:]==self.tokens[owner] for c in contexts)
            results=v['results']
            assert set(results)==set(j['rows']) and results['self']==results['clean']
            for t in results.values():self.audit(t)
            if j['stage']=='discovery':
                self.scores[a].setdefault((v['layer'],v['head']),{})[j['recipient']]=results['swap']['delta']-results['clean']['delta']
            self.done+=1
        self.by_arm[a][v['status']]+=1
        if not self.partial:self.measure(j,v)
        self.current=None
        self.index+=1

    def summary(self):
        return dict(post_slots=self.index,post_executed=self.done,post_unavailable=self.index-self.done,
                    post_traces=len(self.traces))

    def complete(self,v):
        assert self.planned and self.index==24120 and self.locks is not None and next(self.jobs,None) is None
        assert self.current is None and all(v[k]==val for k,val in self.summary().items())

    def resume(self):
        return dict(next=self.index,done=self.done,planned=self.planned,traces=self.traces,
                    locks=self.locks,scores=self.scores)

    def measure(self,j,v):
        ref=j['inputs']['recipient']
        base=v.get('results',{}).get('clean')
        unpatched=self.clean.get(ref)
        for method in j['rows']:
            result=v.get('results',{}).get(method)
            source=j['inputs']['same' if method=='same' else 'recipient' if method in ('clean','self') else 'donor']
            self.effects.append(dict(slot=j['slot'],arm=j['arm'],job=j['job'],stage=j['stage'],role=j['site'],
                layer=v.get('layer'),head=v.get('head'),method=method,recipient=j['recipient'],source=source,recipient_context=ref,
                status=v['status'],missing=' '.join(v.get('missing',[])),unranked=v.get('unranked',False),
                delta=result['delta'] if result else None, effect=result['delta']-base['delta'] if result else None,
                winner=result['winner'] if result else None,ties=result['ties'] if result else None,
                vector_sha256=result['vector']['sha256'] if result else None,
                clean_minus_capture=base['delta']-unpatched['delta'] if base else None,
                clean_winner_stable=(base['winner']==unpatched['winner'] and base['ties']==unpatched['ties']==1) if base else None))

    def reports(self,output,head):
        from post_reports import report
        report(self,output,head)
