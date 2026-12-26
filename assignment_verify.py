"""Independent audit of assignment transfers. Standard library for the schedule check."""
from collections import Counter
from itertools import product
from pathlib import Path
import csv, hashlib, json

ROOT=Path(__file__).resolve().parent
MODES=('off','natural','fixed_match','fixed_mismatch')
ROLES=('selected_residual','control_residual','selected_head','control_head')
METHODS=['clean','self','swap','same','norm','previous']

def lines(name):
    return [json.loads(s) for s in (ROOT/name).read_bytes().splitlines()]

def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def check_plan(meta):
    data={r['id']:r for p in ('ab','ba') for r in lines(p+'_messages.jsonl')}
    plan=lines('assignment_schedule.jsonl')
    assert len(data)==16 and len(plan)==256
    assert meta['assignment_transfer']==dict(arms=list(MODES),roles=list(ROLES),slots=256,
        slots_per_order=128,scheduled_rows=1536,eligibility_cases=16,observations_screened=1616,
        after_trial=25654,selection='locked E/G sites per arm',methods=METHODS,max_traces=80,
        schedule_sha256=hashlib.sha256((ROOT/'assignment_schedule.jsonl').read_bytes()).hexdigest())
    assert meta['assignment_transfer']['schedule_sha256']==meta['files']['assignment_schedule.jsonl']
    cells=sorted(data,key=lambda k:(k[:2],data[k]['mapping'],data[k]['supplied'],data[k]['selector']))
    def lookup(item,same):
        choices=[x for x in cells if x[:2]==item[:2] and data[x]['user']==data[item]['user']
                 and data[x]['selector']!=data[item]['selector'] and (data[x]['match']==data[item]['match'])==same]
        k,=choices
        assert (data[k]['mapping']!=data[item]['mapping'])==same
        return k
    contexts=set()
    with (ROOT/'assignment_schedule.csv').open(newline='') as f:
        sheet=csv.reader(f)
        assert next(sheet)=='slot arm listing mapping user selector match role recipient donor same anchor rows norm_seed'.split()
        for i,(a,k,role) in enumerate(product(MODES,cells,ROLES),1):
            j=plan[i-1]
            r=data[k]
            d,s=lookup(k,False),lookup(k,True)
            owner=dict(off='off',natural=None,fixed_match=k if r['match'] else d,
                       fixed_mismatch=d if r['match'] else k)[a]
            tags=[x+'@'+(owner or x) for x in (k,d,s)]
            contexts.update(tags)
            seed=hashlib.sha256((meta['seed']+'|assignment|norm|'+str(i)).encode()).hexdigest()
            assert j==dict(slot=i,arm=a,listing=k[:2],mapping=r['mapping'],user=r['supplied'],
                selector=r['selector'],match=r['match'],role=role,recipient=k,donor=d,same=s,
                anchor=owner,rows=METHODS,inputs=dict(zip(('recipient','donor','same'),tags)),norm_seed=seed)
            assert next(sheet)==[str(i),a,k[:2],r['mapping'],r['supplied'],r['selector'],str(r['match']),
                                role,*tags,owner or '',' '.join(METHODS),seed]
        assert next(sheet,None) is None and len(contexts)==80
    assert len({r['norm_seed'] for r in plan})==256
    return plan

class Audit:
    def __init__(self,vector,score,special,partial):
        self.vector,self.score,self.special,self.partial=vector,score,special,partial
        self.plan=lines('assignment_schedule.jsonl')
        self.base={(v['case_ids'][0],v['thinking']):v['input_ids']
                   for p in ('ab','ba') for v in lines(p+'_rendered.jsonl')}
        self.counts={k:Counter() for k,on in self.base if on}
        self.sources=dict.fromkeys(self.counts)
        self.history={}
        self.traces={}
        self.clean={}
        self.locks=None
        self.index=self.done=self.partial_controls=0
        self.results=[]
    def watch(self,t,v,end):
        if t['thinking']!='on':
            return
        k=t['case']
        ids=v['generated_ids']
        if ids[:3]!=[100,45518,107]: label='no_channel'
        elif end is None: label='unclosed'
        elif end+1==len(ids): label='no_next'
        elif end==3: label='empty_channel'
        elif 100 in ids[3:end]: label='nested'
        else:
            label='eligible'
            if k not in self.history:
                seq=ids[:end+1]
                assert len(seq)<=511 and seq[-1]==101 and v['post_thought'] is not None
                self.history[k]=seq
                self.sources[k]=dict(trial=t['trial'],rep=t['rep'],n=len(seq),sha256=digest(seq))
        self.counts[k][label]+=1
    def accept(self,v,initial,post):
        envelope={'kind','when','i'}
        if self.locks is None:
            assert initial and set(post)==set(MODES[1:]) and v['kind']=='assignment_plan'
            assert all(sum(q.values())==101 for q in self.counts.values())
            self.locks=dict(off=initial,**post)
            assert set(v)==envelope|{'counts','sources','locks'}
            assert v['counts']==self.counts and v['sources']==self.sources and v['locks']==self.locks
            return
        assert self.index<256
        j=self.plan[self.index]
        keys=[j['inputs'][k] for k in ('recipient','donor','same')]
        loc=(self.locks[j['arm']] or {}).get(j['role'])
        missing=sorted({x.split('@')[1] for x in keys}-set(self.history)-{'off'})
        available=[x.split('@')[1] not in missing for x in keys]
        eligible=loc is not None and all(available[:2])
        need=[k for k,ok in zip(keys,available) if eligible and ok and k not in self.traces]
        if need:
            assert v['kind']=='assignment_trace' and v['case']==need[0]
            assert set(v)==envelope|{'case','score','states','source_trial','input_sha256'}
            k,owner=v['case'].split('@')
            ids=self.base[k,owner!='off']+self.history.get(owner,[])
            assert ids[-1]==101 and len(ids)<=584 and v['input_sha256']==digest(ids)
            assert v['source_trial']==(None if owner=='off' else self.sources[owner]['trial'])
            self.score(v['score'])
            refs=v['states']
            assert set(refs)=={str(l)+'.'+t for l in range(60) for t in ('head','residual')}
            import numpy as np
            for tag,ref in refs.items():
                layer,kind=tag.split('.')
                width=5376 if kind=='residual' else (16384 if int(layer)%6==5 else 8192)
                a=self.vector(ref)
                assert a.shape==(2,width) and np.isfinite(a).all()
            self.traces[v['case']]=refs
            self.clean[v['case']]=v['score']
            return
        assert v['kind']=='assignment_job'
        expected=envelope|{'slot','arm','role','missing','unranked','status'}
        assert all(v[k]==j[k] for k in ('slot','arm','role'))
        assert v['missing']==missing and v['unranked'] is (loc is None)
        if eligible:
            assert set(v)==expected|{'results','layer','head'} and v['status']=='observed'
            assert (v['layer'],v['head'])==(loc['layer'],loc['head'])
            if j['arm'].startswith('fixed_'):
                assert all(k.split('@')[1]==j['anchor'] for k in keys)
            q=v['results']
            assert set(q)==set(METHODS)-({'same'} if missing else set()) and q['self']==q['clean']
            for s in q.values(): self.score(s)
            self.done+=1
            self.partial_controls+=int(not available[2])
        else:
            assert set(v)==expected and v['status']=='unavailable'
        if not self.partial:
            self.results.append((j,v))
        self.index+=1
    def resume(self):
        return dict(next=self.index,traces=self.traces,planned=self.locks is not None,
                    done=self.done,partial_controls=self.partial_controls)
    def summary(self):
        return dict(assignment_slots=self.index,assignment_executed=self.done,
                    assignment_unavailable=self.index-self.done,assignment_partial_controls=self.partial_controls,
                    assignment_traces=len(self.traces))
    def complete(self,v):
        assert self.index==256 and self.locks is not None and 16<=len(self.traces)<=80
        assert all(v[k]==x for k,x in self.summary().items())
    def reports(self,out,head):
        from assignment_reports import write
        write(out,head,self)
