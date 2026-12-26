"""Post-thought capture and intervention. Only observed, closed token histories enter a replay."""
import hashlib
import json
from collections import Counter, OrderedDict
from post_schedule import ARMS, cases
from schedules import read, sha, encode

def need(test,why):
    if not test:
        raise RuntimeError(why)

def histories(path, check):
    targets = set(cases())
    tally = {k:Counter() for k in targets}
    rows = {k:None for k in targets}
    prefixes = {}
    plan = read('schedule.jsonl')
    with (path/'events.jsonl').open('rb') as f:
        for i,line in enumerate(f):
            if i%128 == 0:check()
            if b'"kind":"generation"' not in line:continue
            rec=json.loads(line)['body']
            if rec['kind']!='generation':continue
            if rec['trial']>len(plan):break
            q=plan[rec['trial']-1]
            k=q['case']
            if k not in targets or q['thinking']!='on':continue
            ids=rec['generated_ids']
            if ids[:3]!=[100,45518,107]:category='no_channel'
            elif 101 not in ids:category='unclosed'
            else:
                close=ids.index(101)
                if close==len(ids)-1:category='no_next'
                elif close==3:category='empty_channel'
                elif 100 in ids[3:close]:category='nested'
                else:
                    category='eligible'
                    if rows[k] is None:
                        prefix=ids[:close+1]
                        need(rec['post_thought'] is not None,'missing saved readout')
                        rows[k]=dict(trial=q['trial'],rep=q['rep'],n=len(prefix),sha256=sha(encode(prefix)))
                        prefixes[k]=prefix
            tally[k][category]+=1
    need(all(sum(c.values())==101 for c in tally.values()),'incomplete history census')
    return dict(sources=rows,counts=tally),prefixes

def context(key,contexts,observed):
    case,src=key.split('@')
    ids=contexts[case,True]['input_ids']+observed[src]
    need(ids[-1]==101 and 5<=len(observed[src])<=511 and len(ids)<=586,'post prefix bounds')
    return dict(input_ids=ids,input_ids_sha256=sha(encode(ids)))

def choose(scores):
    if not scores:return None
    need(len(scores)==1980,'partial discovery')
    locations={}
    for name in ('residual','head'):
        ranked=[]
        for (layer,h),q in scores.items():
            if (h is None)!=(name=='residual') or (h is None and layer==59):continue
            gain=(q['B.en.E']-q['B.en.G'])/2
            ranked.append((-abs(gain),layer,h,gain))
        _,layer,h,gain=min(ranked)
        locations['selected_'+name]=dict(layer=layer,head=h,discovery_gain=gain)
        locations['control_'+name]=dict(layer=(layer+6)%59 if h is None else layer,head=None if h is None else (h+16)%32)
    return locations

class Recorder:
    """Memoize duplicate vector metadata only. Every intervention still runs its own sham and clean row."""
    def __init__(self,log):
        self.log=log
        self.cache=OrderedDict()
    def check(self):
        self.log.check()
    def scores(self,x):
        import torch
        x=x.detach().cpu().contiguous()
        k=(str(x.dtype),tuple(x.shape),hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).digest())
        if k not in self.cache:
            self.cache[k]=self.log.scores(x)
            if len(self.cache)>64:self.cache.popitem(last=False)
        self.cache.move_to_end(k)
        return self.cache[k]
    def vector(self,x):
        return self.log.vector(x)
    def event(self,name,**entry):
        need(name=='trace' and entry['case']==self.trace,'unexpected capture')
        self.log.event('post_trace',input_sha256=self.input_hash,source_trial=self.trial,**entry)

def capture(model,rec,ctx,tag,device):
    from runner import capture as clean
    return clean(model,rec,ctx,tag,device)

def intervene(model,rec,ctx,bank,j,loc,device):
    from runner import intervention
    replay=dict(j,**j['inputs'])
    result=intervention(model,rec,ctx,bank,replay,loc['layer'],loc['head'],device,thinking=True)
    need(result['clean']==result['self'],'post sham mismatch')
    return result

def collect(model,log,contexts,state,device):
    rec=Recorder(log)
    plan,observed=histories(log.path,log.check)
    cursor=state.get('post') or {}
    if not cursor.get('planned'):
        log.event('post_plan',**plan)
    scores=cursor.get('scores',{a:{} for a in ARMS})
    locks=cursor.get('locks')
    recorded=cursor.get('traces',{})
    count=cursor.get('done',0)
    maps={}
    bank={}
    for j in read('post_schedule.jsonl')[cursor.get('next',0):]:
        log.check()
        if j['slot']==11881 and locks is None:
            locks={a:choose(scores[a]) for a in ARMS}
            log.event('post_lock',sites=locks)
        a=j['arm']
        keys=list(dict.fromkeys(j['inputs'][k] for k in ('recipient','donor','same') if j['inputs'][k]))
        missing=sorted({k.split('@')[1] for k in keys if k.split('@')[1] not in observed})
        loc=j if j['layer'] is not None else (locks[a] or {}).get(j['site'])
        fields=dict(slot=j['slot'],arm=a,job=j['job'])
        for key in keys:
            if key in bank or key.split('@')[1] not in observed:continue
            log.check()
            ctx=context(key,contexts,observed)
            maps[key,True]=ctx
            if key in recorded:
                bank[key]={(int(tag.split('.')[0]),tag.split('.')[1]):log.restore(ref,device)
                           for tag,ref in recorded[key].items()}
            else:
                rec.trace=key
                rec.trial=plan['sources'][key.split('@')[1]]['trial']
                rec.input_hash=ctx['input_ids_sha256']
                bank[key]=capture(model,rec,ctx,key,device)
        if missing or loc is None:
            log.event('post_job',**fields,status='unavailable',missing=missing,unranked=loc is None)
            continue
        if j['anchor']:
            n=len(observed[j['anchor']])
            need(all(maps[k,True]['input_ids'][-n:]==observed[j['anchor']] for k in keys),'history difference')
        log.check()
        results=intervene(model,rec,maps,bank,j,loc,device)
        log.event('post_job',**fields,status='observed',layer=loc['layer'],head=loc['head'],results=results)
        if j['stage']=='discovery':
            scores[a].setdefault((loc['layer'],loc['head']),{})[j['recipient']]=results['swap']['delta']-results['clean']['delta']
        count+=1
        if j['slot']%250==0:print('Post-thought slot',j['slot'],'observed',count,flush=True)
    return dict(post_slots=24120,post_executed=count,post_unavailable=24120-count,
                post_traces=len(set(recorded)|set(bank)))
