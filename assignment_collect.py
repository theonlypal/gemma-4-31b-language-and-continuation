"""Evaluate the frozen discovery sites after the last assignment generation."""
import json
from collections import Counter
from schedules import read, sha, encode
from post_collect import Recorder, need

def evidence(path, check):
    cases = [m['id'] for p in ('ab','ba') for m in read(p+'_messages.jsonl')]
    trials = read('ab_schedule.jsonl') + read('ba_schedule.jsonl')
    counts = {k:Counter() for k in cases}
    selected = dict.fromkeys(cases)
    tokens, locks = {}, {}
    with (path/'events.jsonl').open('rb') as f:
        for i,line in enumerate(f):
            if i%128==0:
                check()
            if not any(s in line for s in (b'"kind":"generation"',b'"kind":"lock"',b'"kind":"post_lock"')):
                continue
            r=json.loads(line)['body']
            if r['kind']=='lock':
                locks['off']=r['sites']
            elif r['kind']=='post_lock':
                locks.update(r['sites'])
            elif r['trial']>22422:
                t=trials[r['trial']-22423]
                if t['thinking']!='on':
                    continue
                ids=r['generated_ids']
                k=t['case']
                if ids[:3]!=[100,45518,107]:
                    tag='no_channel'
                elif 101 not in ids:
                    tag='unclosed'
                else:
                    end=ids.index(101)
                    if end==len(ids)-1:
                        tag='no_next'
                    elif end==3:
                        tag='empty_channel'
                    elif 100 in ids[3:end]:
                        tag='nested'
                    else:
                        tag='eligible'
                        if selected[k] is None:
                            prefix=ids[:end+1]
                            need(r['post_thought'] is not None and 5<=len(prefix)<=511,'source boundary')
                            selected[k]=dict(trial=t['trial'],rep=t['rep'],n=len(prefix),sha256=sha(encode(prefix)))
                            tokens[k]=prefix
                counts[k][tag]+=1
    need(len(cases)==16 and all(sum(q.values())==101 for q in counts.values()),'assignment census')
    need(set(locks)=={'off','natural','fixed_match','fixed_mismatch'} and locks['off'],'site locks')
    return dict(counts=counts,sources=selected,locks=locks),tokens

class CaptureLog(Recorder):
    def event(self,name,**kw):
        need(name=='trace' and kw['case']==self.trace,'assignment capture')
        self.log.event('assignment_trace',source_trial=self.trial,input_sha256=self.input_hash,**kw)

def collect(model,log,contexts,state,device):
    from runner import capture, intervention
    rec=CaptureLog(log)
    cursor=state.get('assignment') or {}
    plan,tokens=evidence(log.path,log.check)
    if not cursor.get('planned'):
        log.event('assignment_plan',**plan)
    jobs=read('assignment_schedule.jsonl')
    need(len(jobs)==256,'transfer schedule size')
    recorded=cursor.get('traces',{})
    done=cursor.get('done',0)
    partial=cursor.get('partial_controls',0)
    maps,bank={},{}
    for j in jobs[cursor.get('next',0):]:
        log.check()
        arm=j['arm']
        loc=(plan['locks'][arm] or {}).get(j['role'])
        x=j['inputs']
        absent=sorted({owner for owner in (k.split('@')[1] for k in x.values())
                       if owner!='off' and owner not in tokens})
        fields=dict(slot=j['slot'],arm=arm,role=j['role'],missing=absent,unranked=loc is None)
        if loc is None or any(x[k].split('@')[1] in absent for k in ('recipient','donor')):
            log.event('assignment_job',status='unavailable',**fields)
            continue
        names=['recipient','donor']
        if x['same'].split('@')[1] not in absent:
            names.append('same')
        for field in names:
            k=x[field]
            if k in bank:
                continue
            log.check()
            case,owner=k.split('@')
            on=owner!='off'
            prefix=tokens[owner] if on else []
            ids=contexts[case,on]['input_ids']+prefix
            need(len(ids)==(73+len(prefix) if on else 75) and len(ids)<=584 and ids[-1]==101,'assignment bounds')
            maps[k,on]=dict(input_ids=ids)
            if k in recorded:
                bank[k]={(int(t.split('.')[0]),t.split('.')[1]):log.restore(v,device)
                         for t,v in recorded[k].items()}
            else:
                rec.trace=k
                rec.trial=plan['sources'][owner]['trial'] if on else None
                rec.input_hash=sha(encode(ids))
                bank[k]=capture(model,rec,maps[k,on],k,device)
        on=arm!='off'
        if arm.startswith('fixed_'):
            need(all(maps[x[field],True]['input_ids'][73:]==tokens[j['anchor']] for field in names),
                 'assignment history mismatch')
        job=dict(j,**x)
        if 'same' not in names:
            job['rows']=[m for m in j['rows'] if m!='same']
            partial+=1
        log.check()
        results=intervention(model,rec,maps,bank,job,loc['layer'],loc['head'],device,thinking=on)
        need(results['self']==results['clean'],'assignment sham')
        log.event('assignment_job',status='observed',layer=loc['layer'],head=loc['head'],
                  results=results,**fields)
        done+=1
    return dict(assignment_slots=len(jobs),assignment_executed=done,
                assignment_unavailable=len(jobs)-done,assignment_partial_controls=partial,
                assignment_traces=len(set(bank)|set(recorded)))
