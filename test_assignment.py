"""Offline tests of assignment interventions, missingness, recovery and score interpretation."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import json
import tempfile
import torch
import runner
from assignment_verify import Audit, check_plan, ROOT
from assignment_reports import classify
from assignment_collect import collect
from schedules import read,encode

def rejected(fn,*args):
    try:
        fn(*args)
    except (AssertionError,ValueError,KeyError):
        return
    raise AssertionError("unexpected acceptance")

def scores(delta):
    return dict(delta=delta,winner=106 if delta>0 else 777,ties=1)
def checks():
    for matched in (True,False):
        u=-1 if matched else 1
        clean=scores(u)
        swap=scores(-u)
        job={'match':matched}
        batch=dict(results=dict(clean=clean,swap=swap,same=clean,norm=clean,previous=clean))
        ref=dict(results=dict(clean=clean,swap=clean))
        def evaluate(gain=1):
            return classify(job,batch,ref,dict(discovery_gain=gain),{1,50,106},clean,swap)
        assert evaluate()['controlled_reversal'] is True
        assert evaluate(-1)['controlled'] is False and evaluate(0)['controlled'] is False
        ref['results']['swap']=swap
        assert evaluate()['controlled'] is False
        ref['results']['swap']=clean
        batch['results']['swap']=dict(swap,ties=2)
        assert evaluate()['controlled'] and not evaluate()['aligned_flip']
        batch['results']['swap']=dict(swap,winner=1)
        assert not evaluate()['controlled_reversal']
        del batch['results']['same']
        assert evaluate()['controlled'] is None

def exercise(path):
    ctx={(v['case_ids'][0],v['thinking']):v for p in ('ab','ba') for v in read(p+'_rendered.jsonl')}
    table=read('assignment_schedule.jsonl')
    plan=read('ab_schedule.jsonl')+read('ba_schedule.jsonl')
    roles={'selected_head':dict(layer=0,head=1,discovery_gain=1),
           'control_head':dict(layer=0,head=17),'selected_residual':dict(layer=1,head=None,discovery_gain=1),
           'control_residual':dict(layer=7,head=None)}
    locks=dict(natural=roles,fixed_match=roles,fixed_mismatch=None)
    records=[dict(kind='lock',sites=roles),dict(kind='post_lock',sites=locks)]
    import numpy as np
    arrays={w:np.zeros((2,w)) for w in (8192,16384,5376)}
    audit=Audit(lambda x:arrays[x],lambda x:None,{1,50,106},True)
    k0=table[0]['same']
    for t in plan:
        ids=([106] if t['case']==k0 or t['rep']==0 else [100,45518,107,200+t['group'],101,106])
        v=dict(kind='generation',trial=t['trial'],generated_ids=ids,
               post_thought={} if len(ids)>1 else None)
        records.append(v)
        audit.watch(t,v,4 if len(ids)>1 else None)
    (path/'events.jsonl').write_bytes(b''.join(encode(dict(body=v))+b'\n' for v in records))
    seen=[]
    def event(kind,**fields):
        v=dict(kind=kind,i=1,when='test',**fields)
        if kind=='assignment_plan':
            assert v['sources'][k0] is None and v['sources'][table[0]['recipient']]['rep']==1
            bad=Audit(lambda x:None,lambda x:None,{},True)
            bad.counts=audit.counts
            rejected(bad.accept,dict(v,sources={}),roles,locks)
        if kind=='assignment_job' and v['slot']==1:
            rejected(audit.accept,dict(v,slot=2),roles,locks)
            rejected(audit.accept,dict(v,layer=59),roles,locks)
        if kind=='assignment_trace' and not audit.traces:
            rejected(audit.accept,dict(v,input_sha256='0'*64),roles,locks)
        audit.accept(v,roles,locks)
        if kind=='assignment_job':
            seen.append(v)
    log=SimpleNamespace(path=path,check=lambda:None,event=event)
    def trace(model,rec,context,key,device):
        states={f'{l}.{k}':(5376 if k=='residual' else 16384 if l%6==5 else 8192)
                for l in range(60) for k in ('head','residual')}
        rec.event('trace',case=key,states=states,score={})
        return states
    def swap(model,rec,maps,bank,j,l,h,device,thinking=False):
        if j['arm'].startswith('fixed_'):
            assert len({tuple(maps[j[k],True]['input_ids'][73:]) for k in ('recipient','donor','same')})==1
        width=5376 if h is None else 8192
        z=torch.zeros(len(j['rows']),2,width)
        sub={(l,'residual' if h is None else 'head'):torch.ones(2,width)}
        v=runner.alter(z,j,{k:sub for k in (j['donor'],j['same']) if k in bank},l,h)
        assert torch.equal(v[0],v[1]) and v[2,-1].sum()>0 and v[2,-2].sum()==0
        return {k:scores(1) for k in j['rows']}
    with patch.object(runner,'capture',trace),patch.object(runner,'intervention',swap):
        result=collect(None,log,ctx,{},'cpu')
    audit.complete(result)
    assert len(seen)==256 and result['assignment_unavailable']==64+8+8 and result['assignment_partial_controls']==4
    assert seen[64]['status']=='observed' and 'same' not in seen[64]['results']
    assert all(v['unranked'] for v in seen[192:])
    rejected(audit.complete,dict(result,assignment_slots=255))
    print('PASS | selector donors, missing history, unranked arm, optional controls, unavailable slots and corrupt receipts')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    check_plan(json.loads((ROOT/'protocol_manifest.json').read_bytes()))
    checks()
    with tempfile.TemporaryDirectory() as td:
        exercise(Path(td))
    print('PASS | signed transfer, ties, special IDs, comparison sites and both swap directions')
