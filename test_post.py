"""CPU checks of the actual post-thought adapters, independent audit and absent sources."""
from pathlib import Path
import contextlib,csv,io,json,tempfile,time
from types import SimpleNamespace as Obj
from unittest.mock import patch
import torch
import journal
import runner
from test_resume import vector,reject
import post_schedule as plan
import post_collect as pc
import post_verify as pv
import post_reports as pr

class Wire:
    """Identity modules at all registered hook points. Inputs and changes are checked exactly."""
    def __init__(self):
        self.layers=[torch.nn.Identity() for _ in range(60)]
        for l in self.layers:l.self_attn=Obj(o_proj=torch.nn.Identity())
        self.model=Obj(language_model=Obj(layers=self.layers))
    def __call__(self,input_ids,*,use_cache,logits_to_keep):
        assert not use_cache and logits_to_keep==1
        n,w=input_ids.shape
        assert input_ids.tolist()==[self.inputs]*n and w==len(self.inputs) and self.inputs[-1]==101
        self.changes=[]
        for i,m in enumerate(self.layers):
            for kind,fn,dim in [('head',m.self_attn.o_proj,16384 if i%6==5 else 8192),('residual',m,5376)]:
                x=torch.full((n,3,dim),self.level,dtype=torch.bfloat16)
                y=fn(x)
                if n>1 and not torch.equal(x,y):
                    self.changes.append((i,kind))
                    assert torch.equal(y[0],y[1]) and torch.equal(x[:2],y[:2])
                    assert torch.equal(y[:,:-2],x[:,:-2])
                    assert torch.equal(y[2,-2],x[2,-2]) and not torch.equal(y[2,-1],x[2,-1])
                    if len(y)==6:
                        assert not torch.equal(y[5,-2],x[5,-2]) and torch.equal(y[5,-1],x[5,-1])
        return Obj(logits=vector()[None,None,:].expand(n,1,-1))

def hooks(tmp):
    # Use actual native prompt encodings and fixed integer suffixes. No model weights.
    ctx={(k,True):x for x in pv.rows('rendered.jsonl') if x['thinking'] for k in x['case_ids']}
    payload={case:[100,45518,107,6000+i,101] for i,case in enumerate(plan.cases())}
    test=[j for j in pv.rows('post_schedule.jsonl') if j['job']==7921]
    assert len(test)==3
    wire=Wire()
    with journal.exclusive(tmp/'channels',False) as out,torch.inference_mode():
        log=runner.Log(out,time.time()+60)
        rec=pc.Recorder(log)
        for j in test:
            source=j['anchor']
            maps={};bank={}
            for i,field in enumerate(['recipient','donor','same'],1):
                key=j['inputs'][field]
                q=maps[key,True]=pc.context(key,ctx,payload)
                prefix=ctx[j[field],True]['input_ids']
                expected=prefix+payload[source or j[field]]
                assert q['input_ids']==expected
                rec.trace=key;rec.trial=1;rec.input_hash=pv.digest(expected)
                wire.inputs=expected;wire.level=i
                bank[key]=pc.capture(wire,rec,q,key,'cpu')
            for layer,head in [(0,None),(59,None),(0,0),(0,31),(59,31)]:
                wire.level=1;wire.inputs=maps[j['inputs']['recipient'],True]['input_ids']
                got=pc.intervene(wire,rec,maps,bank,j,dict(layer=layer,head=head),'cpu')
                assert got['self']==got['clean'] and len(got)==6
                assert wire.changes==[(layer,'residual' if head is None else 'head')]
                assert all(not m._forward_hooks and not m.self_attn.o_proj._forward_pre_hooks for m in wire.layers)
        late=pc.Recorder(runner.Log(out,time.time()-1))
        reject(pc.capture,wire,late,q,key,'cpu')
        assert len(list((out/'events.jsonl').open('rb')))==9
    d='B.en.E';k=d+'@'+d
    p=[100,45518,107]+[200]*507+[101]
    assert pc.context(k,ctx,{d:p})['input_ids']==ctx[d,True]['input_ids']+p
    reject(pc.context,k,ctx,{d:p+[101]})
    reject(pc.context,k,ctx,{d:p[:-1]})
    print('PASS | post adapters | native prompt plus exact history | closure index, length, deadlines, 60 hooks, 15 swaps')

def events(tmp,missing):
    tmp.mkdir()
    audit=pv.Audit(None,None,False,set())
    with (tmp/'events.jsonl').open('wb') as f:
        for t in pv.rows('schedule.jsonl'):
            if t['thinking']!='on' or t['case'] not in audit.expected:continue
            h=[100,45518,107];i=t['rep']
            seq=[[106],h+[220,106],h+[101,106],h+[100,101,106],h+[220]*508+[101]]
            ids=seq[i%5] if i<5 or t['case'] in missing else h+[220,i+120,101,106]
            end=ids.index(101) if 101 in ids else None
            q={'vector':{'sha256':'0'*64},'winner':106,'delta':1} if end is not None and end+1<len(ids) else None
            v=dict(kind='generation',trial=t['trial'],generated_ids=ids,post_thought=q,outcome='offline')
            f.write(runner.encode(dict(body=v))+b'\n')
            audit.watch(t,v,end)
    return audit

def unavailable(tmp):
    missing=set(plan.cases())
    path=tmp/'missing'
    a=events(path,missing)
    def event(kind,**v):
        v.update(kind=kind,i=0,when='test')
        if kind=='post_job' and v['slot'] in (1,11881,24120):
            reject(a.accept,dict(v,status='observed'))
            reject(a.accept,dict(v,slot=v['slot']+1))
            reject(a.accept,dict(v,missing=[]))
        a.accept(v)
    log=Obj(path=path,event=event,check=lambda:None)
    def refuse(*args,**kw):raise AssertionError('unavailable observation executed')
    with patch.object(pc,'intervene',refuse),patch.object(pc,'capture',refuse):
        counts=pc.collect(None,log,{},{},"cpu")
    assert counts==dict(post_slots=24120,post_executed=0,post_unavailable=24120,post_traces=0)
    a.complete(counts)
    reject(a.complete,dict(counts,post_executed=1))
    out=tmp/'report';out.mkdir()
    a.reports(out,'0'*64)
    assert len(a.effects)==73224 and all(row['delta'] is None for row in a.effects)
    assert all(x is None for x in a.locks.values())
    assert all(r['status']=='unavailable' and r['rule_contrast']=='' for r in csv.DictReader((out/'post_contrasts.csv').open()))
    print('PASS | no usable histories | 24,120 explicit unavailable slots | 73,224 blank effects | no manufactured decision')
    path=tmp/'partial'
    a=events(path,{'B.en.G'})
    census,observed=pc.histories(path,lambda:None)
    assert a.tokens==observed and a.selected==census['sources'] and a.counts==census['counts']
    assert a.selected['B.en.G'] is None and a.selected['B.en.E']['rep']==5 and a.tokens['B.en.E']==[100,45518,107,220,125,101]
    reject(a.accept,dict(kind='post_plan',**dict(census,sources={})))
    a.accept(dict(kind='post_plan',**census))
    reject(a.accept,dict(kind='post_trace',case='B.en.E@B.en.E',input_sha256='0'*64))
    class Stop(Exception):pass
    def check(kind,**v):
        if kind=='post_job' and v['slot']==3960:
            assert v['status']=='unavailable' and v['missing']==['B.en.G']
    def first(model,rec,ctx,bank,j,loc,device):
        assert j['slot']==3961 and j['arm']=='fixed_match'
        assert all(m['input_ids'][-6:]==a.tokens['B.en.E'] for m in ctx.values())
        raise Stop()
    with patch.object(pc,'intervene',first),patch.object(pc,'capture',lambda *args:{}):
        try:pc.collect(None,Obj(path=path,event=check,check=lambda:None),{(k,True):dict(input_ids=v) for k,v in a.prompts.items()},{},'cpu')
        except Stop:pass
        else:raise AssertionError('no fixed-source slot')
    print('PASS | single available source | fallback by trial order | no header, unclosed, empty, nested and no-next cases | bad hashes and order rejected')

def numerics():
    import numpy as np,math
    v=np.zeros(262144,dtype=np.float64);v[1]=30.;v[106]=-4.
    p=pr.probabilities(lambda _:v,dict(vector=None))
    exact=math.exp(-34/.7)/(1+262142*math.exp(-30/.7)+math.exp(-34/.7))
    assert p>0 and math.isclose(p,exact,rel_tol=1e-13)
    print('PASS | direct float64 probability for token 106',p)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='boundary-offline-') as d:
        hooks(Path(d));unavailable(Path(d));numerics()
