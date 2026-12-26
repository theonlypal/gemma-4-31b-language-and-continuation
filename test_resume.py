"""Offline fault-injection tests. Fixed CPU arrays only. No weights, inference or live observations."""
import os, time, json, hashlib, tempfile, io, itertools
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch
from contextlib import redirect_stdout
import runner as r, journal as jr, verify_run as vr
import torch
import post_collect as pc
import formation_collect as fc
from formation_design import PROBES
from transformers import AutoTokenizer

def reject(fn,*args,**kwargs):
    try:fn(*args,**kwargs)
    except (AssertionError,ValueError,RuntimeError,OSError,KeyError):return
    raise AssertionError('unexpected acceptance')

def guards(tmp):
    for mode in ('empty','torn','written','published','divergent'):
        folder=tmp/mode
        with jr.exclusive(folder,False) as f:
            def duplicate():
                with jr.exclusive(f,True):pass
            reject(duplicate)
            j=r.Log(f,time.time()+30)
            def tear(file,b):
                if mode!='empty':file.write(b[:len(b)//2] if mode=='torn' else b if mode!='divergent' else b'!')
                raise OSError('interruption')
            if mode=='published':
                real=Path.unlink
                def stop_before_unlink(path,*a,**kw):
                    if path.name=='INTENT':raise OSError('interruption')
                    return real(path,*a,**kw)
                with patch.object(Path,'unlink',stop_before_unlink):reject(j.event,'test')
            else:
                with patch.object(jr,'append',tear):reject(j.emit,[('stub',{'id':i}) for i in range(52)])
            ix=jr.unseal(f/'INTENT')
            if mode=='divergent':
                reject(jr.finish_intent,f)
                assert (f/'events.jsonl').read_bytes()==b'!'
                continue
            assert jr.finish_intent(f) and not jr.finish_intent(f)
            assert (f/'events.jsonl').read_bytes()==ix['lines'].encode()
            assert jr.unseal(f/'CURRENT')==ix['after']
            reject(r.Log(f,time.time()-1).check)
            reject(r.Log(f,time.time()+30,lambda:'SIGTERM').check)
            j=r.Log(f,time.time()+30)
            j.timer=time.monotonic()-1
            reject(j.check)
            (f/'CURRENT').write_bytes((f/'CURRENT').read_bytes()+b' ')
            reject(r.Log,f,time.time()+30)
    print('PASS | deadline, signal, concurrent writer, cursor damage, lost/torn/full/committed append and conflicting tail',flush=True)

# Non-neural tensor fixtures. All production bookkeeping runs in temporary directories.
def vector(t=106):
    v=torch.full((262144,),-32.,dtype=torch.bfloat16)
    v[t]=32
    return v

class Cache:
    def __init__(self):
        self.step=0
    def batch_repeat_interleave(self,n):
        assert n in (50,51)
        self.n=n

class Fixture:
    def __init__(self,first):
        self.first=first
        self.sources=sources=pc.cases()
        self.on={tuple(ctx['input_ids']):1000+i for i,ctx in enumerate(r.read('rendered.jsonl'))
                 if ctx['thinking'] and ctx['case_ids'][0] in sources}
        assert len(self.on)==27
        extra=r.read('ab_rendered.jsonl')+r.read('ba_rendered.jsonl')
        self.on.update({tuple(q['input_ids']):2000+i for i,q in enumerate(extra) if q['thinking']})
        self.sources=self.sources+[q['case_ids'][0] for q in extra if q['thinking']]
        # Module E exercises all source and transfer slots with CPU-only IDs.
        extra=r.read('e_rendered.jsonl')+[v for v in r.read('rendered.jsonl') if v['case_ids'][0].endswith('.book')]
        self.on.update({tuple(q['input_ids']):2100 for q in extra if q['thinking']})
        self.sources=self.sources+[q['case_ids'][0] for q in extra if q['thinking']]
        self.probe_cache={}
        self.transfers=[]
        self.transfer_keys=set()
        self.post_calls=[]
        self.post_map={}
        self.post_vectors={}
        self.stock=vector()
        self.series=[vector(i) for i in (100,45518,107,101,236977,106)]
        self.changed=vector(17)
        self.called=[];self.captures=[];self.draws=[];self.locked=[]
    def __call__(self,input_ids,cache=None,**kwargs):
        assert input_ids.device.type=='cpu' and kwargs['use_cache'] and kwargs['logits_to_keep']==1
        if cache is None:
            cache=Cache()
            ids=input_ids.tolist()[0]
            if tuple(ids) in self.on:cache.payload=self.on[tuple(ids)]
            z=self.series[0] if ids==self.first or hasattr(cache,'payload') else self.stock
            return Obj(cache=cache,logits=z[None,None,:])
        cache.step+=1
        assert input_ids.shape==(cache.n,1)
        if hasattr(cache,'payload'):
            sequence=[100,45518,107,cache.payload,101,106]
            assert (input_ids==sequence[cache.step-1]).all()
            z=vector(sequence[cache.step])[None,None,:].expand(cache.n,1,-1)
            return Obj(cache=cache,logits=z)
        assert int(input_ids[0,0])==(100 if cache.step==1 else 0)
        z=self.series[cache.step][None,None,:].expand(cache.n,1,-1)
        if cache.step==1:
            z=z.clone();z[0,0]=self.stock
        return Obj(cache=cache,logits=z)
    def draw(self,z,b,step):
        self.draws.append((b[0]['trial'],step))
        if b[0]['group']==1:return self.real_draw(z,b,step)
        if b[0]['thinking']=='on' and b[0]['case'] in self.sources:
            return [int(z[0].float().argmax())]*len(b)
        # Other groups have one possible draw on the frozen 52-bit grid.
        assert z.data_ptr()==self.stock.data_ptr() and step==0
        return [106]*len(b)
    def capture(self,model,log,ctx,case,device):
        if '@' in case:
            assert case not in self.transfer_keys and ctx['input_ids'][-1]==101
            self.transfer_keys.add(case)
            states={};refs={}
            for i in range(60):
                for k,w in [('head',16384 if i%6==5 else 8192),('residual',5376)]:
                    if w not in self.post_vectors:
                        a=torch.ones((2,w),dtype=torch.bfloat16)
                        self.post_vectors[w]=(a,log.vector(a))
                    states[i,k],refs[f'{i}.{k}']=self.post_vectors[w]
            log.event('trace',case=case,score=self.clean,states=refs)
            return states
        assert device=='cpu' and case not in self.captures
        self.captures.append(case)
        refs={};bank={}
        for i in range(60):
            for k,w in [('head',16384 if i%6==5 else 8192),('residual',5376)]:
                a=torch.full((2,w),len(self.captures),dtype=torch.bfloat16)
                a[0,0]=i
                bank[i,k]=a
                refs[f'{i}.{k}']=log.vector(a)
        log.event('trace',case=case,score=self.clean,states=refs)
        return bank
    def e_probe(self,model,log,ids,name,heads,device):
        assert device=='cpu' and r.sha(r.encode(ids))==name
        if heads not in self.probe_cache:
            data={}
            for pos in range(0,60,10):
                for kind in (['head','residual'] if heads else ['residual']):
                    width=sum(5376 if kind=='residual' else (16384 if l%6==5 else 8192) for l in range(pos,pos+10))
                    data[str(pos)+'.'+kind]=log.vector(torch.ones(2*width,dtype=torch.bfloat16))
            self.probe_cache[heads]=dict(states=data,score=self.clean,lens=log.vector(torch.zeros(60,len(PROBES))))
        return self.probe_cache[heads]
    def e_apply(self,model,rec,ctx,bank,job,loc,device):
        assert len(bank)==(2 if job['bank']=='scan' else 3)
        assert all(len(x)==120 for x in bank.values())
        if 'normal' not in self.probe_cache:
            self.probe_cache['normal']=rec.scores(self.stock)
            self.probe_cache['other']=rec.scores(vector(236977))
        return {k:self.probe_cache['other' if k=='swap' and job['slot']%2==0 else 'normal'] for k in job['rows']}
    def patch_job(self,model,log,contexts,bank,job,layer,head,device,*,thinking=False):
        if 'slot' in job:
            assert job['slot']==len(self.transfers)+1
            self.transfers.append(job['slot'])
            assert thinking==(job['arm']!='off')
            r0,d0,s0=(job[t] for t in ('recipient','donor','same'))
            assert all(k in bank for k in (r0,d0,s0))
            p,q,w=[contexts[k,thinking]['input_ids'] for k in (r0,d0,s0)]
            assert [i for i,(a,b) in enumerate(zip(p[:73],q[:73])) if a!=b]==[58 if thinking else 56]
            if job['arm'].startswith('fixed_'):assert p[73:]==q[73:]==w[73:]
            if job['arm']=='natural':assert len({tuple(a[73:]) for a in (p,q,w)})==3
            return {m:self.alternate if m=='swap' else self.clean for m in job['rows']}
        assert device=='cpu' and job['job']==len(self.called)+1
        self.called.append(job['job'])
        kind='residual' if head is None else 'head'
        for who in (job['recipient'],job['donor'],job['same']):
            if who:
                a=bank[who][layer,kind]
                assert a[0,0]==layer and a[-1,-1]==self.captures.index(who)+1
        x=bank[job['recipient']][layer,kind].expand(len(job['rows']),-1,-1)
        y=r.alter(x,job,bank,layer,head)
        assert torch.equal(y[0],y[1]) and not torch.equal(y[0],y[2])
        switch=job['recipient']=='B.en.G' and (layer,head) in [(8,None),(53,31)]
        return {label:(self.alternate if label=='swap' and switch else self.clean) for label in job['rows']}
    def post_capture(self,model,rec,ctx,tag,device):
        assert tag not in self.post_map
        self.post_map[tag]=ctx['input_ids'][-5:]
        assert self.post_map[tag][:3]==[100,45518,107] and self.post_map[tag][-1]==101
        states={};refs={}
        for i in range(60):
            for k,w in [('head',16384 if i%6==5 else 8192),('residual',5376)]:
                if w not in self.post_vectors:
                    x=torch.ones((2,w),dtype=torch.bfloat16)
                    self.post_vectors[w]=(x,rec.vector(x))
                states[i,k],refs[f'{i}.{k}']=self.post_vectors[w]
        rec.event('trace',case=tag,score=self.clean,states=refs)
        return states
    def post_apply(self,model,rec,ctx,bank,j,loc,device):
        assert j['slot']==len(self.post_calls)+1
        self.post_calls.append(j['slot'])
        fields=[key for key in j['inputs'].values() if key]
        for key in fields:
            assert key in bank and ctx[key,True]['input_ids'][-5:]==self.post_map[key]
        assert (len({tuple(self.post_map[k]) for k in fields})==1)==bool(j['anchor'])
        i=pc.ARMS.index(j['arm'])
        switch=j['recipient']=='B.en.G' and (loc['layer'],loc['head']) in [(8+i,None),(53-i,31)]
        return {k:self.alternate if k=='swap' and switch else self.clean for k in j['rows']}
    def nominate(self,scores):
        sites=self.real_nominate(scores)
        assert sites['selected_head']['layer']==53 and sites['selected_head']['head']==31
        assert sites['selected_residual']['layer']==8
        self.locked.append(sites)
        return sites


class Cut(Exception):pass

def qa_hw(i):
    return dict(gpu='OFFLINE CHECK',pod_sha256=r.sha(('test'+str(i)).encode()),torch='CPU CHECK',
                transformers='5.27.1',model_code='9485fcd93164ece7ec077e39c608459ad7cd02227922459f4c0516dca426f53f',
                tokenizers='0.23.3',accelerate='1.16.0')

def inspect(folder):
    return vr.verify_run(folder,None,partial=True,_offline_test=True)

def exercise(tmp,name,tk,cuts):
    path=tmp/name
    row=r.read('schedule.jsonl')[0]
    fixture=Fixture(next(a['input_ids'] for a in r.read('rendered.jsonl') if row['case'] in a['case_ids'] and not a['thinking']))
    fixture.real_draw=r.draw;fixture.real_nominate=r.nominate
    emit=r.Log.emit
    def interrupt(log,tx):
        emit(log,tx)
        for k,v in tx:
            if k=='decode':tag=f"decode-{v['group']}-{v['batch']}-{v['step']}"
            elif k=='generation':tag=f"trial-{v['trial']}"
            elif k in ('post_job','assignment_job','formation_job'):tag=k+'-'+str(v['slot'])
            elif k=='trace':tag=f"trace-{v['case']}"
            elif k in ('patch_start','intervention'):tag=k+'-'+str(v['job'])
            else:tag=k
            if cuts and tag==cuts[0]:
                cuts.pop(0)
                raise Cut(tag)
    epoch=int(time.time())-10
    sessions=0
    while True:
        with jr.exclusive(path,sessions>0) as out:
            recovered=jr.finish_intent(out)
            state=inspect(out) if sessions else r.cursor_defaults()
            assert state['sessions']==sessions
            log=r.Log(out,epoch+27000)
            if sessions:
                assert log.head==state['head']
                reject(r.enter_session,r.Log(out,epoch+27001),state,qa_hw(0),epoch+1)
                assert log.head==state['head']
            r.enter_session(log,state,qa_hw(sessions//2),epoch,recovered)
            sessions+=1
            log.event('weights_verified',revision='842da3794eaa0b77d5f08bae87a17459d91ff475')
            if sessions==1:
                fixture.clean=log.scores(fixture.stock)
                fixture.alternate=log.scores(fixture.changed)
            try:
                with patch.object(r,'draw',fixture.draw),patch.object(r,'capture',fixture.capture),\
                     patch.object(r,'intervention',fixture.patch_job),patch.object(r,'nominate',fixture.nominate),\
                     patch.object(pc,'capture',fixture.post_capture),patch.object(pc,'intervene',fixture.post_apply),\
                     patch.object(fc,'probe',fixture.e_probe),patch.object(fc,'apply',fixture.e_apply),\
                     patch.object(r.Log,'emit',interrupt),redirect_stdout(io.StringIO()):
                    r.collect(fixture,tk,log,state,device='cpu')
                break
            except Cut as err:
                print('Offline pause',err,flush=True)
                if sessions%2:log.event('interrupt',error_type='work_deadline')
                if sessions==1:
                    reject(vr.verify_run,out,None,partial=True)
                    reject(vr.verify_run,out,tmp/'premature',_offline_test=True)
                    # Damage a referenced vector in the temporary archive.
                    v=out/'vectors'/(json.loads((out/'events.jsonl').read_bytes().splitlines()[3])['body']['score']['vector']['sha256']+'.z')
                    saved=v.read_bytes()
                    v.write_bytes(saved+b'x');reject(inspect,out);v.write_bytes(saved)
                    file=out/'events.jsonl'; saved=file.read_bytes()
                    file.write_bytes(saved.replace(b'OFFLINE CHECK',b'OFFLINE BAD!!',1))
                    reject(inspect,out);file.write_bytes(saved)
    if sessions>1:
        # Recover a committed completion whose final HEAD file was never installed.
        head=(path/'HEAD').read_bytes(); (path/'HEAD').unlink()
        saved=(path/'events.jsonl').stat().st_size
        original=vr.verify_run
        def offline(*a,**kw):return original(*a,**kw,_offline_test=True)
        with jr.exclusive(path,True),patch.object(vr,'verify_run',offline):
            r.run_locked(Obj(resume=True,billing_start_epoch=epoch),path,qa_hw(0),lambda:None)
        assert (path/'HEAD').read_bytes()==head and saved==(path/'events.jsonl').stat().st_size
    assert not cuts and len(fixture.locked)==1 and len(fixture.captures)==27
    assert fixture.called==list(range(1,8041))
    assert len(fixture.draws)==len(set(fixture.draws))==3728
    assert fixture.transfers==list(range(1,257)) and len(fixture.transfer_keys)==80
    reject(r.Log,path,epoch+27000)
    report=tmp/(name+'-report')
    vr.verify_run(path,report,_offline_test=True)
    meta=json.loads((report/'primary.json').read_bytes());meta.pop('head_sha256')
    files={p.name:r.digest(p) for p in report.glob('*.csv')}
    assert len(files)==29
    data=json.loads((report/'assignment_summary.json').read_bytes())
    assert data.pop('head_sha256')==(path/'HEAD').read_text().strip()
    assert data['assignment_executed']==256 and data['observed_rows']==1536
    post=json.loads((report/'post_summary.json').read_bytes())
    forecasts=json.loads((report/'predictions.json').read_bytes())
    assert forecasts['head_sha256']==post['head_sha256']==(path/'HEAD').read_text().strip()
    assert [q['forecast'] for q in forecasts['predictions']]==[True,True,True,False,False,True,False,True,True]
    for d in (post,forecasts):del d['head_sha256']
    assert post['observed_rows']==73224 and post['post_unavailable']==0 and post['post_traces']==105
    assert fixture.post_calls==list(range(1,24121)) and len(fixture.post_map)==105
    for idx,arm in enumerate(pc.ARMS):
        assert post['locks'][arm]['selected_head']['layer']==53-idx
        assert post['locks'][arm]['selected_residual']['layer']==8+idx
    digest=hashlib.sha256();counts={}
    with (path/'events.jsonl').open('rb') as file:
        for s in file:
            b=json.loads(s)['body'];k=b['kind']
            if k in ['session','interrupt','weights_verified']:continue
            del b['i'],b['when'];digest.update(r.encode(b)+b'\n')
            counts[k]=counts.get(k,0)+1
    assert counts==dict(group_start=644,group_end=644,position_one=644,decode=3728,generation=65044,
                        formation_plan=1,formation_trace=counts['formation_trace'],formation_lock=1,formation_job=47120,
                        trace=27,patch_start=8040,intervention=8040,lock=1,post_plan=1,post_trace=105,post_job=24120,post_lock=1,assignment_plan=1,assignment_trace=80,assignment_job=256,complete=1)
    print(name,sessions,'sessions',counts,digest.hexdigest(),flush=True)
    report_e=json.loads((report/'formation_summary.json').read_bytes())
    assert report_e.pop('head_sha256')==(path/'HEAD').read_text().strip()
    assert report_e['formation_executed']==47120 and report_e['observed_rows']==163920
    return files,meta,digest.hexdigest(),post,forecasts,data,report_e


def check_caps():
    """Exercise the exact terminal step and resume one step short of each ceiling."""
    schedule=r.read('schedule.jsonl')
    for cap in (128,512):
        group=next(x['group'] for x in schedule if x['max_new_tokens']==cap)
        rows=[x for x in schedule if x['group']==group and x['batch']==1]
        assert len(rows)==51
        ctx=next(x for x in r.read('rendered.jsonl') if x['input_ids_sha256']==rows[0]['ids_sha256'])
        z=vector(236977)[None,None,:]
        record=[];drawn=[]
        def fixed(input_ids,cache=None,**kw):
            if cache is None:return Obj(cache=Cache(),logits=z)
            return Obj(cache=cache,logits=z.expand(cache.n,1,-1))
        def choice(scores,b,step):
            drawn.append(step)
            return [236977]*len(b)
        log=Obj(check=lambda:None,vector=lambda t:0,scores=lambda t:dict(winner=236977,vector=0),
                event=lambda kind,**kw:None,emit=record.extend)
        tok=Obj(all_special_ids=[1,50,106],decode=lambda ids,**kw:'x'*len(ids))
        for repeat in (False,True):
            state=r.cursor_defaults()
            if repeat:
                state.update(opened=group,score=dict(winner=236977,vector=0),
                             steps=[v for k,v in record if k=='decode'][:-1])
            drawn.clear();record.clear()
            with patch.object(r,'draw',choice):
                r.generate_group(fixed,tok,log,ctx,rows,state,device='cpu')
            assert drawn==([cap-1] if repeat else list(range(cap)))
            out=[x for k,x in record if k=='generation']
            assert len(out)==51 and all(x['outcome']=='limit' and len(x['generated_ids'])==cap for x in out)
    print('PASS | 128 and 512 step caps | only the remaining step drawn after restart',flush=True)

def check_hooks(tmp):
    """Real PyTorch hook registration and removal on CPU identities with frozen channel widths."""
    class Wire:
        def __init__(self):
            self.layers=[torch.nn.Identity() for _ in range(60)]
            for layer in self.layers:layer.self_attn=Obj(o_proj=torch.nn.Identity())
            self.model=Obj(language_model=Obj(layers=self.layers))
            self.level=1
        def __call__(self,input_ids,**kwargs):
            n=len(input_ids);changes=[]
            for i,m in enumerate(self.layers):
                for kind,module,w in [('head',m.self_attn.o_proj,16384 if i%6==5 else 8192),('residual',m,5376)]:
                    x=torch.full((n,2,w),self.level,dtype=torch.bfloat16)
                    z=module(x)
                    if n>1 and not torch.equal(z,x):changes.append((i,kind))
            self.changes=changes
            return Obj(logits=vector()[None,None,:].expand(n,1,-1))
    wire=Wire();job=r.read('causal_schedule.jsonl')[7920]
    ctx={(k,False):d for d in r.read('rendered.jsonl') for k in d['case_ids'] if not d['thinking']}
    with jr.exclusive(tmp/'hooks',False) as folder,torch.inference_mode():
        log=r.Log(folder,time.time()+60)
        bank={}
        for i,k in enumerate((job['recipient'],job['donor'],job['same']),1):
            wire.level=i
            bank[k]=r.capture(wire,log,ctx[k,False],k,'cpu')
        wire.level=1
        for layer,head in [(0,None),(59,None),(0,0),(0,31),(59,31)]:
            scores=r.intervention(wire,log,ctx,bank,job,layer,head,'cpu')
            assert scores['self']==scores['clean']
            assert wire.changes==[(layer,'residual' if head is None else 'head')]
            assert not any(m._forward_hooks or m.self_attn.o_proj._forward_pre_hooks for m in wire.layers)
        for layer,head in [(-1,None),(60,0),(2,-1),(0,32)]:
            reject(r.alter,torch.zeros((6,2,8192)),job,bank,layer,head)
    print('PASS | 60 dual hook pairs, first and last layers, sliding and global head boundaries, invalid indices',flush=True)


def check():
    if not __debug__:raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='g4-offline-') as td:
        tmp=Path(td)
        guards(tmp)
        check_caps()
        check_hooks(tmp)
        tk=AutoTokenizer.from_pretrained(r.ROOT/'model',local_files_only=True,trust_remote_code=False)
        steps=['decode-1-1-1','trial-51','decode-1-2-4','trace-B.en.E','patch_start-1','intervention-1980',
               'intervention-3960','lock','patch_start-3961','patch_start-7921','intervention-8040','trial-22422',
               'post_plan','post_trace','post_job-3961','post_job-11880','post_lock',
               'post_job-11881','post_job-23761','post_job-24120',
               'trial-22473','trial-22523','trial-23988','trial-24038',
               'trial-24089','trial-24139','trial-25604','trial-25654','assignment_plan','assignment_trace','assignment_job-1',
               'assignment_job-64','assignment_job-128','assignment_job-193','assignment_job-256','trial-25705','trial-65044','formation_plan','formation_trace','formation_job-3960',
               'formation_lock','formation_job-39601','formation_job-47120']
        resumed=exercise(tmp,'resumed',tk,steps)
        baseline=exercise(tmp,'uninterrupted',tk,[])
        assert resumed==baseline
        print('PASS | matching ordered payloads, 29 CSVs and all 5 JSON reports across 43 stops | CPU fixtures only')
if __name__=='__main__':check()
