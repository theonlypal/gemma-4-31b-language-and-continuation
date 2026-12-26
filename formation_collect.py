"""Record the registered residual projections and perform the scheduled interventions."""
import json
from functools import lru_cache
from formation_design import PROBES
from formation_plan import Sources,slots
from post_collect import Recorder,need

def recover(log,tok):
    src=Sources(tok)
    it=slots()
    locks={}
    with (log.path/'events.jsonl').open('rb') as f:
        for n,line in enumerate(f):
            if n%128==0:log.check()
            if not any(w in line for w in (b'"kind":"generation"',b'"kind":"post_lock"',b'"kind":"lock"')):continue
            val=json.loads(line)['body']
            kind=val['kind']
            if kind=='generation':
                src.watch(next(it),val)
                if val['trial']==65044:break
            elif kind=='lock':locks['off']=val['sites']
            elif kind=='post_lock':locks.update(val['sites'])
    need(next(it,None) is None,'missing trials')
    src.prepare(locks)
    return src

def nominate(scores):
    need(len(scores)==1980,'incomplete formation screen')
    out={}
    for kind in ('residual','head'):
        choices=[]
        for (l,h),v in scores.items():
            if (h is None)!=(kind=='residual') or (h is None and l==59):continue
            need(len(v)==2,'missing reciprocal swap')
            gain=(v[1]-v[0])/2
            choices.append((-abs(gain),l,h,gain))
        _,l,h,gain=min(choices)
        out['selected_'+kind]=dict(layer=l,head=h,discovery_gain=gain)
        out['control_'+kind]=dict(layer=(l+6)%59 if h is None else l,head=None if h is None else (h+16)%32)
    return out

class Capture(Recorder):
    def vector(self,x):
        # Activations are packed by depth after the last hook returns.
        return None
    def event(self,name,**data):
        need(name=='trace','unexpected capture')
        self.score=data['score']

class Scores(Recorder):
    def scores(self,x):
        result=super().scores(x)
        if 'targets' not in result:
            result['targets']=x.detach().cpu()[PROBES].float().tolist()
        return result

def pack(bank,log,heads):
    import torch
    result={}
    for kind in ('residual','head') if heads else ('residual',):
        for i in range(0,60,10):
            z=torch.cat([bank[l,kind].reshape(-1) for l in range(i,i+10)])
            need(z.numel()<=262144,'activation block overflow')
            result[f'{i}.{kind}']=log.vector(z)
    return result

def unpack(refs,log,device):
    out={}
    for tag,ref in refs.items():
        a,k=tag.split('.')
        z=log.restore(ref,device)
        n=0
        for l in range(int(a),int(a)+10):
            d=5376 if k=='residual' else (16384 if l%6==5 else 8192)
            out[l,k]=z[n:n+d*2].reshape(2,d)
            n+=d*2
        need(n==z.numel(),'activation size drift')
    return out

def probe(model,log,ids,name,heads,device):
    import torch
    from runner import capture
    rec=Capture(log)
    bank=capture(model,rec,dict(input_ids=ids),name,device)
    z=torch.stack([bank[l,'residual'][-1] for l in range(60)])
    cfg=model.config.get_text_config()
    need(cfg.final_logit_softcapping==30.0,'unexpected output transform')
    projected=model.lm_head(model.model.language_model.norm(z))
    projected=(torch.tanh(projected/30.0)*30.0).float()
    need(projected.shape==(60,262144) and bool(torch.isfinite(projected).all()),'nonfinite projection')
    lens=projected[:,PROBES].contiguous()
    return dict(states=pack(bank,log,heads),score=rec.score,lens=log.vector(lens))

def apply(model,rec,contexts,bank,job,loc,device):
    from runner import intervention
    return intervention(model,rec,contexts,bank,job,loc['layer'],loc['head'],device,thinking=job['mode']=='post')

def collect(model,tok,log,state,device):
    p=state.get('formation') or {}
    src=recover(log,tok)
    if not p.get('planned'):log.event('formation_plan',**src.summary)
    traces=p.get('traces',{})
    for index,h in enumerate(src.keys):
        if h in traces:continue
        log.check()
        data=probe(model,log,src.records[h],h,h in src.patch_keys,device)
        log.event('formation_trace',index=index+1,input_sha256=h,**data)
        traces[h]=data['states']
    @lru_cache(maxsize=24)
    def restore(k):return unpack(traces[k],log,device)
    rec=Scores(log)
    discovery=p.get('scores',{})
    lock=p.get('lock')
    done=p.get('done',0)
    for job in src.probes[p.get('next',0):]:
        log.check()
        s=job['slot']
        if s==3961 and lock is None:
            lock=nominate(discovery)
            log.event('formation_lock',sites=lock)
        loc=src.location(job,lock)
        x=src.inputs[s]
        if loc is None:
            log.event('formation_job',slot=s,status='unavailable',reason='history' if x is None else 'termination_lock')
            continue
        on=job['mode']=='post'
        bank={k:restore(v) for k,v in x.items()}
        # Key by roles so that a repeated context remains an exact self-patch.
        ctx={(k,on):dict(input_ids=src.records[v]) for k,v in x.items()}
        data=dict(job,**{k:k for k in x})
        results=apply(model,rec,ctx,bank,data,loc,device)
        need(results['clean']==results['self'],'formation self copy')
        if s<=3960:
            def val(k):
                a=results[k]['targets']
                return a[0]-a[1]
            discovery.setdefault((loc['layer'],loc['head']),[]).append(val('swap')-val('clean'))
        log.event('formation_job',slot=s,status='observed',layer=loc['layer'],head=loc['head'],
                  results={k:z['vector'] for k,z in results.items()})
        done+=1
        if s%500==0:print('Formation batch',s,flush=True)
    return src.summary_counts(len(src.probes),done,len(traces))

