"""Offline controls for the formation measurements and transfer paths. No weights or inference."""
from types import SimpleNamespace as Box
from pathlib import Path
import tempfile,time
import torch
import journal as jr
import runner as r
from formation_collect import probe,unpack,apply,Scores,nominate
from formation_design import TARGET,PROBES,tokenizer,label,ID,T1,patches,LANG
from formation_plan import Sources,screen,slots
from formation_verify import nom,metrics
from formation_reports import evaluate,checks,sites,bridge

class Wire:
    def __init__(self):
        self.depth=[torch.nn.Identity() for _ in range(60)]
        for d in self.depth:d.self_attn=Box(o_proj=torch.nn.Identity())
        self.model=Box(language_model=Box(layers=self.depth,norm=torch.nn.Identity()))
        self.config=Box(get_text_config=lambda:Box(final_logit_softcapping=30.0))
    def lm_head(self,z):
        q=torch.zeros((len(z),262144),dtype=torch.float32)
        q[:,236977]=z[:,0]
        return q
    def __call__(self,input_ids,**kw):
        n=len(input_ids)
        self.changed=[]
        for i,d in enumerate(self.depth):
            for kind,mod,width in [('head',d.self_attn.o_proj,16384 if i%6==5 else 8192),('residual',d,5376)]:
                x=torch.full((n,2,width),self.level+i,dtype=torch.bfloat16)
                a=mod(x)
                if not torch.equal(a,x):self.changed.append((kind,i))
        z=torch.zeros((n,1,262144),dtype=torch.float32)
        z[:,:,106]=4
        return Box(logits=z)

def check():
    assert __debug__
    torch.set_num_threads(1)
    tok=tokenizer()
    assert screen([100,45518,107,101,106])=='empty'
    assert screen([100,45518,107,17,101])=='no_next'
    assert screen([100,45518,107,17,101,106])=='eligible'
    p=Sources(tok)
    stop=[106]; history=[100,45518,107,2100,101]
    sample=label('en','shin','book')
    eligible=0
    for row in slots():
        k=row['case']
        ids=stop
        if k==sample and not row['rep']:
            ids=(history if row['thinking']=='on' else [])+TARGET
            eligible+=1
        elif k==label('ja','shin','book') and row['thinking']=='on':
            ids=history[:3]+[236977,101,106]
        if ids==stop:v=dict(outcome='immediate_turn',answer='',answer_hex='',generated_ids=ids,visible_bytes=0,post_thought=None)
        else:v=dict(**r.decode_answer(ids,tok),post_thought={} if row['thinking']=='on' else None)
        p.watch(row,dict(v,trial=row['trial']))
    assert eligible==len(p.all_t1)==2
    assert len([x for x in p.path if x['kind']=='observed_hybrid'])==14
    assert p.counts[label('ja','shin','book')]['history_contains_sheen']==101
    assert set(p.hist)=={sample}
    scores={(l,h):[0.,1.] for l in range(60) for h in (None,*range(32))}
    scores[59,None]=[0.,20.]
    scores[58,None]=[-1.,2.]
    scores[59,31]=[-2.,3.]
    lock=nom(scores)
    assert nominate(scores)==lock and lock['selected_residual']['layer']==58 and lock['selected_head']['head']==31
    p.prepare(dict(off=lock,fixed_match=None))
    assert p.inputs[1] and p.inputs[3961] and not p.inputs[11881]
    for job in p.probes:
        b=p.inputs[job['slot']]
        if b and job['mode']=='post':
            for role,key in b.items():
                assert p.records[key]==p.ids[job[role],True]+history+TARGET[:job['step']]
        if job['mode']=='post' and job['bank']=='stop':assert p.location(job,lock) is None
    assert next(x for x in p.probes if x['task']=='path' and x['step']==6)['target']==106
    print('PASS | eligible, absent and SHEEN-bearing histories | exact generated path | fixed-prefix eligibility')
    wire=Wire()
    with tempfile.TemporaryDirectory() as folder,jr.exclusive(Path(folder)/"offline",False) as fresh,torch.inference_mode():
        log=r.Log(fresh,time.time()+90)
        bank={}
        ctx={}
        for i,k in enumerate(['recipient','donor','same']):
            wire.level=i+1
            ctx[k,False]=dict(input_ids=[2,3])
            info=probe(wire,log,[2,3],k,True,'cpu')
            z=log.restore(info['lens'],'cpu')
            assert z.shape==(60,11) and abs(float(z[0,0])-30*__import__('math').tanh((i+1)/30))<1e-5
            bank[k]=unpack(info['states'],log,'cpu')
            assert len(bank[k])==120 and bank[k][59,'head'].shape==(2,16384)
        wire.level=1
        task=dict(p.probes[39600],recipient='recipient',donor='donor',same='same')
        for layer,head in [(0,None),(59,None),(0,0),(59,31)]:
            x=apply(wire,Scores(log),ctx,bank,task,dict(layer=layer,head=head),'cpu')
            assert x['self']==x['clean'] and x['swap']['targets'][5]==4
            assert wire.changed==[('residual' if head is None else 'head',layer)]
            assert all(not d._forward_hooks and not d.self_attn.o_proj._forward_pre_hooks for d in wire.depth)
    print('PASS | dual hooks | all packed layers | projected scores | 6-row surgery and cleanup')
    def score(i):
        z=torch.zeros(262144,dtype=torch.float64);z[i]=7
        return metrics(z.numpy())
    ref,swapped=score(236977),score(237331)
    data={k:(swapped if k=='swap' else ref) for k in task['rows']}
    ctrl={k:ref for k in task['rows']}
    audit=Box(src=p,special=set(tok.all_special_ids),measurements={p.inputs[39601]['recipient']:(None,ref,None)})
    assert evaluate(audit,p.probes[39600],lock,data,ctrl)['controlled_flip']
    assert not evaluate(audit,p.probes[39600],lock,data,data)['controlled']
    audit.results=[(j,None,{}) for j in p.probes]
    assert len(list(sites(audit)))==19800 and len(checks(audit))==3760
    y=checks(audit)
    assert bridge(audit,y)['available']==0
    for row in y:
        row.update(reciprocal_flip=True,layer=2,head=None)
    assert bridge(audit,y)['shared']==64
    print('PASS | reciprocal orientation | tied control rejected | unavailable rows preserved')
if __name__=='__main__':check()
