"""Local-weight 31B runner. No web API, credential access or provisioning. Output is external to this directory."""
import argparse,datetime,hashlib,json,math,os,sys,time,zlib
from pathlib import Path
from itertools import groupby
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",CUBLAS_WORKSPACE_CONFIG=":4096:8")
from schedules import ROOT,encode,read,sha
from journal import Journal,Deadline,utc,exclusive,finish_intent,atomic,anchor,unseal
import signal
def require(ok,message):
    if not ok:raise RuntimeError(message)
def digest(f,check=None):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**23),b''):
            if check:check()
            h.update(chunk)
    return h.hexdigest()
def uniform(seed,step):
    # Midpoint on a 52-bit uniform grid in the open interval (0,1).
    n=int.from_bytes(hashlib.sha256(bytes.fromhex(seed)+step.to_bytes(4,'big')).digest()[:8],'big')>>12
    return (n+0.5)*2**-52
def decode_answer(ids,tok):
    stop=ids[-1] if ids[-1] in (106,1,50) else None
    body=ids[:-1] if stop is not None else ids[:]
    initial=body[:3]==[100,45518,107]
    closed=body.index(101,3) if initial and 101 in body[3:] else None
    ans=body[closed+1:] if closed is not None else ([] if initial else body)
    malformed=any(i in tok.all_special_ids for i in ans) or (initial and (closed is None or 100 in body[3:closed]))
    text=tok.decode(ans,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if ids==[106]:label='immediate_turn'
    elif stop is None:label='limit'
    elif stop==1:label='document_end'
    elif stop==50:label='tool_boundary'
    elif malformed:label='ambiguous_control'
    elif not ans and closed is not None:label='post_thought_turn'
    elif not text:label='empty_decoded_payload'
    elif text.isspace():label='whitespace'
    else:label='visible'
    return dict(generated_ids=ids,first_id=ids[0],first_is_special=ids[0] in tok.all_special_ids,
                stop_id=stop,channel_close_index=closed,ambiguous=malformed,answer_ids=ans,
                answer=text,answer_hex=text.encode().hex(),visible_bytes=len(text.encode()),outcome=label)
class Log(Journal):
    def scores(self,x):
        import torch,numpy as np
        rec=self.vector(x)
        z=x.detach().cpu().to(torch.float64).numpy()
        require(z.shape==(262144,) and np.isfinite(z).all(),'invalid score vector')
        win=int(z.argmax())
        competitor=win if win!=106 else (int(z[:106].argmax()) if z[:106].max()>=z[107:].max() else 107+int(z[107:].argmax()))
        k=np.argpartition(z,-20)[-20:]
        threshold=z[k].min()
        best=np.flatnonzero(z>threshold)
        candidates=np.r_[best,np.flatnonzero(z==threshold)[:20-len(best)]]
        top=sorted(map(int,candidates),key=lambda t:(-z[t],t))
        lp=float(z[win])+math.log(float(np.exp(z-z[win]).sum()))
        ids=list(dict.fromkeys(top+[106,1,50,236977,17699,237331,237005,236926,237024]))
        return dict(vector=rec,winner=win,ties=int(np.count_nonzero(z==z[win])),rival=competitor,
                    delta=float(z[106]-z[competitor]),top20=top,
                    scores={str(i):[float(z[i]),float(z[i]-lp)] for i in ids})
def nominate(scores):
    selected={}
    for kind in ['residual','head']:
        candidates=[]
        for (layer,head),q in scores.items():
            if (kind=='residual')!=(head is None) or (head is None and layer==59):continue
            gain=(q['B.en.E']-q['B.en.G'])/2
            candidates.append((-abs(gain),layer,head,gain))
        _,l,h,g=min(candidates)
        selected['selected_'+kind]=dict(layer=l,head=h,discovery_gain=g)
        selected['control_'+kind]=dict(layer=(l+6)%59 if h is None else l,head=None if h is None else (h+16)%32)
    return selected

def draw(z,b,step):
    import torch
    require(bool(torch.isfinite(z).all().item()),'nonfinite score')
    us=torch.tensor([uniform(t['seed_hex'],step) if t['rep'] else 0.5 for t in b],
                    dtype=torch.float64,device=z.device)
    cdf=torch.softmax(z.double()/0.7,dim=-1).cumsum(-1)
    cdf[:,-1]=1.
    choice=torch.searchsorted(cdf,us[:,None],right=False).flatten()
    if not b[0]['rep']:choice[0]=z[0].argmax()
    return choice.tolist()

def generate_group(model,tok,log,ctx,rows,state,device='cuda'):
    import torch
    log.check()
    x=torch.tensor([ctx['input_ids']],device=device)
    group=rows[0]['group']
    if state['opened'] is None:log.event('group_start',group=group,ids_sha256=ctx['input_ids_sha256'])
    else:require(state['opened']==group,'wrong open group')
    start=state['score']
    history=state['steps']
    for batch_id,batch in groupby(rows,key=lambda a:a['batch']):
        b=list(batch)
        if b[-1]['trial']<=state['n']:continue
        require(b[0]['trial']>state['n'],'partial transaction')
        n=len(b);cap=b[0]['max_new_tokens']
        log.check()
        result=model(input_ids=x,use_cache=True,logits_to_keep=1,return_dict=True)
        cache=result.cache
        if start is None:
            start=log.scores(result.logits[0,-1])
            log.event('position_one',group=group,score=start)
        else:
            require(start['vector']==log.vector(result.logits[0,-1]),'prefix score drift')
        cache.batch_repeat_interleave(n)
        z=result.logits[:,-1,:].expand(n,-1)
        seq=[[] for _ in b];done=[False]*n;after=[None]*n;awaiting=[]
        # Restore the original batch layout and pad the same stopped lanes.
        # Consume committed IDs without sampling. Capture no second observations.
        for step in range(cap):
            log.check()
            if step:
                result=model(input_ids=choice[:,None],cache=cache,use_cache=True,logits_to_keep=1,return_dict=True)
                cache=result.cache;z=result.logits[:,-1,:]
            require(z.shape==(n,262144),'vocabulary size')
            post={}
            for ix in awaiting:
                after[ix]=log.scores(z[ix]);post[str(ix)]=after[ix]
            awaiting=[]
            if step<len(history):
                record=history[step]
                require(record['batch']==batch_id and record['step']==step,'prefix offset')
                sampled=record['tokens']
                require(set(post)==set(record['post']) and all(x['vector']==record['post'][k]['vector'] for k,x in post.items()),'channel score drift')
                for k,v in record['post'].items():after[int(k)]=v
            else:
                sampled=draw(z,b,step)
                sampled=[None if done[ix] else y for ix,y in enumerate(sampled)]
            active=[i for i,xid in enumerate(sampled) if xid is not None]
            chosen=z[active,[sampled[i] for i in active]].tolist()
            require(all(math.isfinite(x) for x in chosen),'nonfinite selected score')
            for ix,y in enumerate(sampled):
                if done[ix]:
                    require(y is None,'token after terminal');continue
                require(type(y)==int and 0<=y<262144,'invalid ID')
                seq[ix].append(y)
                if y in (1,106,50):done[ix]=True
                elif y==101 and seq[ix][:3]==[100,45518,107] and 101 not in seq[ix][3:-1]:awaiting.append(ix)
            final=all(done) or step+1==cap
            if step<len(history):
                require(record['selected_z']==chosen and not final,'committed prefix drift')
            else:
                transaction=[('decode',dict(group=group,batch=batch_id,step=step,tokens=sampled,selected_z=chosen,post=post))]
                if final:
                    for r,ids,s in zip(b,seq,after):
                        out=decode_answer(ids,tok)
                        if r['rep']==0:require(ids[0]==start['winner'],'greedy mismatch')
                        close=out['channel_close_index']
                        require((s is not None)==(close is not None and close+1<len(ids)),'post-thought index')
                        transaction.append(('generation',dict(trial=r['trial'],post_thought=s,**out)))
                    if batch_id==2:transaction.append(('group_end',dict(group=group)))
                log.emit(transaction)
            if final:break
            choice=torch.tensor([0 if done[i] else v for i,v in enumerate(sampled)],device=device,dtype=torch.long)
        history=[]
        del result,cache,z

def capture(model,log,ctx,case,device='cuda'):
    import torch
    log.check()
    cache={};handles=[]
    def save(key,z):cache[key]=z[0,-2:,:].detach().clone()
    try:
        for i,lay in enumerate(model.model.language_model.layers):
            handles.append(lay.register_forward_hook(lambda m,a,z,j=i:save((j,'residual'),z)))
            handles.append(lay.self_attn.o_proj.register_forward_pre_hook(lambda m,a,j=i:save((j,'head'),a[0])))
        z=model(input_ids=torch.tensor([ctx['input_ids']],device=device),use_cache=False,logits_to_keep=1).logits[0,-1]
    finally:
        for h in handles:h.remove()
    require(len(cache)==120,'donor hooks')
    for (i,k),x in cache.items():
        require(tuple(x.shape)==(2,5376 if k=='residual' else 32*(512 if (i+1)%6==0 else 256)),'activation shape')
    states={str(i)+'.'+k:log.vector(x) for (i,k),x in cache.items()}
    log.event('trace',case=case,score=log.scores(z),states=states)
    return cache
def alter(tensor,job,bank,layer,head):
    import torch
    kind='residual' if head is None else 'head'
    require(type(layer)==int and 0<=layer<60 and (head is None or type(head)==int and 0<=head<32),'patch location')
    require(tensor.ndim==3 and tensor.shape[0]==len(job['rows']) and tensor.shape[1]>=2,'patch batch shape')
    require(tensor.shape[2]==(5376 if head is None else 32*(512 if (layer+1)%6==0 else 256)),'patch feature shape')
    width=tensor.shape[-1] if head is None else tensor.shape[-1]//32
    s=slice(0,width) if head is None else slice(head*width,(head+1)*width)
    dest=tensor.clone()
    for b,method in enumerate(job['rows']):
        if method=='clean':continue
        pos=-2 if method=='previous' else -1
        source=job['same'] if method=='same' else job['donor']
        clean=tensor[0,pos,s]
        value=bank[source][layer,kind][pos,s]
        if method=='self':value=clean
        if method=='norm':
            gen=torch.Generator(device='cpu').manual_seed(int(job['norm_seed'][:15],16))
            noise=torch.randn(width,device='cpu',generator=gen,dtype=torch.float32).to(tensor.device)
            amp=(value.float()-clean.float()).norm()
            value=(clean.float()+noise*(amp/noise.norm())).to(tensor.dtype)
        dest[b,pos,s]=value
    return dest
def intervention(model,log,contexts,bank,job,layer,head,device='cuda',*,thinking=False):
        import torch
        r=job['recipient']
        mod=model.model.language_model.layers[layer]
        count=[]
        def swap(z):
            count.append(True)
            return alter(z,job,bank,layer,head)
        if head is None:
            handle=mod.register_forward_hook(lambda m,args,y:swap(y))
        else:
            handle=mod.self_attn.o_proj.register_forward_pre_hook(lambda m,args:(swap(args[0]),*args[1:]))
        x=torch.tensor([contexts[r,thinking]['input_ids']],device=device).repeat(len(job['rows']),1)
        try:z=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1,:].cpu()
        finally:handle.remove()
        require(len(count)==1 and torch.equal(z[0],z[1]),'sham or hook failure')
        results={a:log.scores(t) for a,t in zip(job['rows'],z)}
        return results

def causal(model,log,contexts,state,device='cuda'):
    bank={};scores=state['scores'];lock=state['lock']
    for job in read('causal_schedule.jsonl')[state['j']:]:
        log.check()
        if job['job']==3961 and lock is None:
            require(len(scores)==1980,'incomplete discovery')
            lock=nominate(scores)
            log.event('lock',sites=lock)
        r=job['recipient']
        for k in (r,job['donor'],job['same']):
            if k and k not in bank:
                if k in state['traces']:
                    bank[k]={}
                    for tag,ref in state['traces'][k].items():
                        idx,kind=tag.split('.')
                        bank[k][int(idx),kind]=log.restore(ref,device)
                else:bank[k]=capture(model,log,contexts[(k,False)],k,device)
        location=lock[job['site']] if job['layer'] is None else job
        layer,head=location['layer'],location['head']
        log.check()
        if state['pending_job']!=job['job']:
            log.event('patch_start',job=job['job'],layer=layer,head=head)
        log.check()
        results=intervention(model,log,contexts,bank,job,layer,head,device)
        log.event('intervention',job=job['job'],layer=layer,head=head,results=results)
        if job['stage']=='discovery':
            scores.setdefault((layer,head),{})[r]=results['swap']['delta']-results['clean']['delta']
        if job['job']%250==0:print('Intervention batch',job['job'],utc(),flush=True)

def cursor_defaults():
    return dict(opened=None,steps=[],score=None,n=0,j=0,scores={},lock=None,traces={},pending_job=None,
                sessions=0,prior=None,ended=False,billings={},interrupted=False)

def collect(model,tok,log,state,device='cuda'):
    import torch
    ctx={(k,r['thinking']):r for r in read('rendered.jsonl') for k in r['case_ids']}
    with torch.inference_mode():
        for g,it in groupby(read('schedule.jsonl'),key=lambda a:a['group']):
            b=list(it)
            if b[-1]['trial']>state['n']:
                generate_group(model,tok,log,ctx[b[0]['case'],b[0]['thinking']=='on'],b,state,device)
                state.update(opened=None,steps=[],score=None,n=b[-1]['trial'])
                print('Completed group',g,utc(),flush=True)
            if g==6 and state['j']<8040:
                causal(model,log,ctx,state,device)
                state.update(j=8040)
        from post_collect import collect as post_thought
        # Once post work is verified, a restart in a control group skips all prior phases.
        post=state.get('post') or {}
        if post.get('next')==24120:
            post_counts=dict(post_slots=24120,post_executed=post['done'],
                    post_unavailable=24120-post['done'],post_traces=len(post['traces']))
        else:
            require(state['n']==22422,'unexpected control prefix before causal completion')
            post_counts=post_thought(model,log,ctx,state,device)
        ab={(r['case_ids'][0],r['thinking']):r for r in read('ab_rendered.jsonl')+read('ba_rendered.jsonl')}
        for g,it in groupby(read('ab_schedule.jsonl')+read('ba_schedule.jsonl'),key=lambda a:a['group']):
            b=list(it)
            if b[-1]['trial']<=state['n']:continue
            require(b[0]['trial']<=state['n']+1 and b[0]['trial']>22422,'control gap')
            x=ab[b[0]['case'],b[0]['thinking']=='on']
            require(x['input_ids_sha256']==b[0]['ids_sha256'],'control encoding')
            generate_group(model,tok,log,x,b,state,device)
            state.update(opened=None,steps=[],score=None,n=b[-1]['trial'])
            print('Completed control group',g,utc(),flush=True)
        require(state['n']>=25654 and state['j']==8040,'incomplete assignments')
        from assignment_collect import collect as transfer
        a=state.get('assignment') or {}
        if a.get('next')==256:
            assignment_counts=dict(assignment_slots=256,assignment_executed=a['done'],
                assignment_unavailable=256-a['done'],assignment_partial_controls=a['partial_controls'],
                assignment_traces=len(a['traces']))
        else:
            require(state['n']==25654,'incomplete assignment transfers')
            assignment_counts=transfer(model,log,ab,state,device)
        e={(r['case_ids'][0],r['thinking']):r for r in read('e_rendered.jsonl')}
        for g,it in groupby(read('e_schedule.jsonl'),key=lambda a:a['group']):
            b=list(it)
            if b[-1]['trial']<=state['n']:continue
            require(b[0]['trial']<=state['n']+1 and b[0]['trial']>25654,'formation gap')
            ctx=e[b[0]['case'],b[0]['thinking']=='on']
            require(ctx['input_ids_sha256']==b[0]['ids_sha256'],'formation context')
            generate_group(model,tok,log,ctx,b,state,device)
            state.update(opened=None,steps=[],score=None,n=b[-1]['trial'])
            print('Completed formation group',g,utc(),flush=True)
        require(state['n']==65044,'incomplete generation')
        from formation_collect import collect as investigate
        new_counts=investigate(model,tok,log,state,device)
    log.event('complete',generations=65044,formation_generations=39390,**new_counts,original_generations=22422,control_generations=3232,
              ab_generations=1616,ba_generations=1616,
              intervention_batches=8040,**post_counts,**assignment_counts)
    atomic(log.path/'HEAD',(log.head+'\n').encode())

def enter_session(log,state,hardware,epoch,recovered=False):
    require(not state['ended'],'complete study')
    pod=hardware['pod_sha256']
    require(epoch==state['billings'].get(pod,epoch),'billing start changed on same pod')
    require(log.until==epoch+27000 and 0<=time.time()-epoch<27000,'billing window exceeded')
    log.check()
    if state['sessions'] and not state['interrupted']:
        log.event('interrupt',error_type='unclosed_session')
    prior=state['prior'] or {}
    changes=sorted(k for k in set(prior)|set(hardware) if prior.get(k)!=hardware.get(k)) if prior else []
    log.event('session',session=state['sessions']+1,previous=log.head,hardware=hardware,changed=changes,
              billing_start=epoch,time_limit=log.until,recovered_intent=recovered,
              committed_trials=state['n'],committed_jobs=state['j'],pending_job=state['pending_job'],
              saved_steps=len(state['steps']),opened=state['opened'])

def run_locked(args,target,info,stop):
    import torch,tempfile
    from transformers import Gemma4ForConditionalGeneration,AutoTokenizer
    import verify_run
    if args.resume:
        recovered=finish_intent(target)
        cutoff=args.billing_start_epoch+27000
        timer=time.monotonic()+max(0,cutoff-time.time())
        def during_audit():
            reason=stop()
            if reason or time.time()>=cutoff or time.monotonic()>=timer:raise Deadline(reason or 'work_deadline')
        state=verify_run.verify_run(target,None,partial=True,check=during_audit)
        if state['ended']:
            if not (target/'HEAD').exists():atomic(target/'HEAD',(state['head']+'\n').encode())
            print('Already complete. No new processing.');return
    else:
        state=cursor_defaults(); recovered=False
    log=Log(target,args.billing_start_epoch+27000,stop)
    require(log.head==state.get('head',anchor()),'changed journal')
    enter_session(log,state,info,args.billing_start_epoch,recovered)
    try:
        with tempfile.TemporaryDirectory() as td:
            for f in (ROOT/'model').iterdir():
                if f.name!='origin.json':(Path(td)/f.name).symlink_to(f)
            for name,d in json.loads((ROOT/'shards.json').read_bytes()).items():
                log.check()
                f=(args.weights/name).resolve(strict=True)
                require(f.stat().st_size==d['bytes'] and digest(f,log.check)==d['sha256'],'unverified weights')
                (Path(td)/name).symlink_to(f)
            tok=AutoTokenizer.from_pretrained(td,local_files_only=True,trust_remote_code=False)
            log.check()
            model,info=Gemma4ForConditionalGeneration.from_pretrained(td,local_files_only=True,trust_remote_code=False,
                device_map={"":0},use_safetensors=True,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True,use_kernels=False)
            require(not any(info.get(k) for k in ('unexpected_keys','missing_keys','mismatched_keys','error_msgs','conversion_errors')),'weight loading discrepancy')
            model.eval().requires_grad_(False)
            require(all(p.is_cuda for p in model.parameters()) and len(model.model.language_model.layers)==60,'model placement')
            require(model.model.language_model.layers[0].self_attn.q_proj.weight.dtype==torch.bfloat16,'weights dtype')
            require(model.model.language_model.config._attn_implementation=='sdpa','attention implementation')
            log.event('weights_verified',revision='842da3794eaa0b77d5f08bae87a17459d91ff475')
            collect(model,tok,log,state)
    except BaseException as err:
        if not log.busy and not (target/'HEAD').exists() and not getattr(log,'ended',False):
            log.event('interrupt',error_type=str(err) if isinstance(err,Deadline) else type(err).__name__)
        if isinstance(err,Deadline):
            print('Checkpoint saved. Collection incomplete.',log.head,flush=True)
            raise SystemExit(75)
        raise

def execute(args):
    import torch,transformers,platform,importlib.metadata
    from transformers.models.gemma4 import modeling_gemma4
    import verify,check_inputs
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    signaled=[]
    for signum in (signal.SIGTERM,signal.SIGINT):
        signal.signal(signum,lambda sig,frame:signaled.append(signal.Signals(sig).name))
    verify.verify()
    check_inputs.check()
    from control_plan import check_tokens
    check_tokens()
    from formation_design import check_tokens as check_formation_tokens
    check_formation_tokens()
    require(sys.version_info[:2]==(3,12) and torch.__version__=='2.10.0+cu128' and transformers.__version__=='5.27.1','runtime pin')
    model_hash=digest(Path(modeling_gemma4.__file__))
    require(model_hash==json.loads((ROOT/'checkpoints.json').read_bytes())['gemma-4-31B-it']['transformers_gemma4_source_sha256'],'modeling file drift')
    require(torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),'requires 1 H200')
    require(0<=time.time()-args.billing_start_epoch<27000,'invalid or expired billing epoch')
    torch.manual_seed(31);torch.backends.cuda.matmul.allow_tf32=False
    prop=torch.cuda.get_device_properties(0)
    identity=str(getattr(prop,'uuid',None) or platform.node())
    pod=os.environ.get('RUNPOD_POD_ID') or platform.node()
    info=dict(gpu=torch.cuda.get_device_name(0),capacity=prop.total_memory,compute=list(torch.cuda.get_device_capability(0)),
              pod_sha256=sha(pod.encode()),gpu_sha256=sha(identity.encode()),python=sys.version,torch=str(torch.__version__),
              cuda=torch.version.cuda,model_code=model_hash,platform=platform.platform(),transformers=transformers.__version__,
              accelerate=importlib.metadata.version('accelerate'),tokenizers=importlib.metadata.version('tokenizers'))
    require(info['accelerate']=='1.16.0' and info['tokenizers']=='0.23.3','runtime dependency pin')
    with exclusive(args.results,args.resume) as target:
        try:run_locked(args,target,info,lambda:signaled[0] if signaled else None)
        except Deadline:
            print('Paused before opening a new session. Preserve the results directory.')
            raise SystemExit(75)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--billing-start-epoch',type=int,required=True)
    parser.add_argument('--resume',action='store_true',help='Verify a previous result directory and continue its first unfinished work.')
    parser.add_argument('--execute-frozen-31b',action='store_true',required=True)
    execute(parser.parse_args())
