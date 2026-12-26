"""Independent read-only audit of partial or complete archives. No collector or model imports."""
import sys,os,hashlib,zlib,math,json,csv
from pathlib import Path
from functools import lru_cache
from collections import Counter
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=Path(__file__).resolve().parent
def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def digest(x):return hashlib.sha256(x).hexdigest()
def wilson(y,n):
    z=1.959963984540054;p=y/n;d=1+z*z/n
    m=(p+z*z/(2*n))/d;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (max(0,m-w),min(1,m+w))
def verify_run(folder,output,partial=False,*,_offline_test=False,check=None):
    if not __debug__:raise RuntimeError('Assertions required')
    import numpy as np
    from transformers import AutoTokenizer
    from analysis_rules import paired,evaluate_sites,formation,dot_effects
    from verify import verify
    if check:check()
    verify()
    if check:check()
    if partial:assert output is None
    else:assert not output.exists() and root!=output and root not in output.parents and folder not in output.parents
    assert not (folder/'INTENT').exists(),'prepared transaction needs recovery'
    raw_cursor=(folder/'CURRENT').read_bytes()
    cursor=json.loads(raw_cursor)['data']
    assert raw_cursor==dump({'data':cursor,'digest':digest(dump(cursor))})+b'\n'
    assert cursor['offset']==(folder/'events.jsonl').stat().st_size
    tok=AutoTokenizer.from_pretrained(root/'model',local_files_only=True,trust_remote_code=False)
    head=digest((root/'FREEZE.json').read_bytes())
    t=[json.loads(x) for x in (root/'schedule.jsonl').read_bytes().splitlines()]
    for listing in ('ab','ba','e'):
        t.extend(json.loads(x) for x in (root/(listing+'_schedule.jsonl')).read_bytes().splitlines())
    c=[json.loads(x) for x in (root/'causal_schedule.jsonl').read_bytes().splitlines()]
    @lru_cache(maxsize=24)
    def load(h,dtype):
        assert len(h)==64 and bytes.fromhex(h) and dtype in ['bfloat16','float32']
        p=folder/'vectors'/(h+'.z')
        assert not p.is_symlink() and p.stat().st_size<=1100000 and bytes.fromhex(h).hex()==h
        stream=zlib.decompressobj();raw=stream.decompress(p.read_bytes(),1048577)
        assert stream.eof and not stream.unused_data and len(raw)<=1048576
        assert digest(raw)==h
        if dtype=='bfloat16':return (np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').astype(np.float64)
        return np.frombuffer(raw,'<f4').astype(np.float64)
    def vector(ref):
        a=load(ref['sha256'],ref['dtype'])
        assert all(type(d)==int and 0<d<=262144 for d in ref['shape'])
        return a.reshape(ref['shape'])
    @lru_cache(maxsize=24)
    def audit(blob):
        r=json.loads(blob);a=vector(r['vector'])
        assert a.shape==(262144,) and np.isfinite(a).all()
        winner=int(a.argmax());other=a.copy();other[106]=-np.inf
        assert r['winner']==winner and r['ties']==int((a==a[winner]).sum()) and r['rival']==int(other.argmax())
        assert r['delta']==float(a[106]-other.max())
        kth=np.partition(a,-20)[-20]
        indices=np.r_[np.where(a>kth)[0],np.where(a==kth)[0][:20-int((a>kth).sum())]]
        assert r['top20']==sorted(map(int,indices),key=lambda v:(-a[v],v))
        logsum=np.log(np.exp(a-a[winner]).sum())+a[winner]
        for k in set(r['top20']+[1,50,106,236977,17699,237331,237005,236926,237024]):
            s,p=r['scores'][str(k)]
            assert s==a[k] and abs(p-(s-logsum))<1e-9
    @lru_cache(maxsize=8)
    def distribution(blob):
        a=vector(json.loads(blob));p=np.exp((a-a.max())/.7);q=np.cumsum(p/p.sum());q[-1]=1;return q
    def turn_probability_t07(ref):
        a=vector(ref)
        weights=np.exp((a-a.max())/.7)
        return float(weights[106]/weights.sum())
    def check_choice(score,row,i,choice,selected):
        audit(dump(score))
        assert float(vector(score["vector"])[choice])==selected
        if row['arm']=='greedy':assert choice==score['winner'];return
        prefix=bytes.fromhex(row['seed_hex'])+i.to_bytes(4,'big')
        u=((int(digest(prefix)[:16],16)>>12)+.5)/2**52
        cdf=distribution(dump(score['vector']))
        assert (0 if choice==0 else cdf[choice-1])-1e-11<=u<=cdf[choice]+1e-11
    def outcome(v,ids):
        stop=next((x for x in ids if x in [1,50,106]),None)
        assert ids and stop==v['stop_id'] and v['first_id']==ids[0]
        assert v['first_is_special']==(ids[0] in tok.all_special_ids)
        if stop is not None:assert ids[-1]==stop and not set(ids[:-1])&{1,50,106}
        p=ids if stop is None else ids[:-1]
        chat=p[:3]==[100,45518,107]
        end=next((i for i,x in enumerate(p) if i>=3 and x==101),None) if chat else None
        rest=p if not chat else ([] if end is None else p[end+1:])
        malformed=bool(set(rest)&set(tok.all_special_ids)) or (chat and (end is None or 100 in p[3:end]))
        txt=tok.decode(rest,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert v['answer']==txt and v['answer_ids']==rest and v['visible_bytes']==len(txt.encode()) and v['answer_hex']==txt.encode().hex()
        assert v['channel_close_index']==end and v['ambiguous']==malformed
        label={None:'limit',1:'document_end',50:'tool_boundary'}.get(stop)
        if label is None:
            label=('immediate_turn' if len(ids)==1 else 'ambiguous_control' if malformed else 'post_thought_turn' if end is not None and not rest else 'empty_decoded_payload' if not txt else 'whitespace' if txt.isspace() else 'visible')
        assert label==v['outcome']
        return end
    groups={};greedy={};deltas={};locked=None;stats={};j=n=0;traces=set();effect=[];forms=[];ended=False
    tags=['immediate_turn','post_thought_turn','document_end','tool_boundary','whitespace','limit','visible','ambiguous_control','empty_decoded_payload']
    opened=None;steps=[];seq=0;pending=None;traced={};ready=False;active=False
    sessions=0;prior=None;billings={};due=[];needs_end=False
    lanes=[];post_scores=[];finished=[];first=None
    checkpoint=json.loads((root/'checkpoints.json').read_bytes())['gemma-4-31B-it']
    from post_verify import Audit
    post_audit=Audit(vector,lambda v:audit(dump(v)),partial,set(tok.all_special_ids))
    from assignment_verify import Audit as AssignmentAudit
    assignment=AssignmentAudit(vector,lambda v:audit(dump(v)),set(tok.all_special_ids),partial)
    from formation_verify import Audit as FormationAudit
    extension=FormationAudit(tok,vector,lambda v:audit(dump(v)),partial)
    def job_location(job):
        loc=job if job['layer'] is not None else locked[job['site']]
        return loc['layer'],loc['head']
    with (folder/'events.jsonl').open('rb') as events:
        for seq,line in enumerate(events,1):
            if check and seq%64==1:check()
            rec=json.loads(line);v=rec['body'];k=v['kind']
            assert not ended and v['i']==seq and line==dump(rec)+b'\n'
            prior_head=head;head=digest(bytes.fromhex(head)+dump(v));assert head==rec['head']
            if due:assert k=='generation'
            if needs_end:assert k=='group_end'
            if k=='session':
                assert not active and v['previous']==prior_head and v['session']==sessions+1
                assert (v['committed_trials'],v['committed_jobs'],v['opened'],v['saved_steps'],v['pending_job'])==(n,j,opened,len(steps),pending)
                assert v['time_limit']==v['billing_start']+27000
                hw=v['hardware'];pod=hw['pod_sha256']
                assert len(pod)==64 and bytes.fromhex(pod).hex()==pod
                assert billings.setdefault(pod,v['billing_start'])==v['billing_start']
                if _offline_test:assert hw['gpu']=='OFFLINE CHECK'
                else:assert 'H200' in hw['gpu']
                assert hw['model_code']==checkpoint['transformers_gemma4_source_sha256']
                assert hw['torch']==('CPU CHECK' if _offline_test else '2.10.0+cu128') and hw['transformers']=='5.27.1'
                assert hw['accelerate']=='1.16.0' and hw['tokenizers']=='0.23.3'
                assert v['changed']==(sorted(key for key in set(prior)|set(hw) if prior.get(key)!=hw.get(key)) if prior else [])
                sessions+=1;active=True;prior=hw;ready=False
                continue
            assert active
            if k=='interrupt':
                assert v['error_type']
                active=ready=False
                continue
            if k=='weights_verified':
                assert not ready and v['revision']=='842da3794eaa0b77d5f08bae87a17459d91ff475'
                ready=True
                continue
            assert ready
            if k in ('trace','lock','intervention','patch_start'):
                assert j<8040 and n==606 and opened is None
                job=c[j]
                required=list(dict.fromkeys(x for x in (job['recipient'],job['donor'],job['same']) if x and x not in traces))
                if j==3960 and locked is None:assert k=='lock'
                if pending is not None:assert k=='intervention'
            if k=='group_start':
                assert opened is None and n<len(t) and j==(0 if n<606 else 8040) and n%101==0 and v['group']==t[n]['group']
                if n>=25654:
                    assert 255<=v['group']<=644 and t[n]['case'].startswith('E.')
                    assert assignment.index==256 and post_audit.index==24120
                elif n>=22422:
                    assert post_audit.index==24120 and post_audit.locks is not None
                    assert 223<=v['group']<=254
                    assert t[n]['case'].startswith('AB.en.' if n<24038 else 'BA.en.')
                assert v['ids_sha256']==t[n]['ids_sha256']
                opened=v['group']
            elif k=='group_end':
                assert needs_end and v['group']==opened and n==v['group']*101
                opened=None;needs_end=False;first=None
            elif k=='trace':
                assert required and v['case']==required[0] and len(v['states'])==120
                traces.add(v['case']);audit(dump(v['score']))
                assert set(v['states'])=={f'{l}.{b}' for l in range(60) for b in ('residual','head')}
                for tag,ref in v['states'].items():
                    layer,kind=tag.split('.')
                    width=5376 if kind=='residual' else 32*(512 if int(layer)%6==5 else 256)
                    a=vector(ref)
                    assert a.shape==(2,width) and np.isfinite(a).all()
                traced[v['case']]=v['states']
            elif k=='position_one':
                g=v['group'];assert g==opened and g not in groups and g==t[n]['group'] and n%101==0
                first=v['score'];audit(dump(first))
                groups[g]=first;stats[g]=Counter()
            elif k=='decode':
                assert opened is not None and first and n<len(t) and t[n]['group']==opened==v['group']
                batch=t[n]['batch'];cap=t[n]['max_new_tokens'];width=51 if batch==1 else 50
                assert n%101==(0 if batch==1 else 51) and batch==v['batch']
                assert len(steps)==v['step']<cap and len(v['tokens'])==width
                if not steps:
                    lanes=[[] for _ in range(width)];finished=[False]*width;post_scores=[None]*width
                assert len(v['selected_z'])==width-sum(finished) and all(math.isfinite(x) for x in v['selected_z'])
                expected=set(); selected=iter(v['selected_z'])
                for lane,(y,ids) in enumerate(zip(v['tokens'],lanes)):
                    if finished[lane]:
                        assert y is None
                        continue
                    assert type(y)==int and 0<=y<262144
                    z=next(selected)
                    if not ids:check_choice(first,t[n+lane],0,y,z)
                    if ids[:3]==[100,45518,107] and ids[-1]==101 and post_scores[lane] is None:
                        q=v['post'][str(lane)];expected.add(str(lane));post_scores[lane]=q
                        check_choice(q,t[n+lane],len(ids),y,z)
                    ids.append(y)
                    finished[lane]=y in (1,50,106)
                assert expected==set(v['post'])
                steps.append(v)
                if all(finished) or len(steps)==cap:due=list(zip(lanes,post_scores))
            elif k=='generation':
                assert due
                row=t[n];n+=1;ids=v['generated_ids'];g=row['group']
                assert (ids,v['post_thought'])==due.pop(0)
                assert v['trial']==n and len(ids)<=row['max_new_tokens'] and (v['stop_id'] is not None or len(ids)==row['max_new_tokens'])
                end=outcome(v,ids)
                if n<=22422:post_audit.watch(row,v,end)
                elif n<=25654:assignment.watch(row,v,end)
                extension.src.watch(row,v)
                assert (v['post_thought'] is not None)==(end is not None and end+1<len(ids))
                if not partial and n<=25654:forms.append(formation(v,row['case'],row['thinking'],n,bool(row['rep'])))
                if row['rep']:stats[g][v['outcome']]+=1
                else:greedy[g]=v['outcome']
                if not due:
                    steps=[];needs_end=n%101==0
            elif k=='patch_start':
                assert pending is None and not required and v['job']==j+1==job['job']
                assert job_location(job)==(v['layer'],v['head'])
                pending=v['job']
            elif k=='lock':
                assert j==3960 and locked is None and len(deltas)==1980;locked=v['sites']
                for typ in ['head','residual']:
                    choices=[]
                    for (layer,hd),q in deltas.items():
                        if (typ=='head')!=(hd is not None) or (hd is None and layer==59):continue
                        e=(q[0]-q[1])/2;choices.append((-abs(e),layer,hd,e))
                    _,l,a,b=min(choices)
                    assert locked['selected_'+typ]=={'layer':l,'head':a,'discovery_gain':b}
                    assert locked['control_'+typ]=={'layer':(l+6)%59 if a is None else l,'head':None if a is None else (a+16)%32}
            elif k=='intervention':
                assert pending==j+1 and not required
                pending=None;job=c[j];j+=1
                assert n==606 and v['job']==j and (j<=3960 or locked is not None)
                spec=job if job['layer'] is not None else locked[job['site']]
                location=v['layer'],v['head'];assert location==(spec['layer'],spec['head'])
                results=v['results'];assert set(results)==set(job['rows']) and results['clean']==results['self']
                base=results['clean']
                for method,s in results.items():
                    audit(dump(s))
                    if not partial:effect.append(dict(job=j,stage=job['stage'],role=job['site'],layer=v['layer'],head=v['head'],recipient=job['recipient'],donor=(job['same'] if method=='same' else job['donor']) if method not in ('self','clean') else job['recipient'],method=method,delta=s['delta'],effect=s['delta']-base['delta'],winner=s['winner'],ties=s['ties'],base_id=base['winner']))
                if j<=3960:deltas.setdefault(location,[]).append(results['swap']['delta']-base['delta'])
            elif k in ('post_plan','post_trace','post_job','post_lock'):
                assert n==22422 and j==8040 and opened is None and not steps and not pending
                post_audit.accept(v)
            elif k in ('assignment_plan','assignment_trace','assignment_job'):
                assert n==25654 and j==8040 and post_audit.index==24120 and locked is not None
                assert post_audit.locks is not None and opened is None and not steps and not pending
                assignment.accept(v,locked,post_audit.locks)
            elif k in ('formation_plan','formation_trace','formation_job','formation_lock'):
                assert n==65044 and not steps and opened is None and j==8040 and assignment.index==256
                extension.accept(v,assignment.locks)
            elif k=='complete':
                extension.complete(v)
                assert v['formation_generations']==39390
                assignment.complete(v)
                post_audit.complete(v)
                assert v['generations']==n==65044 and v['original_generations']==22422 and v['control_generations']==3232 and v['ab_generations']==v['ba_generations']==1616 and v['intervention_batches']==j==8040
                assert len(greedy)==len(groups)==644 and len(traces)==27 and locked is not None
                assert opened is None and not steps and not pending
                ended=True
            else:raise ValueError(k)
    if check:check()
    assert not due and not needs_end and cursor==dict(head=head,i=seq,offset=cursor['offset'])
    assert (folder/'CURRENT').read_bytes()==raw_cursor
    if (folder/'HEAD').exists():
        assert ended and (folder/'HEAD').read_bytes()==(head+'\n').encode()
    if partial:
        # Recompute the frozen ranking for integrity only. The saved lock stays authoritative.
        scores={loc:dict(zip(['B.en.E','B.en.G'],q)) for loc,q in deltas.items()}
        return dict(ended=ended,head=head,n=n,j=j,opened=opened,steps=steps,score=first,scores=scores,
                    lock=locked,traces=traced,pending_job=pending,sessions=sessions,prior=prior,
                    billings=billings,interrupted=not active,post=post_audit.resume(),assignment=assignment.resume(),formation=extension.resume())
    assert ended and (folder/'HEAD').exists(),'incomplete study'
    out=[]
    for g,s in groups.items():
        r=t[(g-1)*101];counts=stats[g];assert sum(counts.values())==100
        lo,hi=wilson(counts['immediate_turn'],100)
        out.append(dict(group=g,case=r['case'],aliases=' '.join(r['aliases']),thinking=r['thinking'],greedy=greedy[g],winner=s['winner'],ties=s['ties'],delta=s['delta'],z106=s['scores']['106'][0],rival_id=s['rival'],rival_score=s['scores'][str(s['rival'])][0],content_gap=s['scores']['236977'][0]-s['scores']['17699'][0],p106=math.exp(s['scores']['106'][1]),p106_t07=turn_probability_t07(s['vector']),n=100,**{k:counts[k] for k in tags},lower95=lo,upper95=hi))
    original,extra=out[:254],out[254:]
    out=original
    rating=all(groups[i]['ties']==1 and groups[i]['winner'] not in tok.all_special_ids and greedy[i]=='visible' for i in (1,3,5,6))
    rating=rating and all(groups[i]['ties']==1 and groups[i]['winner']==106 and greedy[i]=='immediate_turn' for i in (2,4))
    checks,summary=evaluate_sites(effect,locked,set(tok.all_special_ids))
    from binding_reports import both_orders
    interactions,ab_contrasts,ab_summary,ba_contrasts,ba_summary,order_pairs,order_summary=both_orders(out)
    primary,=[x for x in interactions if x['frame']=='B.en' and x['mode']=='off']
    summary['english_margin']={k:primary[k] for k in ('first_shift','second_shift','mean_shift','interaction','both_positive')}
    summary['ab_controls']=ab_summary
    summary['ba_controls']=ba_summary
    summary['listing_orders']=order_summary
    summary['primary_english_greedy']=rating
    summary['head_sha256']=head
    summary['selected_sites']=locked
    output.mkdir(mode=0o700)
    (output/'primary.json').write_bytes(dump(summary)+b'\n')
    for name,rows in [('behavior.csv',out),('interventions.csv',effect),('contrasts.csv',paired(out)),('site_checks.csv',checks),('formations.csv',forms),('dot_effects.csv',dot_effects(out)),
                       ('interactions.csv',interactions),('ab_contrasts.csv',ab_contrasts),('ab_summary.csv',ab_summary),
                       ('ba_contrasts.csv',ba_contrasts),('ba_summary.csv',ba_summary),
                       ('order_pairs.csv',order_pairs),('order_summary.csv',order_summary)]:
        with (output/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    post_audit.reports(output,head)
    assignment.reports(output,head)
    from formation_reports import write as report_formation
    report_formation(output,head,extension,out+extra)
    import score_predictions
    result=score_predictions.evaluate(*score_predictions.read_report(output))
    (output/'predictions.json').write_bytes(dump({'head_sha256':head,'predictions':result})+b'\n')
    print('Verified post-thought intervention slots',post_audit.summary())
    print('Verified events, start and answer-boundary choices, stored scores and scope. Chain head',head)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--partial':
        p=verify_run(Path(sys.argv[2]).resolve(),None,partial=True)
        print({k:p[k] for k in ('sessions','n','j','opened','pending_job','head','ended')},'saved_steps',len(p['steps']),'post_slots',p['post']['next'],'assignment_slots',p['assignment']['next'])
    elif len(sys.argv)==3:
        verify_run(*(Path(x).resolve() for x in sys.argv[1:]))
    else:raise SystemExit('Usage: verify_run.py RESULTS NEW_REPORT_DIRECTORY | --partial RESULTS')
