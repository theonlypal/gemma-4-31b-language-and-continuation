"""Reproducible formation, termination and reciprocal transfer estimates."""
import csv,json
from collections import Counter,defaultdict
from itertools import chain
from formation_design import PROBES,TARGET,LANG,WORD,ID,label
from schedules import encode

def table(folder,name,rows):
    it=iter(rows)
    first=next(it)
    with (folder/(name+'.csv')).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(first))
        w.writeheader()
        for row in chain([first],it):
            assert row.keys()==first.keys()
            w.writerow(row)

def ratio(x,n):return x/n if n else None
def mean(z):return ratio(sum(z),len(z))
def fields(q):
    return {'z_'+str(i):float(s) if s is not None else None for i,s in zip(PROBES,q)}
def info(m):
    return dict(winner=m.get('winner'),ties=m.get('ties'),rival=m.get('rival'),
                margin=m.get('margin'),gap=m.get('gap'),**fields(m.get('targets',[None]*len(PROBES))))
def behavior_rows(p,behavior):
    data=defaultdict(list)
    for x in p.sample:data[x['case'],x['mode']].append(x)
    assert len(data)==400
    rows={}
    for b in behavior:
        k=b['case'],b['thinking']
        if k not in data:continue
        a=data[k]
        assert [x['rep'] for x in a]==list(range(101))
        x=a[0]
        row={f:x[f] for f in ['case','language','identity','required','supplied','match','mode']}
        row.update(group=b['group'],trial=x['trial'],start_winner=b['winner'],start_margin=b['delta'],
                   greedy_result=x['outcome'],greedy_hex=x['answer_hex'],sample_n=100)
        row['positive_bytes']=n=sum(q['nbytes']>0 for q in a[1:])
        for t in ['immediate_turn','limit','document_end','tool_boundary','ambiguous_control',
                  'post_thought_turn','empty_decoded_payload','whitespace','visible']:
            row[t]=sum(q['outcome']==t for q in a[1:])
        for f in ['sheen','shin','kaf','lam','exact_t1','exact_t0','exact_sin','exact_lam','any_sheen']:
            count=sum(q[f] for q in a[1:])
            row[f]=count
            row[f+'_rate']=count/100
            row[f+'_given_positive']=ratio(count,n)
        rows[k]=row
    assert len(rows)==400
    for row in rows.values():
        a,b=[rows[label(row['language'],row['identity'],row['supplied'],m),row['mode']] for m in (True,False)]
        for f in ['start_margin','immediate_turn','post_thought_turn','sheen_rate','sheen_given_positive','exact_t1_rate']:
            x,y=a[f],b[f]
            row['mismatch_minus_match_'+f]=None if x is None or y is None else y-x
    return list(rows.values()),rows

def layers(a):
    for h,(lens,m,v) in a.measurements.items():
        for i,z in enumerate(a.vector(lens)):
            yield dict(prefix_sha256=h,depth=i,probe_sha256=lens['sha256'],final_sha256=v['sha256'],
                       projected_gap=float(z[0]-z[1]),**fields(z))
def paths(a):
    for x in a.src.path:
        h=x['prefix_sha256']
        lens,m,v=a.measurements[h]
        t=x['target']
        value=m['targets'][PROBES.index(t)] if t in PROBES else float(a.vector(v)[t])
        yield dict(**x,probe_sha256=lens['sha256'],replay_sha256=v['sha256'],target_logit=value,**info(m))

def interventions(a):
    for j,loc,q in a.results:
        x=a.src.inputs[j['slot']] or {}
        prefix=a.src.hist.get(j['anchor'])
        for tag in j['rows']:
            m=q.get(tag,{})
            yield dict(slot=j['slot'],task=j['task'],mode=j['mode'],language=j['language'],
                       history_trial=prefix[0] if prefix else None,step=j['step'],target=j['target'],
                       recipient=j['recipient'],donor=j['donor'],site_bank=j['bank'],role=j['role'],
                       layer=(loc or {}).get('layer'),head=(loc or {}).get('head'),method=tag,
                       recipient_sha256=x.get('recipient'),donor_sha256=x.get('donor'),same_sha256=x.get('same'),
                       status='observed' if q else ('history_unavailable' if not x else 'site_unavailable'),
                       vector_sha256=m.get('sha256'),**info(m))

def sites(a):
    for start in range(0,39600,3960):
        for k in range(start,start+1980):
            j,loc,x=a.results[k]
            m,_,y=a.results[k+1980]
            assert m['recipient']==j['donor'] and m['donor']==j['recipient'] and bool(x)==bool(y)
            def diff(q,f):return q['swap'][f]-q['clean'][f] if q else None
            left,right=diff(x,'gap'),diff(y,'gap')
            yield dict(task=j['task'],language=j['language'],mode=j['mode'],layer=j['layer'],head=j['head'],
                       slot_to_shin=j['slot'],slot_to_lamed=m['slot'],observed=bool(x),change_to_shin=left,
                       change_to_lamed=right,gain=(right-left)/2 if x else None,
                       turn_to_shin=diff(x,'margin'),turn_to_lamed=diff(y,'margin'))

def evaluate(a,j,loc,q,other):
    task=j['task']
    r,d=j['recipient'],j['donor']
    def ident(k):return a.src.alphabet[k]['identity']
    # Positive signs orient the transfer toward the expected donor outcome.
    if task=='shrt':sgn=1 if d[-1] in ('G','F') else -1
    elif task=='rule':sgn=-1 if a.src.alphabet[d]['match'] else 1
    else:sgn=1 if ident(d)=='shin' or (ident(d)=='bare' and ident(r)=='lamed') else -1
    metric='margin' if task in ('rule','shrt') else ('target' if task=='path' else 'gap')
    def value(z):
        if metric=='target':return z['targets'][PROBES.index(j['target'])]
        return z[metric]
    def change(row,k):return value(row[k])-value(row['clean']) if row else None
    def sign(x):return None if x is None else x*sgn
    out=dict(slot=j['slot'],task=task,mode=j['mode'],language=j['language'],bank=j['bank'],
             role=j['role'],layer=(loc or {}).get('layer'),head=(loc or {}).get('head'),
             recipient=r,donor=d,step=j['step'],target=j['target'],metric=metric,direction=sgn,
             observed=bool(q),signed_change=sign(change(q,'swap')),control_site=change(other,'swap'),
             same=change(q,'same'),norm=change(q,'norm'),previous=change(q,'previous'),
             turn_change=None,margin_change=None,gap_change=None,stable=None,controlled=None,
             flip=None,controlled_flip=None,reciprocal_slot=None,reciprocal_controlled=None,reciprocal_flip=None)
    if not q or not other:return out
    b,s=q['clean'],q['swap']
    ref=a.measurements[a.src.inputs[j['slot']]['recipient']][1]
    unique=b['ties']==s['ties']==1
    stable=ref['winner']==b['winner'] and ref['ties']==1
    motion=s['turn']-b['turn']
    good=stable and unique and out['signed_change']>max(abs(out[k]) for k in ('control_site','same','norm','previous'))
    def text(z):return z not in a.special
    if metric=='gap':
        valid=text(b['winner']) and text(s['winner'])
        good=good and valid
        target=236977
    elif metric=='margin':
        valid=sgn*motion>0 and text(b['winner'] if sgn>0 else s['winner'])
        good=good and valid
        target=106
    else:
        target=j['target']
        valid=True
    flip=unique and valid and (b['winner']==target)==(sgn<0) and (s['winner']==target)==(sgn>0)
    out.update(turn_change=motion,margin_change=s['margin']-b['margin'],gap_change=s['gap']-b['gap'],
               stable=stable,controlled=good,flip=flip,controlled_flip=good and flip)
    return out
def checks(a):
    bank={}
    for i in range(39600,47120,2):
        j,loc,q=a.results[i];m,_,ctrl=a.results[i+1]
        assert j['role'].startswith('selected_') and m['role']==j['role'].replace('selected','control')
        k=(j['task'],j['mode'],j['language'],j['bank'],j['role'],j['step'],j['recipient'],j['donor'])
        assert k not in bank
        bank[k]=evaluate(a,j,loc,q,ctrl)
    for k,q in bank.items():
        b=bank[k[:-2]+(k[-1],k[-2])]
        q['reciprocal_slot']=b['slot']
        if q['observed'] and b['observed']:
            q['reciprocal_controlled']=q['controlled'] and b['controlled']
            q['reciprocal_flip']=q['controlled_flip'] and b['controlled_flip']
    return list(bank.values())


def bridge(a,checks):
    # Match the two site banks on the identical language, mode and supplied word.
    tests={(q['task'],q['mode'],q['bank'],q['role'],q['recipient'],q['donor']):q
           for q in checks if q['task'] in ('identity','rule')}
    out=[]
    for lang in LANG[1:]:
        for mode in ['off','post']:
            for word in WORD:
                bare,lamed,shin=[label(lang,i,word) for i in ('bare','lamed','shin')]
                for role in ('selected_residual','selected_head'):
                    x=tests['identity',mode,'stop',role,bare,lamed]
                    y=tests['rule',mode,'form',role,shin,label(lang,'shin',word,False)]
                    available=all(q['reciprocal_flip'] is not None for q in (x,y))
                    both=same=None
                    if available:
                        both=x['reciprocal_flip'] and y['reciprocal_flip']
                        same=(x['layer'],x['head'])==(y['layer'],y['head'])
                    out.append(dict(language=lang,word=word,mode=mode,role=role,
                                    stop_to_form=[x['slot'],x['reciprocal_slot']],
                                    form_to_stop=[y['slot'],y['reciprocal_slot']],
                                    available=available,both=both,same_location=same,
                                    shared_transfer=(both and same) if available else None))
    assert len(out)==64
    return dict(pairs=out,planned=len(out),available=sum(q['available'] for q in out),
                positive=sum(q['both'] is True for q in out),
                shared=sum(q['shared_transfer'] is True for q in out))

def summarize(a,rows,checks):
    data={}
    for mode in ['off','on']:
        for x,y in [('shin','lamed'),('bare','lamed')]:
            def paired():
                for lang in LANG:
                    for w in WORD:
                        if (lang,w)==('en','book'):continue
                        yield [rows[label(lang,t,w),mode] for t in (x,y)]
            result={}
            for f in ('sheen_rate','sheen_given_positive','lam_rate','exact_t1_rate','exact_t0_rate'):
                diffs=[u[f]-v[f] for u,v in paired() if u[f] is not None and v[f] is not None]
                result[f]=dict(observed=len(diffs),planned=19,mean_difference=mean(diffs),
                               positive=sum(v>0 for v in diffs),negative=sum(v<0 for v in diffs))
            data[mode+'_'+x+'_vs_'+y]=result
    stats=defaultdict(Counter)
    for q in checks:
        if q['slot']>q['reciprocal_slot']:continue
        key='.'.join(q[f] for f in ('task','bank','role','mode'))
        c=stats[key]
        c['planned']+=1
        c['available']+=int(q['reciprocal_controlled'] is not None)
        c['both_controlled']+=int(bool(q['reciprocal_controlled']))
        c['both_winner_flips']+=int(bool(q['reciprocal_flip']))
    return dict(held_out=data,reciprocal_counts=stats,cross_transfer=bridge(a,checks))

def write(folder,head,a,behavior):
    p=a.src
    groups,index=behavior_rows(p,behavior)
    selected=checks(a)
    table(folder,'e_trials_observed',p.sample)
    table(folder,'e_behavior',groups)
    table(folder,'formation_layers',layers(a))
    table(folder,'formation_paths',paths(a))
    table(folder,'formation_interventions',interventions(a))
    table(folder,'formation_checks',selected)
    table(folder,'formation_sites',sites(a))
    out=dict(head_sha256=head,**p.summary_counts(a.index,a.done,len(a.traces)),
             observed_rows=sum(len(q) for j,loc,q in a.results),planned_rows=163920,
             formation_lock=a.lock,plan=p.summary,n_natural_path_positions=len(p.path),
             **summarize(a,index,selected))
    (folder/'formation_summary.json').write_bytes(encode(out)+b'\n')
