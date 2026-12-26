"""Signed score transfer, controls and winner changes for the held-out assignments."""
import csv
import json

def classify(j,site,comparison,lock,special,capture,donor):
    rows=site.get('results',{})
    ref=comparison.get('results',{})
    result=dict(effect=None,aligned=None,expected_sign=None,threshold=None,
                controlled=None,aligned_flip=None,stable=None,controlled_reversal=None)
    if not rows:
        return result
    clean,swap=rows['clean'],rows['swap']
    effect=swap['delta']-clean['delta']
    aligned=effect if j['match'] else -effect
    def unique(v,stop):
        return v['ties']==1 and (v['winner']==106 if stop else v['winner'] not in special)
    flip=unique(clean,not j['match']) and unique(swap,j['match'])
    stable=(clean['winner']==capture['winner'] and capture['ties']==clean['ties']==1)
    signed=aligned*lock['discovery_gain']>0
    result.update(effect=effect,aligned=aligned,expected_sign=signed,aligned_flip=flip,stable=stable)
    if 'same' in rows and ref:
        bound=max([abs(rows[m]['delta']-clean['delta']) for m in ('same','norm','previous')]+
                  [abs(ref['swap']['delta']-ref['clean']['delta'])])
        passed=signed and abs(effect)>bound
        result.update(threshold=bound,controlled=passed,
                      controlled_reversal=passed and stable and flip and unique(donor,j['match']))
    return result

def write(folder,head,audit):
    rows,checks,arms=[],[],{}
    by={(j['arm'],j['recipient'],j['role']):v for j,v in audit.results}
    for j,v in audit.results:
        fields={k:j[k] for k in ('slot','arm','listing','mapping','user','selector','match','recipient','donor','role')}
        fields.update(layer=v.get('layer'),head=v.get('head'),anchor=j['anchor'],
                      missing=' '.join(v['missing']),unranked=v['unranked'])
        for method in j['rows']:
            key=j['inputs']['same' if method=='same' else 'recipient' if method in ('clean','self') else 'donor']
            source=key.split('@')[1]
            r=v.get('results',{}).get(method)
            sig=(audit.sources.get(source) or {})
            rows.append(dict(**fields,method=method,context=key,source_trial=sig.get('trial'),
                        history_sha256=sig.get('sha256'),status='observed' if r else 'unavailable',
                        winner=r['winner'] if r else None,ties=r['ties'] if r else None,
                        delta=r['delta'] if r else None,z106=r['scores']['106'][0] if r else None,
                        rival=r['rival'] if r else None,
                        z_rival=r['scores'][str(r['rival'])][0] if r else None,
                        vector_sha256=r['vector']['sha256'] if r else None,
                        effect=r['delta']-v['results']['clean']['delta'] if r else None))
        if j['role'].startswith('selected_'):
            control=j['role'].replace('selected_','control_')
            arm=j['arm']
            q=classify(j,v,by[arm,j['recipient'],control],(audit.locks[arm] or {}).get(j['role']),
                       audit.special,audit.clean.get(j['inputs']['recipient']),audit.clean.get(j['inputs']['donor']))
            checks.append(dict(**fields,**q))
            arms.setdefault(arm,{}).setdefault(j['role'],[]).append(checks[-1])
    assert len(rows)==1536 and len(checks)==128
    for arm,roles in arms.items():
        for role,items in roles.items():
            groups={}
            for name in ('AB','BA','both'):
                block=[r for r in items if name=='both' or r['listing']==name]
                assert len(block)==(16 if name=='both' else 8)
                group={'directions':len(block)}
                for key in ('controlled','aligned_flip','controlled_reversal'):
                    eligible=[r[key] for r in block if r[key] is not None]
                    group[key]=dict(passed=sum(eligible),scored=len(eligible),
                                    all=all(eligible) if len(eligible)==len(block) else None)
                groups[name]=group
            roles[role]=groups
    for name,table in [('assignment_interventions.csv',rows),('assignment_checks.csv',checks)]:
        with (folder/name).open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    report=dict(head_sha256=head,**audit.summary(),locks=audit.locks,counts=audit.counts,
                sources=audit.sources,by_arm=arms,observed_rows=sum(r['status']=='observed' for r in rows))
    assert report['observed_rows']==6*audit.done-audit.partial_controls
    with (folder/'assignment_summary.json').open('x') as f:
        json.dump(report,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
