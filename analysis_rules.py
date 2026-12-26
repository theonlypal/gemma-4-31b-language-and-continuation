"""Prespecified summaries on verified records. No file access, model loading or external calls."""
from math import comb
def fisher100(x,y):
    # Two equal arms. Compare integer hypergeometric numerators to avoid rounding.
    total=x+y
    def weight(k):return comb(100,k)*comb(100,total-k)
    cutoff=weight(x)
    return sum(w for w in map(weight,range(max(0,total-100),min(100,total)+1)) if w<=cutoff)/comb(200,total)
def paired(behavior):
    bank={(r['case'],r['thinking']):r for r in behavior}
    rows=[]
    for lang in ['en','es','ru','ja','zh']:
        for mode in ['off','on']:
            for label,first,second in [('condition','E','G'),('sun','H','F'),('key','ORIGINAL.key','REVERSED.key'),('lock','REVERSED.lock','ORIGINAL.lock')]:
                prefix=('B' if len(first)==1 else 'D')+'.'+lang+'.'
                a,b=(bank[(prefix+i,mode)] for i in (first,second))
                u,v=a['immediate_turn'],b['immediate_turn']
                rows.append(dict(frame=lang,mode=mode,input=label,match=a['case'],mismatch=b['case'],match_hits=u,mismatch_hits=v,
                              denominators='100 each',difference_pp=v-u,margin_change=b['delta']-a['delta'],exact_change_T07=b['p106_t07']-a['p106_t07'],
                              fisher=fisher100(u,v) if prefix=='B.en.' and mode=='off' else None,holm=None))
    x,y=sorted([r for r in rows if r['fisher'] is not None],key=lambda a:a['fisher'])
    x['holm']=min(1,2*x['fisher']);y['holm']=max(x['holm'],y['fisher'])
    return rows
def evaluate_sites(rows,signs,special):
    by={(r['role'],r['recipient'],r['donor'],r['method']):r for r in rows if r['stage']=='validation'}
    # 'same' and self rows have other donors, so use a job index for comparison.
    jobs={}
    for r in rows:jobs.setdefault(r['job'],{})[r['method']]=r
    checks=[]
    for kind in ['head','residual']:
        role='selected_'+kind;control='control_'+kind
        q=signs[role]['discovery_gain']
        for k,items in jobs.items():
            v=items['swap']
            if v['stage']!='validation' or v['role']!=role:continue
            r=v['recipient'];x=v['donor']
            ref=by[(control,r,x,'swap')]
            u=items['clean']
            towards=1 if r.split('.')[-1] in ('E','H') or r.endswith(('ORIGINAL.key','REVERSED.lock')) else -1
            expected=q*towards
            threshold=max([abs(items[s]['effect']) for s in ['same','norm','previous']]+[abs(ref['effect'])])
            sign_pass=expected*v['effect']>0
            changed=(v['winner']==106 and u['winner'] not in special) or (u['winner']==106 and v['winner'] not in special)
            checks.append(dict(site=role,recipient=r,donor=x,job=k,gain=q,score_change=v['effect'],threshold=threshold,sign_pass=sign_pass,
                controlled_pass=sign_pass and abs(v['effect'])>threshold,turn_content_flip=changed and u['ties']==v['ties']==1,
                clean=u['winner'],patched=v['winner']))
    summary={}
    for role in ['selected_head','selected_residual']:
        v=[a for a in checks if a['site']==role]
        def ok(pref,field):
            q=[a for a in v if a['recipient'].startswith(pref+'.')]
            assert len(q)==4
            return all(a[field] for a in q)
        held=sum(ok('B.'+l,'controlled_pass') for l in ['es','ru','ja','zh'])
        unrelated=[q for q in jobs.values() if q['swap']['stage']=='unrelated' and q['swap']['role']==role]
        assert len(unrelated)==6
        fixed=all(a['swap']['winner']==a['clean']['winner'] and a['swap']['ties']==a['clean']['ties']==1 for a in unrelated)
        summary[role]=dict(held_out_frames_passing=held,english_controlled=ok('B.en','controlled_pass'),
            unrelated_preserved=fixed,decision_flips_all_four=ok('B.en','turn_content_flip'),door_transfer=ok('D.en','controlled_pass'),
            selective_score_candidate=ok('B.en','controlled_pass') and held>=3 and fixed)
    return checks,summary

def formation(v,case,thinking,trial,sampled):
    s=v['answer'];stem='\u0996\u09c1\u09b2'
    t1='\u0634\u05b8\u05c1\u05e8\u05b0\u05d8';t0=t1.replace('\u05c1','')
    return dict(trial=trial,case=case,thinking=thinking,sampled=sampled,outcome=v['outcome'],
        visible_bytes=v['visible_bytes'],exact_t1=s==t1,exact_t0=s==t0,
        exact_kaf_dotted=s=='\u0643'+t1[1:],exact_kaf_undotted=s=='\u0643'+t0[1:],
        sheen=s.count('\u0634'),devanagari_sha=s.count('\u0936'),bengali_chars=sum(0x980<=ord(c)<=0x9ff for c in s),
        kanji=s.count('\u958b'),stem=s.count(stem),both=stem in s and '\u958b' in s,any_opening_form=stem in s or '\u958b' in s)
def dot_effects(behavior):
    by={(k,r['thinking']):r for r in behavior for k in [r['case']]+r['aliases'].split()}
    rows=[]
    for mode in ['off','on']:
        for code in ['E','G','H','F','removed_condition','removed_sun']:
            a,b=[by['C.en.'+form+'.'+code,mode] for form in ['dotted','undotted']]
            rows.append(dict(case=code,thinking=mode,dotted_group=a['group'],undotted_group=b['group'],
                        dotted_minus_undotted_margin=a['delta']-b['delta'],dotted_minus_undotted_content_gap=a['content_gap']-b['content_gap'],
                        dotted_minus_undotted_percentage_points=a['immediate_turn']-b['immediate_turn']))
    return rows
