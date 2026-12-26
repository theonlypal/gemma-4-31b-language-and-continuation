"""Directional effects and signed interactions from verified scores. One row per fixed contrast."""
from math import fsum,isclose
from itertools import product
from collections import defaultdict

def joint(d1,d2):
    """d1 and d2 are oriented mismatch minus match. The physical rule order reverses."""
    complete=d1 is not None and d2 is not None
    interaction=fsum([d1,d2]) if complete else None
    return dict(first_shift=d1,second_shift=d2,
                mean_shift=interaction/2 if complete else None,
                interaction=interaction,both_positive=min(d1,d2)>0 if complete else None)

def first_position(behavior,listing='AB'):
    assert listing in ('AB','BA')
    bank={(key,r['thinking']):r for r in behavior for key in [r['case']]+r['aliases'].split()}
    assert len(bank)==246
    interactions=[]; controls=[]; aggregate=[]
    for mode in ('off','on'):
        def cells(prefix,a,b):
            return bank[prefix+'.'+a,mode],bank[prefix+'.'+b,mode]
        def compare(prefix,one,two):
            # In this order x, y, z, w are match-1, mismatch-1, match-2, mismatch-2.
            (x,y),(z,w)=cells(prefix,*one),cells(prefix,*two)
            row=dict(frame=prefix,mode=mode,match_1=x['case'],mismatch_1=y['case'],
                     match_2=z['case'],mismatch_2=w['case'])
            for key,tag in [('delta',''),('z106','stop_'),('rival_score','rival_'),
                            ('p106','p106_'),('p106_t07','p106_t07_'),('immediate_turn','rate_pp_')]:
                effects=joint(y[key]-x[key],w[key]-z[key])
                row.update({tag+k:v for k,v in effects.items()})
            assert isclose(row['interaction'],row['stop_interaction']-row['rival_interaction'],abs_tol=1.e-10)
            interactions.append(row)
            return row
        for lang in ['en','es','ru','ja','zh']:
            compare('B.'+lang,('E','G'),('H','F'))
            compare('D.'+lang,('ORIGINAL.key','REVERSED.key'),('REVERSED.lock','ORIGINAL.lock'))
        compare('C.en.undotted',('E','G'),('H','F'))
        blocks={}
        for mapping in ('CS','SC'):
            frame=listing+'.en.'+mapping
            directions=[]
            for word in ['condition','sun']:
                a,b=cells(frame,'A.'+word,'B.'+word)
                match_a=(mapping=='CS')==(word=='condition')
                x,y=(a,b) if match_a else (b,a)
                directions.append((('A' if match_a else 'B')+'.'+word,('B' if match_a else 'A')+'.'+word))
                controls.append(dict(mode=mode,mapping=mapping,input=word,match=x['case'],mismatch=y['case'],
                    match_group=x['group'],mismatch_group=y['group'],match_greedy=x['greedy'],mismatch_greedy=y['greedy'],
                    match_margin=x['delta'],mismatch_margin=y['delta'],margin_shift=y['delta']-x['delta'],
                    raw_B_minus_A=b['delta']-a['delta'],match_stop=x['z106'],mismatch_stop=y['z106'],
                    match_rival_id=x['rival_id'],mismatch_rival_id=y['rival_id'],
                    match_rival_score=x['rival_score'],mismatch_rival_score=y['rival_score'],
                    match_hits=x['immediate_turn'],mismatch_hits=y['immediate_turn'],samples_per_cell=100,
                    difference_pp=y['immediate_turn']-x['immediate_turn'],
                    match_p106_t07=x['p106_t07'],mismatch_p106_t07=y['p106_t07']))
            blocks[mapping]=compare(frame,*directions)
        # R_mapping = (B - A) at condition minus (B - A) at sun.
        # CS assigns A to condition, SC assigns B to condition.
        summary={'mode':mode}
        for tag in ['','stop_','rival_','p106_','p106_t07_','rate_pp_']:
            cs=blocks['CS'][tag+'interaction'];sc=-blocks['SC'][tag+'interaction']
            total=cs-sc
            summary.update({tag+'CS_raw_interaction':cs,tag+'SC_raw_interaction':sc,
                    tag+'three_way_interaction':total,tag+'mean_shift':total/4,
                    tag+'all_four_positive':all(r[tag+'both_positive'] for r in blocks.values())})
        aggregate.append(summary)
    assert (len(interactions),len(controls),len(aggregate))==(26,8,2)
    return interactions,controls,aggregate

def post_position(contrasts):
    pairs=defaultdict(dict)
    for r in contrasts:
        key=r['frame'],r['arm']
        assert r['input'] not in pairs[key]
        pairs[key][r['input']]=r
    output=[]
    for (frame,arm),pair in pairs.items():
        x,y=('key','lock') if frame=='D.en' else ('condition','sun')
        a,b=pair[x],pair[y]
        assert set(pair)=={x,y}
        effects=joint(a['rule_contrast'],b['rule_contrast'])
        output.append(dict(frame=frame,arm=arm,input_1=x,input_2=y,
                    complete=effects['interaction'] is not None,**effects))
    assert len(output)==18
    return output


def both_orders(behavior):
    """Compare the very same assignment, selector and input under both definition orders."""
    assert len(behavior)==254
    frames,ab,sa=first_position([r for r in behavior if not r["case"].startswith("BA.")])
    rev,ba,sb=first_position([r for r in behavior if not r["case"].startswith("AB.")],"BA")
    assert [r for r in frames if not r["frame"].startswith("AB.")] == [r for r in rev if not r["frame"].startswith("BA.")]
    frames += [r for r in rev if r["frame"].startswith("BA.")]
    by={(r["case"],r["thinking"]):r for r in behavior}
    pairs=[]; summary=[]
    measures=[("delta",""),("z106","stop_"),("rival_score","rival_"),
              ("p106","p106_"),("p106_t07","p106_t07_"),("immediate_turn","rate_pp_")]
    for a,b in zip(ab,ba,strict=True):
        row={k:a[k] for k in ["mode","mapping","input"]}
        assert all(row[k]==b[k] for k in row)
        assert all(a[k][2:]==b[k][2:] for k in ("match","mismatch"))
        for label,r in [("ab",a),("ba",b)]:
            for k in ("match","mismatch","match_group","mismatch_group","match_greedy","mismatch_greedy"):
                row[label+"_"+k]=r[k]
        def value(x,k,field):return by[x[k],x["mode"]][field]
        for field,tag in measures:
            ma,ua,mb,ub=[value(order,kind,field) for order in (a,b) for kind in ("match","mismatch")]
            da,db=ua-ma,ub-mb
            row.update({tag+"ab_shift":da,tag+"ba_shift":db,tag+"both_positive":da>0 and db>0,
                        tag+"mean_shift":fsum([da,db])/2,tag+"ba_minus_ab_shift":db-da,
                        tag+"match_order_change":mb-ma,tag+"mismatch_order_change":ub-ua})
        pairs.append(row)
    for a,b in zip(sa,sb,strict=True):
        assert a["mode"]==b["mode"]
        result={"mode":a["mode"]}
        subset=[r for r in pairs if r["mode"]==a["mode"]]
        assert len(subset)==4
        for field,tag in measures:
            t,u=a[tag+"three_way_interaction"],b[tag+"three_way_interaction"]
            shifts=[r[tag+order+"_shift"] for r in subset for order in ("ab","ba")]
            assert len(shifts)==8 and isclose(fsum(shifts),t+u,abs_tol=1.e-10)
            result.update({tag+"ab_interaction":t,tag+"ba_interaction":u,
                tag+"ba_minus_ab_interaction":u-t,tag+"mean_shift":fsum(shifts)/8,
                tag+"positive_count":sum(s>0 for s in shifts),tag+"all_eight_positive":min(shifts)>0,
                tag+"all_ab_positive_ba_negative":all(r[tag+"ab_shift"]>0 and r[tag+"ba_shift"]<0 for r in subset)})
        summary.append(result)
    assert (len(frames),len(pairs),len(summary))==(30,8,2)
    return frames,ab,sa,ba,sb,pairs,summary
