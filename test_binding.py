"""Algebra, sign, missingness and balance tests. No model, collector or sampling."""
from binding_reports import joint,first_position,post_position
from schedules import read
from collections import Counter
from itertools import product
import json
from pathlib import Path

def check():
    assert joint(2,5)==dict(first_shift=2,second_shift=5,mean_shift=3.5,interaction=7,both_positive=True)
    assert joint(3,-3)['interaction']==0 and not joint(4,0)['both_positive']
    assert joint(None,0)['both_positive'] is None and joint(-1,None)['mean_shift'] is None
    def row(t,v):
        return dict(case=t["case"],group=t["group"],aliases=' '.join(t['aliases']),thinking=t["thinking"],
                    delta=v,z106=v+5,rival_score=5,rival_id=23,p106=.06,p106_t07=.02,immediate_turn=0,greedy="visible")
    msg={m['id']:m for m in read("ab_messages.jsonl")}
    core=[row(t,{'B.en.E':-9,'B.en.G':-7,'B.en.H':-12,'B.en.F':-7}.get(t['case'],-5))
          for t in read('schedule.jsonl') if t['rep']==0]
    add=[t for t in read('ab_schedule.jsonl') if t['rep']==0]
    for f in [lambda m:int(not m['match']),lambda m:int(m['selector']=='B'),lambda m:int(m['mapping']=='CS'),
              lambda m:int(m['supplied']=='sun'),lambda m:int(m['selector']=='A' and m['supplied']=='sun'),
              lambda m:int(m['selector']=='A' and m['mapping']=='SC'),
              lambda m:int(m['supplied']=='sun' and m['mapping']=='CS')]:
        extra=[row(t,f(msg[t['case']])) for t in add]
        rows,ab,summ=first_position(core+extra)
        assert rows[0]['frame']=='B.en' and rows[0]['interaction']==7 and rows[0]['mean_shift']==3.5
        for t in summ:
            observed=all(q['margin_shift']==1 for q in ab)
            assert t['three_way_interaction']==(4 if observed else 0)
            assert t['all_four_positive']==observed
            assert t['mean_shift']==int(observed)
            assert t['rate_pp_three_way_interaction']==0 and not t['rate_pp_all_four_positive']
    assigned=[row(t,0 if msg[t['case']]['match'] else v) for t in add
              for v in [{('CS','condition'):1,('CS','sun'):2,('SC','condition'):3,('SC','sun'):5}[(msg[t['case']]['mapping'],msg[t['case']]['supplied'])]]]
    _,checks,summ=first_position(core+assigned)
    assert all(r['all_four_positive'] and r['CS_raw_interaction']==3 and r['SC_raw_interaction']==-8 and
               r['three_way_interaction']==11 and r['mean_shift']==2.75 for r in summ)
    for x in assigned:
        x.update(rival_score=20-x['delta'],z106=20)
    _,_,summ=first_position(core+assigned)
    assert all(r['stop_three_way_interaction']==0 and r['rival_three_way_interaction']==-11 for r in summ)
    scenarios=[]
    for frame,arm in product(['B.en','B.es','B.ru','B.zh','B.ja','D.en'],['natural','fixed_match','fixed_mismatch']):
        for i,k in enumerate(('key','lock') if frame=='D.en' else ('condition','sun')):
            scenarios.append(dict(frame=frame,arm=arm,input=k,rule_contrast=i+2))
    scenarios[1]['rule_contrast']=None
    q=post_position(scenarios)
    assert q[0]['interaction'] is None and not q[0]['complete']
    assert all(r['mean_shift']==2.5 and r['interaction']==5 for r in q[1:])
    print('PASS | sign, mean, difference of differences, reversed assignment, all 4 contrasts, 6 lower-order controls, rival-only change, missing histories')
if __name__=='__main__':check()
