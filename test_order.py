"""Fixed numerical checks of listing-order reporting. No inference."""
from binding_reports import both_orders
from schedules import read
def check():
    groups=[x for n in ('schedule','ab_schedule','ba_schedule') for x in read(n+'.jsonl') if x["rep"]==0]
    bank={x["id"]:x for n in ('ab','ba') for x in read(n+'_messages.jsonl')}
    for kind in ("rule","index","label","position","word","listing","tie","reversal","rival"):
        data=[]
        for t in groups:
            k=t["case"]; v=0
            if k in bank:
                m=bank[k];ab=k.startswith("AB.")
                label=m["selector"];word=m["supplied"]
                first=m["assigned"]["A" if ab else "B"]
                first_matches=(label=="A")==(word==first)
                effect=int(not m["match"])
                if kind=="index": v=int(not first_matches)
                elif kind=="label":v=int(label=="A")
                elif kind=="position":v=int(first==word)
                elif kind=="word":v=int(word=="sun")
                elif kind=="listing":v=int(ab)
                elif kind in ("tie","reversal") and k=="BA.en.CS.B.condition":v=0 if kind=="tie" else -1
                else:v=effect
            data.append(dict(case=k,aliases=' '.join(t["aliases"]),thinking=t['thinking'],group=t["group"],
                     delta=v,z106=1 if kind=="rival" else v+1,rival_score=1-v if kind=="rival" else 1,
                     rival_id=0,p106=.5+v/8,p106_t07=.5+v/4,immediate_turn=50+20*v,greedy="visible"))
        frames,ab,sa,ba,sb,pairs,summ=both_orders(data)
        assert len(frames)==30 and len(pairs)==8
        for x in summ:
            assert x["all_eight_positive"] is (kind in ("rule","rival"))
            assert x["all_ab_positive_ba_negative"] is (kind=="index")
            if kind in ("rule","rival"):
                assert x["mean_shift"]==1 and x["ba_minus_ab_interaction"]==0 and x["rate_pp_mean_shift"]==20
                if kind=="rival":assert x["stop_mean_shift"]==0 and x["rival_mean_shift"]==-1
            elif kind=="index":
                assert x["ab_interaction"]==4 and x["ba_interaction"]==-4 and x["mean_shift"]==0
            elif kind in ("tie","reversal"):assert x["positive_count"]==7 and x["mean_shift"]>0
            else:assert x["mean_shift"]==0
    print("PASS | assignment, position shortcut, fixed label/word/position/order, tie, reversal and rival-only tests")
if __name__=="__main__":check()
