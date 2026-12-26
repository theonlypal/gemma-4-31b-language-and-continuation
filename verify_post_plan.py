"""Check both language directions, source ownership, all shams and scheduled locations independently."""
from pathlib import Path
import json,csv,re
from collections import Counter
ROOT=Path(__file__).resolve().parent

def check_plan(original, lookup, model, meta):
    from score_predictions import FORECAST
    predictions=(True,True,True,False,False,True,False,True,True)
    assert FORECAST==predictions and list(FORECAST)==meta['predictions']
    assert re.findall(r'^\| (\d) \| \*\*(YES|NO)\*\*', (ROOT/'AUTHOR_PREDICTIONS.md').read_text(), re.M)==[
        (str(i),'YES' if x else 'NO') for i,x in enumerate(FORECAST,1)]
    arms=['natural','fixed_match','fixed_mismatch']
    plan=meta['post']
    assert plan['streams']==arms and plan['lock_after_slot']==11880
    assert plan['slots']==24120 and plan['scheduled_rows']==73224
    assert plan['eligibility']=='first nonempty valid completed thought in original trial order with a following decision'
    keys=set();sources=set();slots=0;nrows=0
    spans=((0,3960),(3960,7920),(7920,8016),(8016,8040))
    with (ROOT/'post_schedule.jsonl').open('rb') as j, (ROOT/'post_schedule.csv').open(newline='') as f:
        reader=csv.reader(f)
        assert next(reader)=='slot arm stage source_job recipient donor same location layer head rows'.split()
        for start,end in spans:
            for a in arms:
                for template in original[start:end]:
                    row=json.loads(next(j));slots+=1
                    assert row.pop('slot')==slots and row.pop('arm')==a
                    own=row.pop('anchor')
                    x=row.pop('inputs')
                    assert row==template
                    r,d,s=(template[k] for k in ('recipient','donor','same'))
                    assert set(x)=={'recipient','donor','same'}
                    if a=='natural':expected=None
                    elif r.startswith('A.'):expected=r
                    else:
                        match=r.split('.')[-1] in ('E','H') if r.startswith('B.') else r in ('D.en.ORIGINAL.key','D.en.REVERSED.lock')
                        expected=r if (a=='fixed_match')==match else d
                        left,right=(lookup[model,True,k] for k in (r,d))
                        assert left['tokens_by_role']['user']['ids']==right['tokens_by_role']['user']['ids']
                        assert len(left['input_ids'])==len(right['input_ids'])
                    assert own==expected
                    for label,case in [('recipient',r),('donor',d),('same',s)]:
                        if case is None:assert x[label] is None;continue
                        source=expected or case
                        assert x[label]==case+'@'+source
                        assert (model,True,case) in lookup and (model,True,source) in lookup
                        assert len(lookup[model,True,case]['input_ids'])+511<=586
                        keys.add(x[label]);sources.add(source)
                    nrows+=len(row['rows'])
                    line=[slots,a,template['stage'],template['job'],x['recipient'],x['donor'],x['same'],
                          template['site'],template['layer'],template['head'],' '.join(template['rows'])]
                    assert next(reader)==['' if y is None else str(y) for y in line]
        assert not j.read() and next(reader,None) is None
    assert (slots,nrows,len(keys),len(sources))==(24120,73224,105,27)
    assert plan['contexts']==len(keys) and plan['source_cases']==len(sources)
    assert plan['observations_screened']==len(sources)*101 and plan['header']==[100,45518,107]
    assert plan['terminal_channel_id']==101 and plan['post_does_not_rescore_original'] is True
    assert meta['run_order'][5:9]==['history census and source lock','post slots 1 to 11880',
                                 'three independent nomination locks','post slots 11881 to 24120']
