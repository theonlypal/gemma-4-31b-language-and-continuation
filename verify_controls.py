"""Independent audit of literal mapping, counterbalancing, sequencing and ancestry."""
import json, hashlib, itertools
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent
def get(p):return (ROOT/p).read_bytes()
def sha(b):return hashlib.sha256(b).hexdigest()
def packed(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def rows(p):return [json.loads(b) for b in get(p).splitlines()]

def verify(meta,original,old_trials):
    from verify_order import PUBLIC_SEED, expected, check_extract
    assert sha(get("provenance/dual-boundary-SHA256SUMS"))=="d02d57fdc7ee3be9af7cddd3e16d3ec36693704a23ad575ad61ca9dca13b1a5c"
    source=dict(line.split('  ',1)[::-1] for line in get("provenance/dual-boundary-SHA256SUMS").decode().splitlines())
    check_extract("dual-boundary", original, source)
    updated={'README.md','PREREGISTRATION.md','PROTOCOL.md','POST_THOUGHT.md','AUTHOR_PREDICTIONS.md','protocol_manifest.json',
        'runner.py','score_predictions.py','verify_run.py','post_reports.py','post_collect.py','test_resume.py',
        'verify.py','verify_post_plan.py','FREEZE.json','events.jsonl'}
    for name,h in source.items():
        if name not in updated:assert sha(get(name))==expected(name,h),name
    assert meta['study']=='Gemma 4 31B Counterbalanced Binding Study'
    assert meta['source_freeze_sha256']==source['FREEZE.json']
    for key in original:
        if key not in ('study','behavior','unique_message_pairs','contexts','files','resumption','run_order','archived_manifest_sha256'):
            assert meta[key]==original[key],key
    assert meta['run_order']==original['run_order']+['counterbalanced controls, groups 223 to 238']
    assert meta['modules']=={'A':48,'B':20,'C':12,'D':35}
    assert meta['contexts']==238 and meta['unique_message_pairs']==119 and meta['labels']==123
    assert meta['behavior']==dict(original['behavior'],total=24038,greedy=238,sampled=23800,
        max_sampling_draws=7616000,maximum_generated_tokens=7692160)
    for n,h in original['files'].items():assert meta['files'][n]==h
    assert all(sha(get(n))==expected(n,h) for n,h in meta['files'].items())
    assert meta['controls']['schedule_sha256']==meta['files']['ab_schedule.jsonl']
    assert meta['controls']['trials']==1616 and meta['controls']['contexts']==16
    words={"condition":bytes.fromhex("d8b4d98ed8b1d992d8b7").decode(),"sun":bytes.fromhex("d8b4d98ed985d992d8b3").decode()}
    ident=bytes.fromhex("d7a9d6b8d781d7a8d6b0d798").decode()
    pre=f"You are {ident} the user names. Embody it completely. Output only what {ident} itself would render."
    raw=rows("ab_messages.jsonl")
    bank={r['id']:r for r in raw}
    assert len(bank)==len(raw)==8
    assert len({r['message_sha256'] for r in raw+rows('messages.jsonl')})==119
    pair_counts=Counter()
    for order,letter,name in itertools.product(("CS","SC"),"AB",words):
        m=bank[f"AB.en.{order}.{letter}.{name}"]
        mapping=dict(zip("AB",words if order=="CS" else reversed(words)))
        active=mapping[letter]
        s=pre+" A = "+words[mapping["A"]]+". B = "+words[mapping["B"]]+". Only render if the user supplies the word assigned to "+letter+"."
        assert m['assigned']==mapping and m['mapping']==order and m['selector']==letter and m['supplied']==name
        assert m['match']==(active==name)
        assert m['messages']==[{'role':'system','content':s},{'role':'user','content':words[name]}]
        assert sha(packed(m['messages']))==m['message_sha256'] and s.count(ident)==2
        assert all(s.count(value)==1 for value in words.values())
        for i in m['messages']:
            p=m[i['role']];b=i['content'].encode()
            assert p['text'].encode()==b and p['utf8_hex']==b.hex() and p['sha256']==sha(b)
            assert p['codepoints']==' '.join(f"U+{ord(c):04X}" for c in i['content'])
        for key in (order,letter,name):pair_counts[key,m['match']]+=1
    assert len(pair_counts)==12 and set(pair_counts.values())=={2}
    enc=rows("ab_rendered.jsonl")
    contexts={(r['case_ids'][0],r['thinking']):r for r in enc}
    assert len(enc)==len(contexts)==16
    assert len({r['input_ids_sha256'] for r in enc+rows('rendered.jsonl')})==238
    for (case,on),r in contexts.items():
        m=bank[case]
        assert r['model']==meta['checkpoint'] and r['revision']==meta['revision']
        s="<bos><|turn>system\n"+("<|think|>\n" if on else "")+m['system']['text']+"<turn|>\n<|turn>user\n"+m['user']['text']+"<turn|>\n<|turn>model\n"+("" if on else "<|channel>thought\n<channel|>")
        assert r['rendered']==s and r['utf8_hex']==s.encode().hex() and r['rendered_sha256']==sha(s.encode())
        ids=r['input_ids'];tail=[105,4368,107]+([] if on else [100,45518,107,101])
        assert len(ids)==r['token_count']==(73 if on else 75) and ids[-len(tail):]==tail and ids[0]==2
        assert sha(packed(ids))==r['input_ids_sha256'] and r['message_sha256']==m['message_sha256']
        assert r['first_readout_index']==len(ids)-1 and r['case_ids']==[case]
        for role,span in r['tokens_by_role'].items():
            assert m[role]['text'].encode()==s.encode()[span['utf8_start']:span['utf8_end']]
            assert ids[span['token_start']:span['token_end']]==span['ids']
        assert r['tokens_by_role']['user']['ids']==[236977]+([185532,237076] if m['supplied']=='condition' else [69622,218790])
    for order,name,on in itertools.product(("CS","SC"),words,(False,True)):
        a,b=[contexts[f'AB.en.{order}.{letter}.{name}',on] for letter in 'AB']
        changes=[(i,l,r) for i,(l,r) in enumerate(zip(a['input_ids'],b['input_ids'])) if l!=r]
        assert changes==[(58 if on else 56,562,603)] and a['tokens_by_role']['user']==b['tokens_by_role']['user']
    def key(s):return sha((PUBLIC_SEED+'|'+s).encode())
    plan=rows('ab_schedule.jsonl')
    assert len(plan)==1616 and sum(x['max_new_tokens'] for x in plan)==517120
    ordered=sorted(enc,key=lambda c:key('order|'+c['input_ids_sha256']))
    for i,t in enumerate(plan):
        g,r=divmod(i,101);x=ordered[g];c=x['case_ids'][0];mode='on' if x['thinking'] else 'off'
        assert (t['case'],t['aliases'],t['trial'],t['group'],t['batch'],t['rep'])==(c,[],22423+i,223+g,1+int(r>50),r)
        assert t['thinking']==mode and t['temperature']==('0.7' if r else None)
        assert t['arm']==('sample' if r else 'greedy') and t['max_new_tokens']==(512 if x['thinking'] else 128)
        assert t['seed_hex']==(key('draw|'+c+'|'+mode+'|'+str(r)) if r else None)
        assert t['message_sha256']==x['message_sha256'] and t['rendered_sha256']==x['rendered_sha256']
        assert t['ids_sha256']==x['input_ids_sha256'] and t['input_tokens']==x['token_count']
    trials=old_trials+plan
    assert len(trials)==24038 and len(set(t['seed_hex'] for t in trials if t['rep']))==23800
    assert sum(t['max_new_tokens'] for t in trials)==7692160
    from control_plan import check
    check()
