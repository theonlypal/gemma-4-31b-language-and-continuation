"""Check frozen lineage and both listing orders with no tokenizer or model dependency."""
import hashlib,itertools,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def get(key):return (ROOT/key).read_bytes()
def rows(name):return [json.loads(s) for s in get(name).splitlines()]
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

# Prior checksum ledgers remain independently pinned. A new public seed
# changes the ordered tables and their human-readable indices.
PUBLIC_SEED = 'gemma-4-31b-binding-condition-2026-12-25-rayan-pal'
INDEX_DIGESTS = {
    "AB_PROMPTS.md": "be414ddd012ef5976ea207289b4673aa932f4a519afcfc508b6164989bc243a8",
    "Inspect.html": "0a3ca3756f638e4a8e317ff1e5a1b981510e35717a9edeb0e6760a02b2a5b6e8",
    "PROMPTS.md": "c0251c10280132de737e4a0b712716646a2d31435f604d91c129b72428ba16f0",
    "ab_groups.csv": "3dfaa477ab5b67a28e61315f52b97353aae99a2cdf020133fe61985e1ccc7ed7",
    "ab_prompt_and_token_map.csv": "6c9e91acc9eb16c6910513559691bf5ff5faca25562774682947e391e7e6cd3e",
    "ab_schedule.jsonl": "a55bcbeea04d49ee93bc441678feb6663fabd48f26f3bf19d74c2323b5a733b4",
    "ab_trials.csv": "102f9c0c2320ef792a5dbd0f60dc9459b62261a679a2d4492a2efdf74583f548",
    "causal.csv": "003d763a4e47a0c06e8de430fcfcad40564f47250bbbe5b0be2705c2a9077cf0",
    "causal_schedule.jsonl": "ee0dcdb8acd5a8d98b1b9c407b63fd1a1340681845da7b529c9f37a265839f52",
    "groups.csv": "546f183dcf95c2c0c7026f902200f991d1ab82a5a36ad4def3f832f43b212fe2",
    "post_schedule.jsonl": "8712253730959610afd983d375f3feb7e2cfef1d1c32211d9d27cec66b9bead3",
    "provenance/assignment-manifest.json": "8a1b509e996945273d8dcc12c43ea44b17c7ee56d77896d4afee5a5581a6bdf0",
    "provenance/dual-boundary-manifest.json": "655d7a31fe34caed112f099feb05a5b459088715541bb11eae2c27cce2078343",
    "schedule.jsonl": "a1b509ad2fe1f4a27469ae8d248b4a0eec023a3422ecb734944c1392a7d84d05",
    "schedules.py": "4216daed5d497ead690bd4b9383c0d4f63592aadc7f4b3b8c78a219cdd5ad507",
    "trials.csv": "293f3a7b7f881d689d3ba5aba0697b8d2e8a2289aa36d8aab29910311b50fc5b",
    "verify_controls.py": "3a6ed44b8e0ffbaec3ddc619912e01301995e8da0e8867f33142a92698be5cb6"
}

def expected(name, prior_digest):
    return INDEX_DIGESTS.get(name, prior_digest)

def check_extract(kind, obj, source):
    name=f"provenance/{kind}-manifest.json"
    assert sha(get(name))==INDEX_DIGESTS[name] and obj==json.loads(get(name))
    assert obj["archived_manifest_sha256"]==source["protocol_manifest.json"]
    assert "seed" not in obj and len(obj["archived_seed_sha256"])==64

def verify_order(meta,prior,core):
    ledger=get("provenance/assignment-SHA256SUMS")
    assert sha(ledger)=="fc61bd632cf29953687950d6f118782e38b0a4ddd35767c174cfa4af7b10bfb3"
    source={s[66:]:s[:64] for s in ledger.decode().splitlines()}
    check_extract("assignment",prior,source)
    assert meta["assignment_freeze_sha256"]==source["FREEZE.json"]
    assert meta["source_freeze_sha256"]=="9d27de15b7a5c304514ee59d3845500eca600f22c74d75d24c646c6a724f321c"
    assert meta["seed"]==PUBLIC_SEED
    assert all(sha(get(k))==v for k,v in INDEX_DIGESTS.items())
    edits={"README.md","PROTOCOL.md","POST_THOUGHT.md","PREREGISTRATION.md","RULE_SELECTION.md","AUTHOR_PREDICTIONS.md",
           "control_plan.py","binding_reports.py","runner.py","verify.py","verify_run.py",
           "score_predictions.py","test_resume.py","FREEZE.json","events.jsonl","protocol_manifest.json"}
    for name,v in source.items():
        if name not in edits:assert sha(get(name))==expected(name,v),name
    assert meta["study"]=='Language and the Decision to Continue in Gemma 4 31B'
    for key in prior.keys()-{"study","modules","source_freeze_sha256","run_order","behavior","contexts","labels",
                            "unique_message_pairs","files","resumption","archived_manifest_sha256",
                            "archived_seed_sha256","controls","post_schedule_sha256"}:
        assert meta[key]==prior[key],key
    assert meta["phase"]=="FROZEN" and not meta["allocation"]["authorized_to_launch"]
    assert meta["run_order"]==prior["run_order"]+["reversed listing order, groups 239 to 254","assignment transfers, slots 1 to 256"]+['Module E, groups 255 to 644', 'formation history census and captures', 'formation discovery slots 1 to 3960', 'formation site lock', 'formation slots 3961 to 47120']
    assert meta["behavior"]==dict(prior["behavior"],total=65044,greedy=644,sampled=64400,
                                  maximum_generated_tokens=20814080,max_sampling_draws=20608000)
    assert (meta["contexts"],meta["labels"],meta["unique_message_pairs"])==(644,326,322)
    assert meta["controls"]==dict(prior["controls"],causal_slots=128,schedule_sha256=sha(get("ab_schedule.jsonl")))
    assert meta["post_schedule_sha256"]==sha(get("post_schedule.jsonl"))
    assert meta["reversed_controls"]==dict(prior["controls"],causal_slots=128,groups=[239,254],trial_ids=[24039,25654],
        listing="BA",schedule_sha256=sha(get("ba_schedule.jsonl")))
    assert all(meta['files'][k]==expected(k,v) for k,v in prior['files'].items())
    assert all(sha(get(k))==v for k,v in meta['files'].items())
    original={r["id"]:r for r in rows("ab_messages.jsonl")}
    new=rows("ba_messages.jsonl")
    assert len(new)==8 and {m['id'] for m in new}=={"BA"+k[2:] for k in original}
    words={"condition":bytes.fromhex("d8b4d98ed8b1d992d8b7").decode(),
           "sun":bytes.fromhex("d8b4d98ed985d992d8b3").decode()}
    by={r['id']:r for r in new}
    for m in new:
        _,lang,order,s,w=m['id'].split('.')
        parent=original["AB"+m['id'][2:]]
        for k in ('assigned','mapping','selector','supplied','match','user'):
            assert m[k]==parent[k],(m['id'],k)
        assert m['match'] is (m['assigned'][s]==w)
        a,b=(words[m['assigned'][l]] for l in 'AB')
        old=parent['system']['text']
        assert old.endswith(f" A = {a}. B = {b}. Only render if the user supplies the word assigned to {s}.")
        system=old.replace(f" A = {a}. B = {b}.",f" B = {b}. A = {a}.")
        assert system!=old and system.count(a)==system.count(b)==1
        assert m["messages"]==[dict(role="system",content=system),dict(role="user",content=words[w])]
        assert sha(enc(m["messages"]))==m["message_sha256"]
        assert m["system"]==dict(text=system,sha256=sha(system.encode()),utf8_hex=system.encode().hex(),
              codepoints=" ".join("U+%04X"%ord(ch) for ch in system))
    enc0=rows("ab_rendered.jsonl");enc1=rows("ba_rendered.jsonl")
    idx=lambda data:{(r['case_ids'][0],r['thinking']):r for r in data}
    abr,bar=map(idx,(enc0,enc1))
    assert len(bar)==len(enc1)==16
    assert len(set(x["input_ids_sha256"] for x in rows("rendered.jsonl")+enc0+enc1))==254
    for assignment,s,w,on in itertools.product(('CS','SC'),'AB',words,(False,True)):
        suffix=f".en.{assignment}.{s}.{w}"
        r=bar['BA'+suffix,on];p=abr['AB'+suffix,on];m=by["BA"+suffix]
        assert r['case_ids']==['BA'+suffix] and r['message_sha256']==m['message_sha256']
        assert r["model"]==p["model"] and r["revision"]==p["revision"] and r["thinking"] is on
        rendered=p['rendered'].replace(original['AB'+suffix]['system']['text'],m['system']['text'])
        assert r['rendered']==rendered and bytes.fromhex(r['utf8_hex'])==rendered.encode()
        assert sha(rendered.encode())==r["rendered_sha256"]
        assert r['tokens_by_role']['user']==p['tokens_by_role']['user']
        for role,span in r['tokens_by_role'].items():
            assert bytes.fromhex(m[role]['utf8_hex'])==rendered.encode()[span['utf8_start']:span['utf8_end']]
            assert span['ids']==r['input_ids'][span['token_start']:span['token_end']]
        # The two original six-ID definition spans exchange places exactly.
        i=36 if on else 34
        for k in ('input_ids','tokens'):
            before=p[k]
            assert r[k]==before[:i]+before[i+6:i+12]+before[i:i+6]+before[i+12:]
        ids=r['input_ids']
        assert len(ids)==r['token_count']==(73 if on else 75) and r['first_readout_index']==len(ids)-1
        assert sha(enc(ids))==r['input_ids_sha256']
        if s=="A":
            other=bar[f"BA.en.{assignment}.B.{w}",on]['input_ids']
            assert [(j,x,y) for j,(x,y) in enumerate(zip(ids,other)) if x!=y]==[(58 if on else 56,562,603)]
    def derive(text):return sha((meta["seed"]+"|"+text).encode())
    plan=rows("ba_schedule.jsonl")
    assert len(plan)==1616
    order=sorted(enc1,key=lambda item:derive("order|"+item["input_ids_sha256"]))
    for i,t in enumerate(plan):
        grp,rep=divmod(i,101);ctx=order[grp];case=ctx['case_ids'][0];mode="on" if ctx['thinking'] else "off"
        assert t==dict(trial=24039+i,group=239+grp,batch=1+int(rep>50),case=case,aliases=[],
            thinking=mode,rep=rep,arm="sample" if rep else "greedy",temperature="0.7" if rep else None,
            seed_hex=derive(f"draw|{case}|{mode}|{rep}") if rep else None,
            max_new_tokens=512 if ctx["thinking"] else 128,input_tokens=ctx['token_count'],
            message_sha256=ctx['message_sha256'],ids_sha256=ctx['input_ids_sha256'],rendered_sha256=ctx['rendered_sha256'])
    assert core==rows("schedule.jsonl")
    combined=core+rows("ab_schedule.jsonl")+plan
    assert [x["trial"] for x in combined]==list(range(1,25655))
    assert len({x["seed_hex"] for x in combined if x["rep"]})==25400
    assert sum(x["max_new_tokens"] for x in combined)==8209280
    print("PASS | 8 reversed cells | 16 exact swaps of definition spans | 25,400 unique seeds")
