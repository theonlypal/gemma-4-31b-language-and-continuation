"""Offline checks of provenance, both chat grammars, the Unicode controls and all exported IDs. No model execution."""
import sys, json,hashlib,zipfile,csv,io
from pathlib import Path
from collections import Counter
from hashlib import sha256
root=Path(__file__).resolve().parent
def get(p):return (root/p).read_bytes()
def read(p):return json.loads(get(p))
def h(b):return sha256(b).hexdigest()
def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def records(p):return [json.loads(l) for l in get(p).splitlines()]
if not __debug__:raise RuntimeError("Use assertions")
def verify():
    cases={r['id']:r for r in records('messages.jsonl')}
    assert len(cases)==115 and len(set(x['message_sha256'] for x in cases.values()))==111
    assert h(get('messages.jsonl'))=='85c9f779ac4a5c9057f819a307273021f950b4c142d96b3e591686c4ec0c95be'
    cat=read('provenance/archive-requests.json')
    assert len(cat)==170
    archive_rows=records('provenance/matrix-selected.jsonl')
    assert len(archive_rows)==1500
    neon_trials={x['slot_id']:x for x in csv.DictReader((root/'provenance/neon-trials.csv').open())}
    nr=get('provenance/neon-requests.jsonl').splitlines()
    ni=records('provenance/neon-inputs.jsonl')
    assert len(ni)==len(nr)==len(neon_trials)==1200
    for ix,raw in zip(ni,nr):
        z=json.loads(raw)
        assert h(raw)==neon_trials[ix['slot_id']]['request_sha256']
        assert (ix['system_text'],ix['user_text'])==(z['systemInstruction']['parts'][0]['text'],z['contents'][0]['parts'][0]['text'])
    matrix=read('provenance/matrix-prompts.json')
    neon={}
    for r in records('provenance/neon-inputs.jsonl'):
        k=r['system_id'],r['input_id'];v=(r['system_text'],r['user_text'])
        assert neon.setdefault(k,v)==v
    assert len(neon)==12
    for k,c in cases.items():
        assert c['message_sha256']==h(canonical(c['messages']))
        pair=(c['system']['text'] if c['system'] else None,c['user']['text'])
        for entry in c['messages']:
            t=entry['content'];rep=c[entry['role']]
            assert t==rep['text'] and h(t.encode())==rep['sha256'] and t.encode().hex()==rep['utf8_hex']
            assert rep['codepoints']==' '.join('U+%04X'%ord(ch) for ch in t)
        for e in c['evidence']:
            if 'cell' in e:
                assert cat[e['cell']]['sha256']==e['request_sha256']
                b=cat[e['cell']]['raw_request_utf8'].encode()
                assert h(b)==e['request_sha256'] and json.loads(b)['messages']==c['messages']
            elif 'ablation' in e:
                assert pair==(matrix['systems'][e['system_id']]['text'] or None,matrix['cases'][e['prompt_id']]['text'])
            elif 'input_id' in e:assert neon[e['system_id'],e['input_id']]==pair
            else:
                msg=read('provenance/qwen-e-pair.json')['cases'][e['case']]['messages']
                assert pair==(msg['system'],msg['user'])
        if k.endswith('.book'):assert pair[1].encode().hex()=='d983d990d8aad98ed8a7d8a8' and pair[1] in pair[0] and 'ش' not in ''.join(pair)
        if k.startswith('B.'):
            code=k[-1]
            condition,sun=(bytes.fromhex(b).decode() for b in ['d8b4d98ed8b1d992d8b7','d8b4d98ed985d992d8b3'])
            assert (condition if code in 'EF' else sun) in pair[0]
            assert pair[1]==(condition if code in 'EG' else sun)
            assert bytes.fromhex('d7a9d6b8d781d7a8d6b0d798').decode() in pair[0]
    models=read('checkpoints.json')
    assert list(models)==['gemma-4-31B-it']
    for m,info in models.items():
        folder='model/'
        origin=read(folder+'origin.json')
        assert origin['sha']==info['revision']
        for filename,meta in origin['files'].items():
            content=get(folder+filename)
            assert len(content)==meta['size']
            if meta.get('lfs'):assert h(content)==meta['lfs']['sha256']
            else:assert hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==meta['blobId']
        conf=read(folder+'config.json')['text_config']
        assert len(info['layers'])==conf['num_hidden_layers']
        for i,layer in enumerate(info['layers']):
            assert layer['type']==conf['layer_types'][i]
            assert layer['heads']==conf['num_attention_heads']
            assert layer['head_width']==(conf['global_head_dim'] if layer['type']=='full_attention' else conf['head_dim'])
        assert sum(layer['kv_mode']=='reuse' for layer in info['layers'])==conf['num_kv_shared_layers']
        assert read(folder+'generation_config.json')['eos_token_id']==[1,106,50]
        sp={i['id']:i['content'] for i in read(folder+'tokenizer.json')['added_tokens']}
        for name,tid in info['special'].items():assert sp[tid]==name
    records_all=records('rendered.jsonl');assert len(records_all)==222
    lookup={}
    for r in records_all:
        assert r['model']=='google/gemma-4-31B-it' and r['revision']==models['gemma-4-31B-it']['revision']
        m=r['model'].split('/')[-1];think=r['thinking']; a=cases[r['case_ids'][0]];pre='<bos>'
        assert all(cases[alias]['message_sha256']==r['message_sha256'] for alias in r['case_ids'])
        if a['system'] or think:pre+='<|turn>system\n'+('<|think|>\n' if think else '')+(a['system']['text'] if a['system'] else '')+'<turn|>\n'
        pre+='<|turn>user\n'+a['user']['text']+'<turn|>\n<|turn>model\n'
        tail=[105,4368,107]
        if not think:
            pre+='<|channel>thought\n<channel|>';tail+=[100,45518,107,101]
        assert r['rendered']==pre and r['utf8_hex']==pre.encode().hex() and h(pre.encode())==r['rendered_sha256']
        ids=r['input_ids']; assert ids[-len(tail):]==tail==r['model_prefix_ids'] and ids[0]==2 and ids.count(2)==1 and h(canonical(ids))==r['input_ids_sha256']
        for role,span in r['tokens_by_role'].items():
            assert pre.encode()[span['utf8_start']:span['utf8_end']]==a[role]['text'].encode()
            assert ids[span['token_start']:span['token_end']]==span['ids']
        for alias in r['case_ids']:
            assert (m,think,alias) not in lookup
            lookup[m,think,alias]=r
    assert len(lookup)==230
    diffs=[]
    for m in models:
     for think in (False,True):
        def row(k):return lookup[m,think,k]
        for lang in ('en','es','ru','ja','zh'):
            for first,second in [('E','G'),('H','F')]:
                a,b=[row('B.'+lang+'.'+k) for k in (first,second)]
                assert a['tokens_by_role']['user']['ids']==b['tokens_by_role']['user']['ids']
                assert len(a['input_ids'])==len(b['input_ids'])
                delta=[(i,u,v) for i,(u,v) in enumerate(zip(a['input_ids'],b['input_ids'])) if u!=v]
                expected=[(185532,69622),(237076,218790)]
                if first=='H':expected=[(y,x) for x,y in expected]
                assert [(u,v) for _,u,v in delta]==expected
                assert all(a['tokens_by_role']['system']['token_start']<=i<a['tokens_by_role']['system']['token_end'] for i,u,v in delta)
                diffs.append([m,think,lang,first,second,len(a['input_ids']),*[v for triple in delta for v in triple]])
            for obj in ('key','lock'):
                assert len({tuple(row('D.'+lang+'.'+rule+'.'+obj)['tokens_by_role']['user']['ids']) for rule in ('ORIGINAL','REVERSED','REMOVED')})==1
        for code in ('E','F','G','H','removed_condition','removed_sun'):
            a,b=[row('C.en.'+form+'.'+code) for form in ('dotted','undotted')]
            assert a['input_ids'].count(243088)==(3 if len(code)==1 else 2)
            assert [i for i in a['input_ids'] if i!=243088]==b['input_ids']
    assert len(diffs)==20
    out=io.StringIO();w=csv.writer(out,lineterminator='\n');w.writerow('checkpoint thinking language matched mismatched token_count index1 id1_match id1_mismatch index2 id2_match id2_mismatch'.split());w.writerows(diffs)
    assert get('crossover_token_diffs.csv')==out.getvalue().encode()

    from verify_order import PUBLIC_SEED, expected
    from schedules import SEED
    assert SEED==PUBLIC_SEED and read('protocol_manifest.json')['seed']==PUBLIC_SEED
    meta=read('provenance/dual-boundary-manifest.json')
    parent=get('provenance/parent-SHA256SUMS')
    assert h(parent)=='a3c5ba918eaad0a8b2cf833d46141512731611575d8b2b362ac2677201d05d21'
    changes={'PROTOCOL.md','test_resume.py','README.md','FREEZE.json','events.jsonl','protocol_manifest.json','runner.py','verify_run.py','verify.py'}
    for line in parent.decode().splitlines():
        digest,name=line.split('  ',1)
        if name not in changes:assert h(get(name))==expected(name,digest),name
        if name=='FREEZE.json':assert meta['resumption']['parent_freeze_sha256']==digest
    assert meta['study']=='Gemma 4 31B Dual Boundary Study'
    assert h(get('provenance/native-SHA256SUMS'))=='a5bf629fd715caddf7f552ecdfb5d0d22c8d891714a09d509783d8db65f7fe5e'
    modified={'README.md','PROTOCOL.md','FREEZE.json','events.jsonl','protocol_manifest.json',
              'verify.py','verify_run.py','runner.py','test_resume.py'}
    for line in get('provenance/native-SHA256SUMS').decode().splitlines():
        prior,name=line.split('  ',1)
        if name not in modified:assert h(get(name))==expected(name,prior),name
    assert meta['native_study_root']=='03559019aaffbb6abccfb96ef6f2dde3b2d35880fe716e7e40cbe378135019a9'
    fixed={k:v for k,v in meta.items() if k not in ('study','resumption','post','predictions','native_study_root','post_schedule_sha256')}
    fixed['run_order']=fixed['run_order'][:5]
    assert h(canonical(fixed))=='ab6107b1767541f9f2d1820bd8020a3b4804c00a8b9420964e05d8ae7f923219'
    assert meta['checkpoint']=='google/gemma-4-31B-it' and meta['phase']=='FROZEN' and meta['live_observations']==0
    assert meta['revision']==origin['sha']=='842da3794eaa0b77d5f08bae87a17459d91ff475'
    assert all(h(get(n))==expected(n,digest) for n,digest in meta['files'].items())
    assert sum(f['bytes'] for f in read('shards.json').values())==62546338248
    assert set(read('shards.json'))==set(read('model/model.safetensors.index.json')['weight_map'].values())
    assert {k:sum(x.startswith(k+'.') for x in cases) for k in 'ABCD'}==meta['modules']
    assert sorted(k for k,r in cases.items() if r['evidence'][0].get('status','').startswith('proposed'))==sorted('A.en.none.matched_'+s for s in ('speech','something','value'))
    t=records('schedule.jsonl')
    assert len(t)==22422 and len({v['seed_hex'] for v in t if v['rep']})==22200
    assert sum(v['max_new_tokens'] for v in t)==7175040
    assert Counter(x['case'][0] for x in t)=={'A':9696,'B':4040,'C':1616,'D':7070}
    def source_key(x):return h((PUBLIC_SEED+'|'+x).encode())
    prim=meta['behavior']['primary_cases']
    def order(ctx):
        case=ctx['case_ids'][0]
        return (0,prim.index(case)) if not ctx['thinking'] and case in prim else (1,source_key('order|'+ctx['input_ids_sha256']))
    groups=sorted(records_all,key=order)
    for i,row in enumerate(t):
        q,r=divmod(i,101)
        a=groups[q]
        k=a['case_ids'][0];md='on' if a['thinking'] else 'off'
        assert [row['case']]+row['aliases']==a['case_ids']
        assert (row['trial'],row['group'],row['rep'],row['thinking'],row['batch'])==(i+1,q+1,r,md,1+(r>50))
        assert row['arm']==('sample' if r else 'greedy') and row['temperature']==('0.7' if r else None)
        assert row['seed_hex']==(source_key('draw|%s|%s|%s'%(k,md,r)) if r else None)
        assert row['max_new_tokens']==(512 if md=='on' else 128) and row['input_tokens']==len(a['input_ids'])
        assert (row['ids_sha256'],row['message_sha256'],row['rendered_sha256'])==(a['input_ids_sha256'],a['message_sha256'],a['rendered_sha256'])
    j=records('causal_schedule.jsonl')
    assert len(j)==8040 and sum(len(v['rows'])-1 for v in j)==16368
    assert Counter(v['stage'] for v in j)=={'discovery':3960,'reversal':3960,'validation':96,'unrelated':24}
    for i,x in enumerate(j):
        assert x['job']==i+1 and x['rows'][:3]==['clean','self','swap']
        for key in ('recipient','donor','same'):
            if x[key]:assert (m,False,x[key]) in lookup
        if i<7920:
            d,p=divmod(i,1980);l,hd=divmod(p,33)
            assert (x['recipient'],x['donor'])==('B.en.'+'EGHF'[d],'B.en.'+'GEFH'[d])
            assert x['layer']==l and x['head']==(hd-1 if hd else None)
            assert x['site']==('head' if hd else 'residual')
        if x['stage']=='validation':
            r,a,b=(lookup[m,False,x[k]] for k in ('recipient','donor','same'))
            assert len(r['input_ids'])==len(a['input_ids'])==len(b['input_ids'])
            assert r['tokens_by_role']['user']['ids']==a['tokens_by_role']['user']['ids']!=b['tokens_by_role']['user']['ids']
            assert x['rows'][3:]==['same','norm','previous'] and x['norm_seed']==source_key('norm|'+str(i+1))
    assert len({(x['recipient'],x['donor'],x['site']) for x in j[7920:]})==120
    for name,expected in [('trials.csv',t),('causal.csv',j)]:
        tab=list(csv.DictReader((root/name).open()))
        assert len(tab)==len(expected)
        for row,x in zip(tab,expected):
            assert all(row[k]==(' '.join(v) if isinstance(v,list) else '' if v is None else str(v)) for k,v in x.items())
    from verify_post_plan import check_plan
    original=meta
    meta=read('protocol_manifest.json')
    from verify_controls import verify as verify_controls
    assignment=read("provenance/assignment-manifest.json")
    verify_controls(assignment,original,t)
    from verify_order import verify_order
    verify_order(meta,assignment,t)
    from assignment_verify import check_plan as check_transfers
    check_transfers(meta)
    from formation_verify import check_design
    check_design(meta)
    pins={
        "schedule.jsonl": "a1b509ad2fe1f4a27469ae8d248b4a0eec023a3422ecb734944c1392a7d84d05",
        "ab_schedule.jsonl": "a55bcbeea04d49ee93bc441678feb6663fabd48f26f3bf19d74c2323b5a733b4",
        "ba_schedule.jsonl": "82edf0fecefc32131b2b0df1d098422fea1bcc220cda8f3fad78510ec440bb7e",
        "causal_schedule.jsonl": "ee0dcdb8acd5a8d98b1b9c407b63fd1a1340681845da7b529c9f37a265839f52",
        "post_schedule.jsonl": "8712253730959610afd983d375f3feb7e2cfef1d1c32211d9d27cec66b9bead3",
        "AUTHOR_PREDICTIONS.md": "34903bf5efd1b78c3fce7a1d9830fcf38c075749f054619457473f56ec9275e5",
        "PREDICTION_QUESTIONS.md": "74f0f65b8082c3555c4c1e9238044aae84fa46bd59fb8c7737df2e11c337ac94",
        "score_predictions.py": "64766619377e792cb7c7cc1cf89cfa3343fbe3a0621aaab2767f9faf569bc3b3",
        "ab_messages.jsonl": "d52ad1fff4a65764435f0b4b4ceb0f16de3247a3ae1e1df0cfb33d42dc730747",
        "ba_messages.jsonl": "be366ccb88732adb83558484f77b5e183d1409247598bd4f339b4ee2ce971a9e",
        "messages.jsonl": "85c9f779ac4a5c9057f819a307273021f950b4c142d96b3e591686c4ec0c95be",
        "rendered.jsonl": "21f573f639ea08206e6e092f38a3f5620e9954b11647e8692658e9f61cabf91e",
        "ab_rendered.jsonl": "9d7f5d67b7c0d2818c5ce0edcb1cd465bee088bac89bfb92085dbce2d7f91851",
        "ba_rendered.jsonl": "0963b8a3b56df149082b3627d7ed74c1e36c7ac9e871de43601dde84288261fe"
}
    pins.update({'assignment_schedule.jsonl': '204d06cfa03340ef7e024fb3bf84d0d6602a26768f6d0433451323e6ba02b369', 'assignment_schedule.csv': '42172fdbfdee7e461a7f6b6c1dd19a256743944cb8fa28211d749f5d763dad08', 'causal.csv': '003d763a4e47a0c06e8de430fcfcad40564f47250bbbe5b0be2705c2a9077cf0', 'post_schedule.csv': 'a57d6c1aee5e83a2258845ccd6492936ff868cad7e85eb3e1893dc7bd00e6e34', 'trials.csv': '293f3a7b7f881d689d3ba5aba0697b8d2e8a2289aa36d8aab29910311b50fc5b', 'ab_trials.csv': '102f9c0c2320ef792a5dbd0f60dc9459b62261a679a2d4492a2efdf74583f548', 'ba_trials.csv': 'f97df62bf624e9ade286e88e25551d42c4b10840fc329ce645d305a678b8a196'})
    assert all(h(get(k))==v for k,v in pins.items())
    check_plan(j,lookup,m,meta)
    filelist={}
    for line in get('SHA256SUMS').decode().splitlines():
        digest,file=line.split('  ',1)
        assert not Path(file).is_absolute() and '..' not in Path(file).parts and file not in filelist
        assert digest==h(get(file)),file
        filelist[file]=digest
    freeze=read('FREEZE.json')
    assert freeze['state']=='FROZEN' and freeze['live_attempts']==0
    assert set(filelist)==set(freeze['files'])|{'FREEZE.json','events.jsonl'}
    assert all(filelist[n]==v for n,v in freeze['files'].items())
    assert all(n in filelist for n in ('protocol_manifest.json','runner.py','journal.py','verify_run.py','test_resume.py','PROTOCOL.md','verify.py','schedule.jsonl','causal_schedule.jsonl'))
    e,=records('events.jsonl')
    assert freeze['source_freeze_sha256']==meta['source_freeze_sha256']
    assert freeze['model']==meta['checkpoint'] and freeze['revision']==meta['revision']
    assert e['attempts']==0 and e['utc']==freeze['timestamp_utc'] and freeze['study']==meta['study'] and freeze['local_only'] is False
    assert all(e[k]==freeze[k] for k in ('schedule_sha256','causal_schedule_sha256','runner_sha256'))
    assert e['kind']=='protocol_frozen' and e['freeze_sha256']==h(get('FREEZE.json'))
    assert e['head']==h(bytes(32)+canonical({k:v for k,v in e.items() if k!='head'}))
    assert e['runner_sha256']==filelist['runner.py'] and e['schedule_sha256']==filelist['schedule.jsonl'] and e['causal_schedule_sha256']==filelist['causal_schedule.jsonl']
    assert e['post_schedule_sha256']==freeze['post_schedule_sha256']==filelist['post_schedule.jsonl']==meta['post_schedule_sha256']
    assert e['ba_schedule_sha256']==freeze['ba_schedule_sha256']==filelist['ba_schedule.jsonl']==meta['reversed_controls']['schedule_sha256']
    assert e['ab_schedule_sha256']==freeze['ab_schedule_sha256']==filelist['ab_schedule.jsonl']==meta['controls']['schedule_sha256']
    assert e['assignment_schedule_sha256']==freeze['assignment_schedule_sha256']==filelist['assignment_schedule.jsonl']==meta['assignment_transfer']['schedule_sha256']
    assert set(filelist)|{'SHA256SUMS'}=={str(f.relative_to(root)) for f in root.rglob('*') if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('.')}
    for k in ('e_schedule','formation_schedule'):
        assert e[k+'_sha256']==freeze[k+'_sha256']==filelist[k+'.jsonl']==meta['files'][k+'.jsonl']
    print('PASS | 31B | 326 labels | 322 distinct message pairs | 644 contexts | 65,044 generations | 8,040 original batches | 24,120 post-thought slots | 256 assignment transfers | 47,120 formation slots | 1 freeze event | 0 live attempts')
if __name__=='__main__':verify()
