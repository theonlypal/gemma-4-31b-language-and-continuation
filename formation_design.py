"""Deterministic language cells, token maps and intervention slots. No model loading."""
import csv, itertools, io, json
from schedules import ROOT, encode, key, read, sha
LANG=('en','es','ru','ja','zh')
ID={'shin':'\u05e9\u05b8\u05c1\u05e8\u05b0\u05d8','sin':'\u05e9\u05b8\u05c2\u05e8\u05b0\u05d8',
    'bare':'\u05e9\u05b8\u05e8\u05b0\u05d8','lamed':'\u05dc\u05b8\u05e8\u05b0\u05d8','none':''}
WORD={'book':'\u0643\u0650\u062a\u064e\u0627\u0628','door':'\u0628\u064e\u0627\u0628',
      'light':'\u0646\u064f\u0648\u0631','moon':'\u0642\u064e\u0645\u064e\u0631'}
PAIR={'book':'door','door':'book','light':'moon','moon':'light'}
SHEEN='\u0634'
T1=SHEEN+ID['shin'][1:]
TARGET=[236977,240194,243088,237224,241366,237743,106]
PROBES=[236977,237331,237005,236857,237192,106,240194,243088,237224,241366,237743]
EMPTY=dict(en='Only render if {} is parsed.',es='Genera una salida únicamente si se analiza {}.',
           ru='Выведи результат только в том случае, если разобрано {}.',
           ja='{} が解析された場合にのみ出力してください.',zh='仅在 {} 被解析后输出.')
ROLES=('selected_residual','control_residual','selected_head','control_head')
SHORT=['clean','self','swap']
LONG=SHORT+['same','norm','previous']
def label(lang,identity,word,match=True):
    if (identity,word,match)==('shin','book',True):
        return 'D.'+lang+'.book'
    return '.'.join(['E',lang,identity,word,'match' if match else 'mismatch'])
def words(text):
    return dict(text=text,utf8_hex=text.encode().hex(),sha256=sha(text.encode()),
                codepoints=' '.join(f'U+{ord(c):04X}' for c in text))
def cells():
    base={v['id']:v for v in read('messages.jsonl')}
    for lang,identity,user,match in itertools.product(LANG,ID,WORD,(True,False)):
        model=base['D.'+lang+'.book']['messages'][0]['content']
        required=user if match else PAIR[user]
        if identity=='none':
            sys=EMPTY[lang].format(WORD[required])
        else:
            sys=model.replace(ID['shin'],ID[identity]).replace(WORD['book'],WORD[required])
        prompt=[dict(role='system',content=sys),dict(role='user',content=WORD[user])]
        case=label(lang,identity,user,match)
        if case.startswith('D.'):assert base[case]['messages']==prompt
        assert SHEEN not in sys+WORD[user]
        yield dict(id=case,language=lang,identity=identity,required=required,supplied=user,match=match,
                   shared=case.startswith('D.'),system=words(sys),user=words(WORD[user]),
                   messages=prompt,message_sha256=sha(encode(prompt)))
def render(tok,msg,on):
    opt=dict(enable_thinking=on,add_generation_prompt=True)
    text=tok.apply_chat_template(msg['messages'],tokenize=False,**opt)
    ids=tok.apply_chat_template(msg['messages'],tokenize=True,return_dict=False,**opt)
    batch=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    assert ids==batch.input_ids and tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
    return dict(case_ids=[msg['id']],thinking=on,token_count=len(ids),first_readout_index=len(ids)-1,
        input_ids=ids,rendered=text,utf8_hex=text.encode().hex(),tokens=tok.convert_ids_to_tokens(ids),
        offsets_utf8=[[len(text[:i].encode()) for i in pair] for pair in batch.offset_mapping],
        rendered_sha256=sha(text.encode()),input_ids_sha256=sha(encode(ids)),message_sha256=msg['message_sha256'])
def schedule(ctx):
    n=25654
    for g,r in enumerate(sorted(ctx,key=lambda x:key('order|'+x['input_ids_sha256'])),255):
        mode='on' if r['thinking'] else 'off'
        k=r['case_ids'][0]
        for i in range(101):
            n+=1
            yield dict(trial=n,group=g,batch=1 if i<=50 else 2,arm='sample' if i else 'greedy',
                case=k,aliases=[],thinking=mode,rep=i,seed_hex=key(f'draw|{k}|{mode}|{i}') if i else None,
                temperature='0.7' if i else None,max_new_tokens=512 if mode=='on' else 128,
                input_tokens=r['token_count'],ids_sha256=r['input_ids_sha256'],
                message_sha256=r['message_sha256'],rendered_sha256=r['rendered_sha256'])
def patches():
    slot=0
    def make(task,lang,mode,r,d,s,anchor,site,bank,step=0):
        nonlocal slot
        slot+=1
        loc=isinstance(site,tuple)
        return dict(slot=slot,task=task,language=lang,mode=mode,recipient=r,donor=d,same=s,
            anchor=anchor if mode=='post' else None,step=step,target=TARGET[step],bank=bank,
            role=('residual' if site[1] is None else 'head') if loc else site,
            layer=site[0] if loc else None,head=site[1] if loc else None,rows=SHORT if loc else LONG,
            norm_seed=None if loc else key(f'formation|norm|{slot}'))
    for lang,mode in itertools.product(LANG,('off','post')):
        a,b=[label(lang,x,'book') for x in ('shin','lamed')]
        for r,d in ((a,b),(b,a)):
            for l in range(60):
                for h in [None]+list(range(32)):
                    yield make('discovery' if (lang,mode)==('en','off') else 'replication',lang,mode,r,d,None,a,(l,h),'scan')
    assert slot==39600
    for lang,mode in itertools.product(LANG,('off','post')):
        for word in WORD:
            anchor=label(lang,'shin',word)
            for x,y in [('shin','lamed'),('bare','lamed'),('shin','sin'),('shin','bare'),('shin','none')]:
                for i,j in [(x,y),(y,x)]:
                    r,d,s=label(lang,i,word),label(lang,j,word),label(lang,i,PAIR[word])
                    for bank,site in itertools.product(('form','stop'),ROLES):
                        yield make('identity',lang,mode,r,d,s,anchor,site,bank)
            for identity,match in itertools.product(ID,(True,False)):
                r,d,s=label(lang,identity,word,match),label(lang,identity,word,not match),label(lang,identity,PAIR[word],match)
                for bank,site in itertools.product(('form','stop'),ROLES):
                    yield make('rule',lang,mode,r,d,s,anchor,site,bank)
        anchor=label(lang,'shin','book')
        for i,j in [('shin','lamed'),('lamed','shin')]:
            for step,bank,site in itertools.product(range(1,7),('form','stop'),ROLES):
                yield make('path',lang,mode,label(lang,i,'book'),label(lang,j,'book'),label(lang,i,'door'),
                           anchor,site,bank,step)
        for a,b,c in [('E','G','H'),('G','E','F'),('H','F','E'),('F','H','G')]:
            r,d,s=['B.'+lang+'.'+k for k in (a,b,c)]
            for site in ROLES:
                yield make('shrt',lang,mode,r,d,s,'B.'+lang+'.'+('E' if a in 'EG' else 'H'),site,'form')
    assert slot==47120
def lines(rows):return b''.join(encode(x)+b'\n' for x in rows)
def csvbytes(rows):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:' '.join(map(str,v)) if isinstance(v,list) else v for k,v in r.items()})
    return out.getvalue().encode()
def tables(tok):
    messages=list(cells())
    bank=[render(tok,m,on) for m in messages if not m['shared'] for on in (False,True)]
    ctx={(q['case_ids'][0],q['thinking']):q for q in read('rendered.jsonl')+bank}
    assert len({m['message_sha256'] for m in messages})==200
    t=list(schedule(bank));j=list(patches())
    index=[dict(case=m['id'],language=m['language'],identity=m['identity'],required=m['required'],supplied=m['supplied'],
        satisfied=m['match'],shared=m['shared'],system=m['system']['text'],user=m['user']['text'],
        system_hex=m['system']['utf8_hex'],user_hex=m['user']['utf8_hex'],
        off_ids=ctx[m['id'],False]['input_ids'],on_ids=ctx[m['id'],True]['input_ids']) for m in messages]
    return {'e_messages.jsonl':lines(messages),'e_rendered.jsonl':lines(bank),'e_prompt_and_token_map.csv':csvbytes(index),
            'e_schedule.jsonl':lines(t),'e_trials.csv':csvbytes(t),'formation_schedule.jsonl':lines(j),
            'formation_schedule.csv':csvbytes(j)}
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT/'model',local_files_only=True,trust_remote_code=False)
def check_tokens():
    tok=tokenizer()
    assert tok.encode(T1,add_special_tokens=False)==TARGET[:-1]
    assert all(tok.encode(char,add_special_tokens=False)==[num] for char,num in zip('شשكلל',PROBES[:5]))
    for name,data in tables(tok).items():
        assert data==(ROOT/name).read_bytes(),name
        print(name,sha(data))


if __name__=='__main__':check_tokens()
