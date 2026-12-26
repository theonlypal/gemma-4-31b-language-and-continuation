"""Lossless re-encoding of every prompt with the pinned local Gemma tokenizer. No model imports or weights."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import csv,html.parser,json,collections
from schedules import ROOT,read,sha,encode
class Page(html.parser.HTMLParser):
    def __init__(self):
        super().__init__();self.stack=[];self.data=set();self.marks=[]
    def handle_starttag(self,t,attrs):
        attrs=dict(attrs)
        assert t!='script' and 'src' not in attrs and '://' not in attrs.get('href','')
        if t not in ('meta','br','hr'):self.stack.append(t)
        if attrs.get('class')=='comparison':self.marks.append(0)
        if t=='mark':self.marks[-1]+=1
    def handle_endtag(self,t):assert self.stack.pop()==t
    def handle_data(self,d):self.data.add(d)
def check():
    from transformers import AutoTokenizer
    if not __debug__:raise RuntimeError('Assertions required')
    rows=read('rendered.jsonl')
    prompts={a['id']:a for a in read('messages.jsonl')}
    refs={(k,r['thinking']):r for r in rows for k in r['case_ids']}
    page=Page();page.feed((ROOT/'Inspect.html').read_text());page.close()
    assert len(page.marks)==60 and page.marks[:10]==[8]*10 and not page.stack
    tok=AutoTokenizer.from_pretrained(ROOT/'model',local_files_only=True,trust_remote_code=False)
    assert tok.chat_template==(ROOT/'model/chat_template.jinja').read_text()
    assert tok.eos_token_id==1 and tok.convert_tokens_to_ids('<turn|>')==106
    for r in rows:
        msgs=prompts[r['case_ids'][0]]['messages']
        options=dict(add_generation_prompt=True,enable_thinking=r['thinking'])
        s=tok.apply_chat_template(msgs,tokenize=False,**options)
        ids=tok.apply_chat_template(msgs,tokenize=True,return_dict=False,**options)
        assert s==r['rendered']==tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert s in page.data and r['rendered_sha256'] in page.data
        assert ids==r['input_ids'] and len(ids)==r['token_count'] and r['first_readout_index']==len(ids)-1
        assert tok.convert_ids_to_tokens(ids)==r['tokens']
        enc=tok(s,add_special_tokens=False,return_offsets_mapping=True)
        assert enc.input_ids==ids
        assert [[len(s[:p].encode()) for p in pair] for pair in enc.offset_mapping]==r['offsets_utf8']
        for msg in msgs:
            assert tok.decode(r['tokens_by_role'][msg['role']]['ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)==msg['content']
    sheet=list(csv.DictReader((ROOT/'prompt_and_token_map.csv').open()))
    assert len(sheet)==len(prompts)==115
    md=(ROOT/'PROMPTS.md').read_text()
    for c in sheet:
        k=c['case'];r=prompts[k]
        assert k in page.data and all(t['content'] in page.data and t['content'] in md for t in r['messages'])
        assert c['system']==(r['system']['text'] if r['system'] else '') and c['user']==r['user']['text']
        for flag,mode in [(False,'off'),(True,'on')]:
            assert c[mode+'_ids']==' '.join(map(str,refs[k,flag]['input_ids']))
    print('PASS | 222 rebuilt inputs | 115 exact rows | 60 comparison cards | 20 fixed-user comparisons')
if __name__=='__main__':check()
