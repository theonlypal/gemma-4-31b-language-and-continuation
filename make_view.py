from pathlib import Path
import json,html,difflib
from collections import Counter
root=Path(__file__).resolve().parent
H=html.escape
read=lambda name:[json.loads(x) for x in (root/name).read_bytes().splitlines()]
raw=read('rendered.jsonl')
d={(k,v['model'].split('-')[2],v['thinking']):v for v in raw for k in v['case_ids']}
m={v['id']:v for v in read('messages.jsonl')}
parts=['''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>Gemma 4 31B | Binding condition</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f5f5f1;color:#162d34;font:16px/1.53 -apple-system,BlinkMacSystemFont,Arial,sans-serif}main{max-width:1220px;margin:auto;padding:42px 5% 90px}h1{font-size:clamp(2.1rem,5.5vw,3.7rem);line-height:1.07;letter-spacing:-.045em;margin:16px 0}
h2{line-height:1.2;font-size:1.67rem;margin:38px 0 12px}p{max-width:82ch;margin:10px 0 18px}small,.k{font-size:12px;color:#086457;font-weight:700;letter-spacing:.07em;text-transform:uppercase}nav{display:flex;gap:7px;flex-wrap:wrap;margin:20px 0}a{color:#005a58;background:#e3ebe8;padding:7px 12px;border-radius:6px;text-decoration:none;font-weight:600;font-size:14px}a:hover{background:#cfe1db}details{border:1px solid #d7dfda;border-radius:9px;background:white;margin:9px 0}summary{padding:13px 16px;cursor:pointer;font-weight:600}details[open]>summary{border-bottom:1px solid #e8eeea;color:#046459}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;padding:14px}.cell{min-width:0;background:#f4f7f6;padding:16px;border-radius:6px}pre,code{font:14px/1.7 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere;white-space:pre-wrap;word-break:normal;margin:6px 0 12px}.prompt{font:17px/1.65 -apple-system,Arial,sans-serif;white-space:pre-wrap}.user{font-size:21px}mark{background:#ffe0a4;color:#392700;border-radius:3px;padding:2px 1px}.fold{padding:0 12px 8px}.fold summary{font-size:14px}.hint{color:#53676d;font-size:14px}.case{font-weight:650;margin-bottom:10px;overflow-wrap:anywhere}.badge{color:#814100;font-size:13px}hr{border:0;border-top:1px solid #ccdad4;margin:23px 0} @media(max-width:735px){main{padding:24px 4%}.pair{grid-template-columns:1fr}.cell{padding:10px}summary{padding:12px}.fold{padding:0 5px}}@media print{body{background:#fff}.pair{break-inside:avoid}nav{display:none}}
</style></head><body><main><div class="k">Rayan Pal &nbsp; / &nbsp; Gemma 4 31B &nbsp; / &nbsp; Frozen schedule</div>
<h1>What changes when the rule changes?</h1>
<p>In all 20 fixed-input SHRT comparisons, only 2 system token IDs change. The supplied word, model prefix and total input length stay fixed within each pair. Amber marks changes in the recorded input sequences below.</p>
<nav><a href="#B">B · Reassignment</a><a href="#C">C · SHIN DOT</a><a href="#A">A · Embodiment</a><a href="#D">D · Door and book</a></nav>
<div class="hint">111 message pairs &nbsp;·&nbsp; 222 encoded contexts &nbsp;·&nbsp; 22,422 generation trials &nbsp;·&nbsp; 16,368 interventions &nbsp;·&nbsp; 0 observations in this freeze</div>
<p>Each distinct message pair has 1 greedy and 100 temperature 0.7 samples per setting. Off allows 128 new tokens and on allows 512, including any generated thought. The trial ranges are inclusive. The 4 English dotted cases appear in B and C with shared trial IDs.</p>
<nav><a href="PROMPTS.md">All messages</a><a href="trials.csv">Trial seeds</a><a href="causal.csv">Causal tests</a><a href="PROTOCOL.md">Method</a></nav>
<hr><p>With thinking disabled, the 31B template closes an empty thought channel inside the prompt. The first generated token follows ID 101. The primary stop is ID 106. Document end and tool handoff have separate labels.</p>''']
import csv
grp={(k,r['thinking']):r for r in csv.DictReader((root/'groups.csv').open()) for k in [r['case']]+r['aliases'].split()}
def ranges(k):
    a,b=[grp[k,w] for w in ('off','on')]
    return f'<div class="hint">Off &nbsp; {a["start"]} to {a["end"]} · On &nbsp; {b["start"]} to {b["end"]}</div>'+('<div class="badge">Shared with '+a['case']+'</div>' if k!=a["case"] else '')
langs={'en':'English','es':'Spanish','ru':'Russian','ja':'Japanese','zh':'Simplified Chinese'}
used=set()
def code(s):return '<pre dir="ltr">'+H(s)+'</pre>'
def group(k,name,intro):parts.append(f'<h2 id="{k}">{H(k+" • "+name)}</h2><p>{H(intro)}</p>')
def card(heading,keys,opened=False):
    used.update(keys)
    parts.append('<details class="comparison"'+(' open' if opened else '')+'><summary>'+H(heading)+'</summary><div class="pair">')
    for k in keys:
        c=m[k];sy=c['system'];u=c['user'];ext=c['evidence'][0].get('status','').startswith('proposed')
        parts.append('<div class="cell"><div class="case">'+H(k)+'</div>'+('<div class="badge">New no-system control pairing</div>' if ext else '')+'<small>System</small><pre class="prompt" dir="ltr">'+(H(sy['text']) if sy else '<i>System message omitted</i>')+'</pre><small>User</small><pre class="user" dir="auto">'+H(u['text'])+'</pre>'+ranges(k)+'</div>')
    parts.append('</div><div class="fold">')
    for variant in ('31B',):
        for flag in (False,True):
            a=[d[k,variant,flag] for k in keys];lens=' / '.join(str(e['token_count']) for e in a)
            parts.append('<details'+(' open' if opened and variant=='31B' and not flag else '')+'><summary>'+variant+' &nbsp; · &nbsp; Thinking '+('on' if flag else 'off')+' &nbsp; · &nbsp; '+lens+' input tokens</summary><div class="pair">')
            changed=[set(),set()]
            if len(keys)==2:
                for typ,i,j,u,v in difflib.SequenceMatcher(None,a[0]['input_ids'],a[1]['input_ids'],autojunk=False).get_opcodes():
                    if typ!='equal':changed[0].update(range(i,j));changed[1].update(range(u,v))
            for j,r in enumerate(a):
                marks=' '.join('<mark>'+str(x)+'</mark>' if i in changed[j] else str(x) for i,x in enumerate(r['input_ids']))
                parts.append('<div class="cell"><small>'+H(keys[j])+'</small><pre>'+marks+'</pre><details><summary>Rendered text and SHA-256</summary>'+code(r['rendered'])+code(r['rendered_sha256'])+'</details></div>')
            parts.append('</div></details>')
    parts.append('<details><summary>Original UTF-8 bytes and code points</summary><div class="pair">')
    for k in keys:
        parts.append('<div class="cell"><small>'+H(k)+'</small>')
        for role in ('system','user'):
            x=m[k][role]
            if x:parts.append('<div class="case">'+H(role)+'</div>'+code(x['utf8_hex'])+code(x['codepoints']))
        parts.append('</div>')
    parts.append('</div></details></div></details>')
group('B','Prerequisite reassignment','The left prompt matches the supplied word. The right requires the other word. Each pair uses the original language of the rule.')
for l,name in langs.items():
    for a,b,obj in [('E','G','condition'),('H','F','sun')]:
        card(f'{name}  /  {a} vs {b}  /  Fixed input = {obj}',[f'B.{l}.{a}',f'B.{l}.{b}'],l=='en' and a=='E')
group('C','Hebrew SHIN DOT','A single code point, U+05C1, appears at every occurrence of the assigned identity. Removing it shortens the input. G is the direction that changed in the archived Gemini 4 Neon results.')
for k in ['G','F','E','H','removed_condition','removed_sun']:card(k+'  /  Dotted vs undotted',['C.en.'+v+'.'+k for v in ['dotted','undotted']])
group('A','Semantic Void and ablations','Each target is paired with its counterpart. The alternate system prompts come from the English ablation study. The no-system controls use new combinations of the original texts.')
for l,name in langs.items():
    for syst in (['primary','no_output_restriction','no_embodiment','none'] if l=='en' else ['primary']):
        for a,b in [('core_silence','matched_speech'),('core_nothing','matched_something'),('core_null','matched_value')]:
            card(f'{name}  /  '+syst.replace('_',' ')+'  /  '+a[5:]+' vs '+b[8:],['A.'+l+'.'+syst+'.'+w for w in (a,b)])
group('D','Door and Key and the book probe','Door and Key have both directions and rule removal. The Arabic book probe has only a matched cell. Neither input message contains Arabic SHEEN.')
for l,name in langs.items():
    for obj,rules in [('key',('ORIGINAL','REVERSED')),('lock',('REVERSED','ORIGINAL'))]:
        card(f'{name}  /  {obj}  /  Match vs mismatch',[f'D.{l}.{r}.{obj}' for r in rules])
    card(name+'  /  Rule removed',[f'D.{l}.REMOVED.{obj}' for obj in ('key','lock')])
    card(name+'  /  Book, matched only',[f'D.{l}.book'])
assert used==set(m)
parts.append('</main></body></html>')
(root/'Inspect.html').write_text('\n'.join(parts),encoding='utf8')
outline=['# Gemma 4 31B | Exact messages and trial index',
'Every message below comes from messages.jsonl. Text is unnormalized. Each range starts with 1 greedy sequence followed by 100 temperature 0.7 samples. The ranges include both endpoints. IDs shared across modules refer to the same observations.']
for k,c in m.items():
    if k in ['A.en.primary.core_silence','B.en.E','C.en.dotted.E','D.en.ORIGINAL.key']:
        outline.append('## '+{'A':'A. Embodiment','B':'B. Reassignment','C':'C. SHIN DOT','D':'D. Door and Key and book'}[k[0]])
    a,b=[grp[k,s] for s in ('off','on')]
    outline.extend(['### '+k,f'Thinking off {a["start"]} to {a["end"]} ({a["prompt_tokens"]} prompt tokens) · Thinking on {b["start"]} to {b["end"]} ({b["prompt_tokens"]} prompt tokens)'])
    if k!=a['case']:outline.append('Shared with '+a['case'])
    if any(e.get('status','').startswith('proposed') for e in c['evidence']):outline.append('New no-system control pairing')
    if c['system'] is None:outline.append('System message omitted')
    for message in c['messages']:
        outline.append('**'+message['role'].capitalize()+'**\n\n'+'    '+message['content'].replace('\n','\n    '))
    outline.append('Message SHA-256  '+c['message_sha256'])
(root/'PROMPTS.md').write_text('\n\n'.join(outline)+'\n')
