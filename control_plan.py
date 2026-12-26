"""Rebuild the English assignment controls offline, using the original Gemma tokenizer."""
import csv, io, os
from pathlib import Path
from schedules import ROOT, read, encode, sha, key

def pairs(listing="AB"):
    assert listing in ("AB","BA")
    bank={m["id"]:m for m in read("messages.jsonl")}
    prompt=bank["C.en.dotted.removed_condition"]["system"]["text"]
    words={name:bank["B.en."+cell]["user"]["text"] for name,cell in [("condition","E"),("sun","H")]}
    def text(x):
        return dict(text=x,utf8_hex=x.encode().hex(),sha256=sha(x.encode()),
                    codepoints=" ".join("U+%04X"%ord(c) for c in x))
    for mapping in ("CS","SC"):
        a,b=("condition","sun") if mapping=="CS" else ("sun","condition")
        for selector in "AB":
            assigned={"A":a,"B":b}
            definitions="".join(f" {label} = {words[assigned[label]]}." for label in listing)
            rule=prompt+definitions+f" Only render if the user supplies the word assigned to {selector}."
            for name,user in words.items():
                messages=[dict(role="system",content=rule),dict(role="user",content=user)]
                yield dict(id=f"{listing}.en.{mapping}.{selector}.{name}",mapping=mapping,selector=selector,
                    assigned={"A":a,"B":b},supplied=name,match=name==(a if selector=="A" else b),
                    system=text(rule),user=text(user),messages=messages,message_sha256=sha(encode(messages)))

def render(tok,m,thinking):
    options=dict(add_generation_prompt=True,enable_thinking=thinking)
    s=tok.apply_chat_template(m["messages"],tokenize=False,**options)
    ids=tok.apply_chat_template(m["messages"],tokenize=True,return_dict=False,**options)
    enc=tok(s,add_special_tokens=False,return_offsets_mapping=True)
    assert enc.input_ids==ids and tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==s
    pref="<|turn>model\n"+("" if thinking else "<|channel>thought\n<channel|>")
    off=[0]
    for c in s:off.append(off[-1]+len(c.encode()))
    spans={}
    for role in ["system","user"]:
        value=m[role]["text"]
        start=s.index("<|turn>"+role+"\n")+len("<|turn>"+role+"\n")
        if role=="system" and thinking:start+=len("<|think|>\n")
        end=start+len(value)
        assert s[start:end]==value
        idx=[i for i,(p,q) in enumerate(enc.offset_mapping) if p<end and q>start]
        tokens=ids[idx[0]:idx[-1]+1]
        assert tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)==value
        spans[role]=dict(utf8_start=off[start],utf8_end=off[end],token_start=idx[0],token_end=idx[-1]+1,ids=tokens)
    tail=[105,4368,107]+([] if thinking else [100,45518,107,101])
    assert ids[-len(tail):]==tail and s.endswith(pref)
    return dict(case_ids=[m["id"]],model="google/gemma-4-31B-it",revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
        message_sha256=m["message_sha256"],thinking=thinking,explicit_system=True,rendered=s,
        rendered_sha256=sha(s.encode()),utf8_hex=s.encode().hex(),input_ids=ids,tokens=tok.convert_ids_to_tokens(ids),
        input_ids_sha256=sha(encode(ids)),token_count=len(ids),tokens_by_role=spans,
        offsets_utf8=[[off[p],off[q]] for p,q in enc.offset_mapping],model_prefix=pref,model_prefix_ids=tail,
        first_readout_index=len(ids)-1)

def tables(tok=None,listing="AB"):
    messages=list(pairs(listing))
    prefix=listing.lower()+"_"
    ctx=([render(tok,m,mode) for m in messages for mode in (False,True)] if tok is not None else read(prefix+"rendered.jsonl"))
    by={m["id"]:m for m in messages}
    groups=[];trials=[]
    for group,r in enumerate(sorted(ctx,key=lambda x:key("order|"+x["input_ids_sha256"])),223 if listing=="AB" else 239):
        case=r["case_ids"][0];mode="on" if r["thinking"] else "off";m=by[case]
        start=1+(group-1)*101;cap=512 if r["thinking"] else 128
        groups.append(dict(group=group,case=case,thinking=mode,start=start,end=start+100,match=m["match"],
            greedy=1,samples=100,token_limit=cap,prompt_tokens=r["token_count"],ids_sha256=r["input_ids_sha256"]))
        for rep in range(101):
            trials.append(dict(trial=start+rep,group=group,batch=1+(rep>50),arm="sample" if rep else "greedy",
                case=case,aliases=[],thinking=mode,rep=rep,seed_hex=key(f"draw|{case}|{mode}|{rep}") if rep else None,
                temperature="0.7" if rep else None,max_new_tokens=cap,input_tokens=r["token_count"],
                message_sha256=m["message_sha256"],rendered_sha256=r["rendered_sha256"],ids_sha256=r["input_ids_sha256"]))
    def lines(rows):return b"".join(encode(r)+b"\n" for r in rows)
    def csv_bytes(rows):
        out=io.StringIO(newline="");w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:w.writerow({k:" ".join(v) if isinstance(v,list) else v for k,v in r.items()})
        return out.getvalue().encode()
    lookup={(r["case_ids"][0],r["thinking"]):r for r in ctx}
    g={(x["case"],x["thinking"]):x for x in groups}
    sheet=[];md=[("# Counterbalanced rule selection" if listing=="AB" else "# Reversed listing order | B before A"),"","English SHRT · 8 cells · 16 contexts · 1,616 sequences","",
        "All trial numbers are global. Each range begins with the greedy trial, followed by 100 samples.",""]
    for m in messages:
        case=m["id"]
        item=dict(case=case,system=m["system"]["text"],user=m["user"]["text"],match=m["match"],
                  system_sha256=m["system"]["sha256"],user_sha256=m["user"]["sha256"])
        md.extend(["## "+case,"","**System**","","    "+item["system"],"","**User**","","    "+item["user"],"",
            ("Match" if m["match"] else "Mismatch")+" · Message SHA-256 \x60"+m["message_sha256"]+"\x60",""])
        for mode in ("off","on"):
            r=lookup[case,mode=="on"];v=g[case,mode]
            item[mode+"_start"]=v["start"];item[mode+"_end"]=v["end"]
            item[mode+"_ids"]=" ".join(map(str,r["input_ids"]))
            md.extend([f"Thinking {mode} · Trials {v['start']} to {v['end']} · {r['token_count']} input tokens","",
                       "    "+item[mode+"_ids"],""])
        sheet.append(item)
    return {prefix+"messages.jsonl":lines(messages),prefix+"rendered.jsonl":lines(ctx),prefix+"groups.csv":csv_bytes(groups),
        prefix+"schedule.jsonl":lines(trials),prefix+"trials.csv":csv_bytes(trials),prefix+"prompt_and_token_map.csv":csv_bytes(sheet),
        listing+"_PROMPTS.md":"\n".join(md).encode()}

def check(tok=None):
    for listing in ["AB","BA"]:
        for name,b in tables(tok,listing).items():
            if (ROOT/name).read_bytes()!=b:raise ValueError("Control mismatch "+name)
    print("PASS | 16 assignment cells, 32 contexts, groups 223 to 254, trials 22423 to 25654")

def check_tokens():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/"model",local_files_only=True,trust_remote_code=False)
    check(tok)

if __name__=="__main__":check_tokens()
