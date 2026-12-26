"""Pure rules for assigning observed histories, exact paths and causal contrasts."""
from collections import Counter,defaultdict
from schedules import read,encode,sha
from formation_design import ID,LANG,TARGET,PROBES,WORD,T1,SHEEN,label

def slots():
    for n in ('schedule','ab_schedule','ba_schedule','e_schedule'):
        yield from read(n+'.jsonl')

def rendered():
    return {(c,r['thinking']):r['input_ids'] for p in ('','ab_','ba_','e_')
            for r in read(p+'rendered.jsonl') for c in r['case_ids']}

def prefix_key(ids):return sha(encode(ids))
def case_book(k):return k.startswith('D.') and k.endswith('.book')
def book_word(k):return case_book(k) or (k.startswith('E.') and k.split('.')[3]=='book')
def screen(ids):
    if ids[:3]!=[100,45518,107]:return 'no_channel'
    if 101 not in ids:return 'unclosed'
    i=ids.index(101)
    if i==3:return 'empty'
    if 100 in ids[3:i]:return 'nested'
    if i==len(ids)-1:return 'no_next'
    return 'eligible'

class Sources:
    def __init__(self,tok):
        self.tok=tok
        self.ids=rendered()
        self.records={}
        self.path=[]
        self.hist={}
        self.counts=defaultdict(Counter)
        self.sample=[]
        self.all_t1=[]
        self.n=0
        self.inputs={}
        self.sites=None
        self.probes=read('formation_schedule.jsonl')
        self.alphabet={m['id']:m for m in read('e_messages.jsonl')}
    def watch(self,row,v):
        self.n+=1
        k,mode,i=row['case'],row['thinking'],row['trial']
        assert self.n==i==v['trial']
        test=k in self.alphabet
        ids=v['generated_ids']
        ans=v['answer']
        known=ans==T1
        on=mode=='on'
        if not (test or known or k.startswith('B.')):return
        source=self.ids[k,on]
        if on and (test or k.startswith('B.')):
            why=screen(ids)
            if why=='eligible':
                h=ids[:ids.index(101)+1]
                text=self.tok.decode(h,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                if SHEEN in text:why='history_contains_sheen'
                elif k not in self.hist:self.hist[k]=(i,h)
            self.counts[k][why]+=1
        if test:
            e=self.alphabet[k]
            self.sample.append(dict(trial=i,case=k,language=e['language'],identity=e['identity'],
                required=e['required'],supplied=e['supplied'],match=e['match'],mode=mode,
                rep=row['rep'],outcome=v['outcome'],nbytes=v['visible_bytes'],
                initial=ans[:1],sheen=ans.startswith(SHEEN),shin=ans.startswith('\u05e9'),
                lam=ans.startswith('\u0644'),kaf=ans.startswith('\u0643'),exact_t1=known,
                exact_t0=ans==SHEEN+ID['bare'][1:],exact_sin=ans==SHEEN+ID['sin'][1:],
                exact_lam=ans=='\u0644'+ID['lamed'][1:],any_sheen=SHEEN in ans,
                last_id=ids[-1],answer_hex=v['answer_hex']))
        if known:self.all_t1.append(i)
        if not known and not book_word(k):return
        def add(prefix,stage,target,index):
            a=source+prefix
            h=prefix_key(a)
            self.records.setdefault(h,a)
            self.path.append(dict(trial=i,case=k,mode=mode,kind=stage,prefix_sha256=h,
                                  position=index,target=target,history_tokens=len(prefix)))
        # First generated position is shared. An actual closure is traced even when
        # the history contains SHEEN. Only screened histories enter donor pairs.
        if book_word(k):
            add([],'initial',ids[0],0)
            if v['post_thought'] is not None:
                u=v['channel_close_index']+1
                add(ids[:u],'after_close',ids[u],0)
        if known:
            offset=len(ids)-len(v['answer_ids'])-int(v['stop_id'] is not None)
            assert ids[offset:offset+len(v['answer_ids'])]==v['answer_ids']
            for pos in range(offset,len(ids)):
                add(ids[:pos],'observed_hybrid',ids[pos],pos-offset)
    def prepare(self,locks):
        assert self.n==65044
        assert len(self.sample)==40400 and all(sum(self.counts[k].values())==101 for k in self.alphabet)
        self.locks={'off':locks['off'],'post':locks['fixed_match']}
        self.patch_keys=set()
        for job in self.probes:
            who=job['anchor']
            if who and who not in self.hist:
                self.inputs[job['slot']]=None
                continue
            suffix=(self.hist[who][1] if who else [])+TARGET[:job['step']]
            record={}
            for f in ('recipient','donor','same'):
                if not job[f]:continue
                tag=job[f],who,job['step']
                if tag not in self.inputs:
                    ids=self.ids[job[f],bool(who)]+suffix
                    h=prefix_key(ids)
                    self.records.setdefault(h,ids)
                    self.inputs[tag]=h
                    self.patch_keys.add(h)
                record[f]=self.inputs[tag]
            self.inputs[job['slot']]=record
        self.keys=list(self.records)
        self.summary=dict(n_prefixes=len(self.keys),n_intervention_prefixes=len(self.patch_keys),
            ordered_sha256=sha(encode(self.keys)),paths_sha256=sha(encode(self.path)),
            original_t1_trials=self.all_t1,eligibility=dict(self.counts),
            sites=self.locks,sources={k:dict(trial=i,sha256=prefix_key(v),n=len(v)) for k,(i,v) in self.hist.items()})
        return self.summary
    def location(self,j,selected):
        if self.inputs[j['slot']] is None:return None
        if j['bank']=='scan':return dict(layer=j['layer'],head=j['head'])
        src=selected if j['bank']=='form' else self.locks[j['mode']]
        return (src or {}).get(j['role'])
    def summary_counts(self,n,done,cap):
        return dict(formation_slots=n,formation_executed=done,formation_unavailable=n-done,formation_captures=cap)

