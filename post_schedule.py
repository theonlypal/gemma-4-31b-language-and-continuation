"""Deterministic last-thought-token intervention plan. No inference."""
import csv, io
from schedules import ROOT, read, encode, sha

ARMS = ('natural', 'fixed_match', 'fixed_mismatch')
STAGES = ('discovery','reversal','validation','unrelated')
def trace(case, history):
    return case + '@' + history

def jobs():
    original = read('causal_schedule.jsonl')
    active = {}
    for j in original:
        if j['stage'] == 'validation':
            r,d = j['recipient'], j['donor']
            active[r] = (r,d) if r.endswith(('.E','.H','.ORIGINAL.key','.REVERSED.lock')) else (d,r)
    n = 0
    for stage in STAGES:
        for arm in ARMS:
            for j in original:
                if j['stage'] != stage:
                    continue
                n += 1
                r,d,s = j['recipient'],j['donor'],j['same']
                if arm == 'natural':
                    owner = None
                elif stage == 'unrelated':
                    owner = r
                else:
                    owner = active[r][int(arm == 'fixed_mismatch')]
                at = lambda c: trace(c,owner or c) if c else None
                yield dict(slot=n, arm=arm, anchor=owner, **j,
                           inputs=dict(recipient=at(r), donor=at(d), same=at(s)))

def cases():
    return sorted({k for j in read('causal_schedule.jsonl') for k in
                   (j['recipient'],j['donor'],j['same']) if k})

def tables():
    out=io.StringIO(newline='')
    w=csv.writer(out,lineterminator='\n')
    w.writerow('slot arm stage source_job recipient donor same location layer head rows'.split())
    b=bytearray()
    for j in jobs():
        b.extend(encode(j)+b'\n')
        w.writerow([j['slot'],j['arm'],j['stage'],j['job'],*j['inputs'].values(),
                    j['site'],j['layer'],j['head'],' '.join(j['rows'])])
    return {'post_schedule.jsonl':bytes(b),'post_schedule.csv':out.getvalue().encode()}

if __name__ == '__main__':
    for name,b in tables().items():
        if (ROOT/name).read_bytes()!=b:
            raise SystemExit('Schedule mismatch: '+name)
        print(name,sha(b))
