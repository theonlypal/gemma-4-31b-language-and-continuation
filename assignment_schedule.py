"""Frozen transfer tests at the sites selected independently by the English E/G scans."""
import csv
import io
from itertools import product
from schedules import ROOT, encode, key

MODES = ('off', 'natural', 'fixed_match', 'fixed_mismatch')
ROLES = ('selected_residual', 'control_residual', 'selected_head', 'control_head')
METHODS = ['clean','self','swap','same','norm','previous']

def jobs():
    i = 0
    for arm, order, mapping, supplied, selector in product(
            MODES, ('AB','BA'), ('CS','SC'), ('condition','sun'), 'AB'):
        other = 'B' if selector == 'A' else 'A'
        r = f'{order}.en.{mapping}.{selector}.{supplied}'
        d = f'{order}.en.{mapping}.{other}.{supplied}'
        s = f'{order}.en.{mapping[::-1]}.{other}.{supplied}'
        match = mapping['AB'.index(selector)] == supplied[0].upper()
        pos, neg = (r,d) if match else (d,r)
        anchor = {'off':'off', 'natural':None,
                  'fixed_match':pos, 'fixed_mismatch':neg}[arm]
        def tag(k):
            return k + '@' + (anchor or k)
        for role in ROLES:
            i += 1
            yield dict(slot=i, arm=arm, listing=order, mapping=mapping, user=supplied,
                       selector=selector, match=match, role=role, recipient=r, donor=d,
                       same=s, anchor=anchor, rows=METHODS,
                       inputs=dict(recipient=tag(r),donor=tag(d),same=tag(s)),
                       norm_seed=key('assignment|norm|'+str(i)))

def tables():
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    w.writerow('slot arm listing mapping user selector match role recipient donor same anchor rows norm_seed'.split())
    b=bytearray()
    for j in jobs():
        b.extend(encode(j)+b'\n')
        w.writerow([j[k] for k in ('slot','arm','listing','mapping','user','selector','match','role')]+
                   [j['inputs'][k] for k in ('recipient','donor','same')]+
                   [j['anchor'],' '.join(j['rows']),j['norm_seed']])
    return {'assignment_schedule.jsonl':bytes(b),'assignment_schedule.csv':buf.getvalue().encode()}

if __name__=='__main__':
    from schedules import sha
    for name,data in tables().items():
        if data != (ROOT/name).read_bytes():
            raise SystemExit('Schedule mismatch '+name)
        print(name,sha(data))
