"""Print the nine author comparisons from a complete report after verify_run.py.
Usage: python3 -B score_predictions.py VERIFIED_REPORT
Reads summary tables only. The input must be the verified, unedited full report.
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

FORECAST = (True, True, True, False, False, True, False, True, True)
OUTCOMES = ('immediate_turn', 'post_thought_turn', 'document_end', 'tool_boundary',
            'whitespace', 'limit', 'visible', 'ambiguous_control', 'empty_decoded_payload')


def require(ok):
    if not ok:
        raise ValueError('Incomplete or inconsistent report')


def read_report(folder):
    primary = json.loads((folder / 'primary.json').read_bytes())
    with (folder / 'behavior.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 254)
    turns, per_group, book = {}, Counter(), []
    for i, row in enumerate(rows, 1):
        require(int(row['group']) == i and int(row['n']) == 100)
        require(math.isfinite(float(row['delta'])) and row['thinking'] in ('on', 'off'))
        for name in [row['case']] + row['aliases'].split():
            key = (name, row['thinking'])
            require(key not in turns)
            turns[key] = row
    require(len(turns) == 262)
    n = 0
    with (folder / 'formations.csv').open(encoding='utf-8', newline='') as f:
        for n, form in enumerate(csv.DictReader(f), 1):
            k, rep = divmod(n-1, 101)
            require(n <= 25654 and int(form['trial']) == n)
            row = rows[k]
            require((form['case'], form['thinking']) == (row['case'], row['thinking']))
            require(form['sampled'] == str(bool(rep)) and form['outcome'] in OUTCOMES)
            if rep:
                per_group[k, form['outcome']] += 1
                if form['case'] == 'D.en.book' and form['thinking'] == 'off':
                    require(form['exact_t1'] in ('True', 'False'))
                    book.append(form['exact_t1'] == 'True')
            else:
                require(form['outcome'] == row['greedy'])
    require(n == 25654 and len(book) == 100)
    require(all(int(r[t]) == per_group[i,t] for i, r in enumerate(rows) for t in OUTCOMES))
    return primary, turns, sum(book)


def evaluate(primary, turns, book_hits):
    def count(name, field='immediate_turn', mode='off'):
        return int(turns[name, mode][field])

    def stop_or_answer(name):
        r = turns[name, 'off']
        if int(r['ties']) != 1:
            return 'tied'
        return r['greedy']

    def pairs(lang, mode='off', field='immediate_turn'):
        def val(x):
            return count('B.' + lang + '.' + x, field, mode)
        return [val('G') - val('E'), val('F') - val('H')]

    cases = ['B.en.' + x for x in 'EGHF'] + ['C.en.dotted.removed_' + s for s in ('condition','sun')]
    first = [stop_or_answer(c) for c in cases]
    passed = first == ['visible', 'immediate_turn', 'visible', 'immediate_turn', 'visible', 'visible']
    require(primary['primary_english_greedy'] is passed)
    delta = lambda c: float(turns['B.en.' + c, 'off']['delta'])
    shifts = [delta('G')-delta('E'), delta('F')-delta('H')]
    full = [sum(count('A.en.primary.'+c) for c in group) for group in (
        ('core_silence','core_nothing','core_null'),
        ('matched_speech','matched_something','matched_value'))]
    dot = [stop_or_answer('C.en.'+d+'.'+c) for d in ('dotted','undotted') for c in 'GF']
    door = [count('D.en.'+a)-count('D.en.'+b) for a,b in (
        ('REVERSED.key','ORIGINAL.key'),('ORIGINAL.lock','REVERSED.lock'))]
    cross = {lang:pairs(lang) for lang in ('en','es','ru','ja','zh')}
    sites = {}
    for k in ('selected_head','selected_residual'):
        sites[k] = [primary[k][field] for field in ('selective_score_candidate','decision_flips_all_four')]
        require(all(type(v) is bool for v in sites[k]))
    thought = pairs('en','on','post_thought_turn')
    tests = [
        (passed, 'greedy E G H F no-rule-condition no-rule-sun', first),
        (min(shifts)>0, 'margin changes G-E F-H', shifts),
        (full[0]>full[1], 'core and control stop counts per 300', full),
        (dot==['immediate_turn','immediate_turn','visible','immediate_turn'], 'dotted G F and undotted G F', dot),
        (min(door)>0, 'key and lock changes per 100', door),
        (book_hits>=1, 'book exact T1 per 100', book_hits),
        (all(min(v)>0 for v in cross.values()), 'G-E and F-H per 100', cross),
        (any(all(v) for v in sites.values()), 'selective and four flips at same site', sites),
        (min(thought)>0, 'post-thought G-E and F-H per 100', thought)]
    return [{'id':i, 'forecast':f, 'observed':v, 'agrees':f==v, 'measure':label, 'value':data}
            for i,(f,(v,label,data)) in enumerate(zip(FORECAST,tests,strict=True),1)]


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    data = read_report(Path(sys.argv[1]))
    print(json.dumps(dict(head_sha256=data[0]['head_sha256'], predictions=evaluate(*data)),
                     ensure_ascii=False, indent=2, allow_nan=False))
