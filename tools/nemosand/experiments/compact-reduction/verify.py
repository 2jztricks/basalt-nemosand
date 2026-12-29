"""Recalculate pooled throughput and compare token and forced-score digests."""
import csv
from collections import defaultdict
from pathlib import Path
if not __debug__:
    raise RuntimeError("Enable assertions for the checks")
rows=list(csv.DictReader(Path(__file__).with_name('requests.csv').open()))
ref={}
groups=defaultdict(list)
assert len({r['scores_hash'] for r in rows})==1
for r in rows:
    k=(r['case'],r['seed'])
    pair=(r['input_hash'],r['token_hash'])
    assert ref.setdefault(k,pair)==pair
    assert r['tokens']=='1200' and r['mode']==r['tag'][-1]
    groups[r['build'],r['slots'],r['mode']].append(r)
assert len(ref)==6
for (build,slots,mode),group in sorted(groups.items()):
    assert len(group)==12 and len({r['tier'] for r in group})==1
    assert len({(r['slots'],r['tier'],r['binary']) for r in rows if r['build']==build})==1
    assert set(r['mode'] for r in rows if r['build']==build)=={'0','1','2'}
    for tag in {r['tag'] for r in group}:
        part=[r for r in group if r['tag']==tag]
        assert len(part)==6 and set(ref)=={(r['case'],r['seed']) for r in part}
    for case in ('conv','prose',''):
        a=[r for r in group if case in r['case']]
        tokens,ms,passes,verify,tail,ok,n=[sum(float(r[col]) for r in a) for col in
            'tokens ms passes verify_ms tail_ms accepted offered'.split()]
        print(f"R{build} slots {slots} mode {mode} {case or 'pooled'}  {len(a)} requests  "
              f"{tokens*1000/ms:.3f} t/s  {tokens/passes:.3f} tokens/pass  "
              f"{ms/passes:.3f} ms total  {verify/passes:.3f} verify  {tail/passes:.3f} tail  "
              f"{100*ok/n:.2f}% acceptance")
prior=list(csv.DictReader(Path(__file__).parent.parent.joinpath('cooperative-grid','requests.csv').open()))
for r in prior:
    assert ref[r['case'],r['seed']]==(r['input_hash'],r['token_hash'])
    assert r['scores_hash']==rows[0]['scores_hash']
for case in ('sample-conv','sample-prose'):
    a=[r for r in prior if r['case']==case and r['mode']=='2']
    assert len(a)==6
    print(case,'R51 historical',round(1000*sum(int(r['tokens']) for r in a)/sum(float(r['decode_ms']) for r in a),3))
