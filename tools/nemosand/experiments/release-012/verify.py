"""Recompute the aggregate figures from public counters and compare stored hashes."""
from pathlib import Path
import csv,math,hashlib
if not __debug__: raise RuntimeError("Run with assertions enabled")
root=Path(__file__).parent
def read(n):
    with (root/(n+'.csv')).open() as f:
        return list(csv.DictReader(f))
checks={r['tag']:r for r in read('quality')}
samples=read('requests')
summary=read('summary')
assert len(samples)==24 and len(summary)==18
for tag in ['p08r0','p08r1','p09t1','p09t0']:
    q=checks[tag]
    assert q['score_rows']==q['rows_identical']==q['top1_identical']=='1192'
    assert q['score_sha256']==q['reference_sha256']
    assert len({r['helper_slots'] for r in checks.values() if r['tag'].startswith(('p08','p09'))})==1
    assert len([r for r in samples if r['tag']==tag])==6
for arm in '01':
    assert len({checks[tag]['binary_sha256'] for tag in ('p08r'+arm,'p09t'+arm)})==1
assert checks['p08r0']['binary_sha256']!=checks['p08r1']['binary_sha256']
digests={}
for r in samples:
    k=(r['task'],r['seed'])
    assert r['output_sha256']==digests.setdefault(k,r['output_sha256'])
    assert r['identical']=='1' and r['tokens']=='1200'
    assert abs(float(r['tps'])-1200000/float(r['decode_ms']))<.001
assert len(digests)==6
for r in summary:
    arm='0' if r['build']=='R67' else '1'
    x=[a for a in samples if a['tag'][-1]==arm and (r['order']=='both' or a['tag'][3]==r['order'])
       and (r['task']=='pooled' or a['task']==r['task'])]
    def total(k):return sum(float(a[k]) for a in x)
    n=total('tokens')
    w=total('passes')
    ms=total('decode_ms')
    v=total('verification_ms')
    assert len(x)==int(r['runs']) and n==int(r['tokens']) and math.isclose(ms,float(r['ms']),abs_tol=.001)
    for name,value in [('tps',n*1000/ms),('tokens_per_pass',n/w),('ms_per_pass',ms/w),
                       ('verify_ms_per_pass',v/w),('other_ms_per_pass',(ms-v)/w)]:
        assert abs(float(r[name])-value)<.0001
    if r['order']=='both':
        print(r['build'],r['task'],round(n*1000/ms,2))
for tag in ['p01r1','p02r1']:
    assert checks[tag]['rows_identical']=='1184' and checks[tag]['top1_identical']=='1189'
assert checks['p07b1']['score_sha256']==checks['p03b0']['score_sha256']
if (root/'extended.csv').exists():
    x=read('extended')
    for r in x:
        assert int(r['identical'])==int(r['output_sha256']==r['earlier_sha256'])
        assert abs(float(r['tps'])-int(r['tokens'])*1000/float(r['decode_ms']))<.001
    print('Extended exact pairs',sum(int(r['identical']) for r in x),'of',len(x))
print('Checked 28,800 generated IDs by digest across 24 replies in four loads.')
assert checks['p12b1']['rows_identical']=='4' and checks['p12b1']['top1_identical']=='7'
assert checks['p12b1']['binary_sha256']==checks['p07b1']['binary_sha256']==checks['p08r1']['binary_sha256']
if (root/'held-repeat.csv').exists():
    holds=read('held-repeat')
    assert len(holds)==32
    greedy={a['task']:a['output_sha256'] for a in read('extended') if a['task'].startswith('hold-')}
    assert len(greedy)==8
    for a in holds:
        assert a['output_sha256']==greedy[a['task']]
        assert a['score_sha256']==checks['p10q1']['score_sha256']
        assert a['binary_sha256']==checks['p08r'+a['tag'][-1]]['binary_sha256']
    for i,build in enumerate(['R67','0.12 port']):
        ss=[a for a in holds if a['tag'][-1]==str(i)]
        assert len(ss)==16 and len({(a['tag'],a['task']) for a in ss})==16
        print(build,'held-out tok/s',round(1000*sum(int(a['generated']) for a in ss)/sum(float(a['decode_ms']) for a in ss),2))
