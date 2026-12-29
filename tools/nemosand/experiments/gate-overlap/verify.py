"""Recompute rates, checks of the digests and speed budgets using only the CSV files."""
import csv
from pathlib import Path
if not __debug__:raise SystemExit('enable assertions')
p=Path(__file__).parent
def read(name):return list(csv.DictReader((p/(name+'.csv')).open()))
def out(name,rows):
    with (p/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def identical(items,keys,fields):
    seen={}
    for t in items:
        k=tuple(t[a] for a in keys)
        row=tuple(t[a] for a in fields)
        assert row==seen.setdefault(k,row),(k,row)
g=read('generated');digest=read('checksums')
assert all(int(t['rows'])==1192 for t in digest)
identical(digest,['round'],['binary_sha256'])
identical([dict(t,seed=3 if t['tag'][3]=='t' else 1) for t in digest],['seed'],['scores_sha256'])
identical(g,['task','seed'],['tokens','token_sha256'])
identical(g,['round','task','seed','order'],['helper','windows','w1','w2','w3','w4','w5to8','w9to32'])
for r in read('summary'):
    assert r['unit']=='decode tokens/s'
    def val(v):
        def match(t):
            if t['round']!=r['round'] or t['variant']!=v:return False
            return r['task']==t['task'] or r['task']=='conv+prose' and t['task'].startswith('sample-')
        grp=list(filter(match,g));assert len(grp)==int(r['n_per_arm'])
        ms=sum(float(t['ms']) for t in grp)
        return 1000*sum(int(t['tokens']) for t in grp)/ms,ms
    x,a=val('reference');y,b=val(r['change'])
    assert abs(x-float(r['baseline']))<.000006 and abs(y-float(r['candidate']))<.000006
    assert abs(100*(a/b-1)-float(r['throughput_change_pct']))<.00006
budget=[]
for t in read('windows'):
    if t['task']=='struct' or t['width']!='1-32':continue
    passes=int(t['passes'])
    cost=float(t['decode_ms'])/passes
    verify=float(t['verify_ms'])/passes
    other=cost-verify
    outputs=int(t['tokens'])/passes
    for mult in [1,1.25,1.5,2,2.5,3]:
        ms=other+verify/mult
        budget.append(dict(round=t['round'],variant=t['variant'],task=t['task'],verify_factor=mult,observed_outputs_per_pass=round(outputs,4),measured_verify_ms=round(verify,5),other_ms=round(other,5),modeled_total_ms=round(ms,5),modeled_tps_same_outputs=round(1000*outputs/ms,2),needed_outputs_at_800=round(.8*ms,4)))
out('compound',budget)
print('Verified',len(g),'generations,',sum(int(t['tokens']) for t in g),'generated tokens,',len(digest),'score files.')
assert len(g)==24 and len(digest)==4
