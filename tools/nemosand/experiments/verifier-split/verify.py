"""Recompute every short-test rate from exported counters. No model or prompts needed."""
import csv
from pathlib import Path
if not __debug__:raise SystemExit('Run with Python assertions enabled')
base=Path(__file__).parent
def read(n):
    with open(base/n,newline='') as f:return list(csv.DictReader(f))
def speed(x):
    return sum(int(a['generated']) for a in x)*1000/sum(float(a['decode_ms']) for a in x)
def close(a,b,tol=0.00051):assert abs(float(a)-float(b))<tol,(a,b)
def check(exp):
    rr=read(exp+'-pairs.csv')
    ss=read(exp+'-summary.csv')
    loads=read(exp+'-loads.csv')
    index={(z['tag'],z['ordinal']):z for z in rr}
    assert len(index)==len(rr) and len(rr)==len(loads)*6
    m={z['tag']:z for z in loads}
    for l in loads:
        ref=m[l['tag'][:-1]+'0']
        assert l['helper']==ref['helper'] and l['score_hash']==ref['score_hash'] and int(l['score_lines'])==1192
    for z in rr:
        assert int(z['generated'])==1200
        ref=index[z['tag'][:-1]+'0',z['ordinal']]
        for k in ('token_sha256','input_sha256','windows','case','seed','prompt_tokens','generated'):
            assert z[k]==ref[k]
        close(z['change_pct'],100*(float(ref['decode_ms'])/float(z['decode_ms'])-1))
    for row in ss:
        x=[r for r in rr if r['mode']==row['mode'] and (row['task']=='all' or r['case']=='sample-'+row['task'])]
        y=[index[r['tag'][:-1]+'0',r['ordinal']] for r in x]
        assert len(x)==int(row['n'])
        assert sum(int(z['generated']) for z in x)==int(row['tokens'])
        close(speed(x),row['tps'])
        close(100*(speed(x)/speed(y)-1),row['vs_control_pct'])
        close(sum(float(z['verify_total_ms']) for z in x)/sum(int(z['windows']) for z in x),row['verify_ms'])
        if row['task']=='all':print(exp,row['mode'],len(x),'replies',round(speed(x),2),'tok/s',row['vs_control_pct'],'%')
    return len(rr)
def check_extra():
    p=base/'extended.csv'
    if not p.exists():return
    rows=read(p.name)
    for x in rows:
        assert x['score_hash_ref']==x['score_hash_test'] and x['token_sha256_ref']==x['token_sha256_test']
        assert x['input_ref']==x['input_test']
        for k in ('ref','test'):
            close(x['rate_'+k],int(x['tokens'])*1000/float(x['decode_ms_'+k]))
    print(len(rows),'extended pairs,',sum(int(r['tokens']) for r in rows),'token IDs per side')
if __name__=='__main__':
    runs=sum(check(f.name.split('-')[0]) for f in sorted(base.glob('heads*-summary.csv')))
    assert runs
    audit=read('audit.csv')
    assert all(int(x['score_rows'])==1192 for x in audit)
    assert len({x['binary'] for x in audit if x['build']=='86' and x['arm']=='0'})<=1
    assert len({x['binary'] for x in audit if x['build']=='86' and x['arm']=='1'})<=1
    for order in ["r","t","l","q"]:
        assert len({x['score_hash'] for x in audit if x['tag'][3]==order})<=1
    for a in audit:
        if a['build']=='86' and a['arm']=='1':
            assert [int(a[k]) for k in ('admit','feed','single_mask','quarter_mask')]==[3,0,1,0]
    assert sum(int(x['replies']) for x in audit if x['sample']=='paired')==runs
    print(len(audit),'successful loads,',sum(int(x['matched_ids']) for x in audit),'matched output IDs including repeat trials')
    check_extra()
    print('Verified',runs,'short request records')
