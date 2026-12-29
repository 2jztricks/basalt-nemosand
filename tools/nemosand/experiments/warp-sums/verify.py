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
g=read('generated');supplied=read('supplied');audit=read('accuracy');digest=read('checksums')
assert all(int(t['rows'])==1192 for t in digest)
identical(digest,['round'],['binary_sha256'])
identical([dict(t,seed=3 if t['tag'][3]=='t' else 1) for t in digest],['seed'],['scores_sha256'])
identical(g,['task','seed'],['tokens','token_sha256'])
identical(g,['round','task','seed','order'],['helper','windows','w1','w2','w3','w4','w5to8','w9to32'])
identical(supplied,['round','task','seed','width'],['positions','passes','ids_sha256','helper'])
assert all(int(t['unequal_bits'])==0 and int(t['fp32_values'])>0 for t in audit)
for r in read('summary'):
    raw=r['unit']=='decode tokens/s'
    xs=g if raw else supplied
    def val(v):
        def match(t):
            if t['round']!=r['round'] or t['variant']!=v:return False
            if raw:return r['task']==t['task'] or r['task']=='conv+prose' and t['task'].startswith('sample-')
            lo,hi=map(int,r['task'].split('-'))
            return lo<=int(t['width'])<=hi
        grp=list(filter(match,xs));assert len(grp)==int(r['n_per_arm'])
        ms=sum(float(t['ms']) for t in grp)
        rate=1000*sum(int(t['tokens']) for t in grp)/ms if raw else ms/sum(int(t['passes']) for t in grp)
        return rate,ms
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
print('Verified',len(g),'generations,',sum(int(t['tokens']) for t in g),'generated tokens,',len(digest),'score files,',len(supplied),'supplied sequences.')
print(sum(int(t['fp32_values']) for t in audit),'FP32 checks reported.')
if (p/'extended.csv').exists():
    e=read('extended')
    assert len(e)==28
    assert {t['rows_per_warp'] for t in e}=={'0','8'}
    identical(e,['case','seed'],['prompt','generated','helper','finish','input_sha256','output_sha256','binary_sha256','scores_sha256'])
    assert {t['binary_sha256'] for t in e}=={t['binary_sha256'] for t in digest if t['round']=='77'}
    assert {t['scores_sha256'] for t in e}=={t['scores_sha256'] for t in digest if t['tag']=='p03r0' and t['round']=='77'}
    for t in e:
        if t['case']=='long':
            assert int(t['prompt'])==261888 and int(t['generated'])==76 and t['output_sha256']=='00e0e38947dbede0196ca0718b9ae62fb194fb970b8335007d63261395f7d836'
        if t['case']=='long-chat':assert int(t['prompt'])==260888 and int(t['generated'])==1200
        if t['case'].startswith('sample'):assert t['finish']=='stop'
    for k in read('extended-summary'):
        rr=[t for t in e if t['rows_per_warp']==k['rows_per_warp'] and (t['case']==k['case'] or k['case']=='hold-' and t['case'].startswith('hold-'))]
        assert len(rr)==int(k['n']) and sum(int(x['generated']) for x in rr)==int(k['tokens'])
        assert abs(float(k['tps'])-1000*int(k['tokens'])/sum(float(x['decode_ms']) for x in rr))<.00051
    print('Extended checks passed for all 14 matched pairs.')
