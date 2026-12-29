"""Recompute the aggregate statistics and check consistency of the exported records."""
from pathlib import Path
from collections import defaultdict
import hashlib,csv
root=Path(__file__).resolve().parent
def read(n):
    with (root/(n+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def index(rows,*names):
    result={tuple(x[key] for key in names):x for x in rows}
    assert len(result)==len(rows)
    return result
def same(a,b,*names):
    for name in names:
        assert a[name]==b[name],(name,a[name],b[name])
def close(actual,expected,places=3):
    assert abs(float(actual)-expected)<0.50001*10**(-places),(actual,expected)
if not __debug__:
    raise RuntimeError("Run without -O")
if (root/'SHA256SUMS').exists():
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ')
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
loads=index(read('loads'),'build','tag')
plans=index(read('placements'),'build','tag','layer')
req=index(read('requests'),'build','tag','ordinal')
assert len(plans)==29*len(loads)
assert len(req)==sum(int(x['n']) for x in loads.values())
for (b,t),x in loads.items():
    ref=t[:-1]+'0'
    ctl=loads[b,ref]
    same(x,ctl,'n','helper_slots','forced_rows','score_sha256','generated')
    assert int(x['placement_checks'])>=2 and int(x['reused'])==0 and x['mode']==t[-1]
    assert x['same_ids']==x['same_scores']=='1' and int(x['forced_rows'])>0
    a=h=m=0
    for i in range(29):
        y=plans[b,t,str(i)]
        c=plans[b,ref,str(i)]
        assert y['base_primary']==c['primary'] and y['base_helper']==c['helper']
        same(y,c,'host_only')
        assert int(y['primary'])+int(y['helper'])+int(y['host_only'])==512
        assert min(int(y[k]) for k in ('primary','helper','host_only'))>=1
        if i==28: same(y,c,'primary','helper')
        a+=int(y['primary'])
        h+=int(y['helper'])
        m+=max(0,int(y['helper'])-int(c['helper']))
    assert a==2929 and h==int(x['helper_slots']) and m==int(x['exchanged'])
    batch=[]
    for i in range(int(x['n'])):
        y=req[b,t,str(i)]
        same(y,req[b,ref,str(i)],'input_sha256','case','seed','generated','token_sha256','prompt_tokens')
        assert float(y['decode_ms'])>0 and int(y['windows'])>0
        batch.append(y)
    for k in ('generated','windows'):
        assert sum(int(y[k]) for y in batch)==int(x[k])
short=read('summary')
groupkeys=set((b,x['mode']) for (b,t),x in loads.items() if t[3] in 'rt' and x['mode']!='0')
assert len(index(short,'build','mode','task'))==3*len(groupkeys)
for row in short:
    b=row['build']
    tags=[t for (engine,t),x in loads.items() if engine==b and x['mode']==row['mode'] and t[3] in 'rt']
    assert len(tags)==2 and {t[:4] for t in tags}=={'p01r','p02t'}
    sel=[x for (engine,t,i),x in req.items() if engine==b and t in tags and (row['task']=='all' or x['case']=='sample-'+row['task'])]
    ref=[req[b,x['tag'][:-1]+'0',x['ordinal']] for x in sel]
    total=lambda r,k:sum(float(x[k]) for x in r)
    count=int(total(sel,'generated'))
    assert count==int(row['ids']) and len(sel)==int(row['n'])
    assert int(row['wins'])==sum(float(a['decode_ms'])<float(c['decode_ms']) for a,c in zip(sel,ref))
    for group,key,prefix in [(sel,'candidate',''),(ref,'ref','ref_')]:
        close(row[key],1000*count/total(group,'decode_ms'))
        close(row[prefix+'verify_ms'],total(group,'verify_total_ms')/total(group,'windows'),4)
        assert int(row[prefix+'windows'])==total(group,'windows')
    close(row['gain_pct'],100*(total(ref,'decode_ms')/total(sel,'decode_ms')-1))
    close(row['prompt_change_pct'],100*(total(sel,'prompt_ms')/total(ref,'prompt_ms')-1))
    for tag in tags:
        sample=[a for a in sel if a['tag']==tag]
        control=[a for a in ref if a['tag']==tag[:-1]+'0']
        close(row[tag[:4]],100*(total(control,'decode_ms')/total(sample,'decode_ms')-1))
    if row['task']=='all':
        for k in ('cpu_mb','cpu_ms','wait_ms'):
            n=total([loads[b,t] for t in tags],k)
            d=total([loads[b,t[:-1]+'0'] for t in tags],k)
            close(row[k+'_change_pct'],100*(n/d-1))
print('Checked',len(loads),'engine loads,',len(req),'replies,',sum(int(r['generated']) for r in loads.values()),'output IDs by digest,',sum(int(r['forced_rows']) for r in loads.values()),'score rows by file digest and',len(short),'summary rows.')
if (root/'extended.csv').exists():
    extended=read('extended')
    for row in extended:
        b=row['build']
        def keep(x):
            if x['build']!=b or x['mode']!=row['mode'] or x['tag'][3] not in 'ql':return False
            if row['context']=='full':
                return x['case'].startswith('sample-') and (row['task']=='all' or x['case']=='sample-'+row['task'])
            if row['context']=='other':return x['case'].startswith('hold-')
            return row['context']==x['case']
        sel=[x for x in req.values() if keep(x)]
        ref=[req[b,x['tag'][:-1]+'0',x['ordinal']] for x in sel]
        assert int(row['n'])==len(sel)
        generated=total(sel,'generated')
        assert generated==int(row['ids'])
        for group,key,prefix in [(sel,'candidate',''),(ref,'ref','ref_')]:
            close(row[key],1000*generated/total(group,'decode_ms'))
            assert int(row[prefix+'windows'])==total(group,'windows')
            if row['context']=='full':
                close(row[prefix+'verify_ms'],total(group,'verify_total_ms')/total(group,'windows'),4)
        close(row['gain_pct'],100*(total(ref,'decode_ms')/total(sel,'decode_ms')-1))
        close(row['prompt_change_pct'],100*(total(sel,'prompt_ms')/total(ref,'prompt_ms')-1))
        if row['context']=='long-chat':
            assert len(sel)==1 and generated==1200 and int(sel[0]['prompt_tokens'])==260888
        if row['context']=='long':
            assert len(sel)==1 and int(sel[0]['prompt_tokens'])==261888
    print('Recomputed',len(extended),'extended comparisons.')
if (root/'draft-ranks.csv').exists():
    rank_tables={}
    for mode in ('0','1'):
        sizes=[int(plans['R101','p04l'+mode,str(i)]['primary']) for i in range(29)]
        slots=sorted((rank,i) for i,count in enumerate(sizes) for rank in range(count))
        counts=[0]
        for rank,i in slots:counts.append(counts[-1]+int(i==28))
        rank_tables[mode]=counts
    for entry in read('draft-ranks'):
        n=int(entry['slots'])
        assert int(entry['r86_planned'])==int(entry['r104_observed'])==rank_tables['0'][n]
        assert int(entry['r101_planned'])==rank_tables['1'][n]
    for entry in read('long-windows'):
        group=[x for (build,tag,_),x in req.items() if build==entry['build'] and tag==entry['tag'] and x['case']=='long-chat']
        assert len(group)==1
        same(group[0],entry,'generated','decode_ms')
        assert int(group[0]['windows'])==int(entry['n'])==sum(int(entry[k]) for k in ('single','two','three','four','wider'))
        close(entry['tps'],1000*int(entry['generated'])/float(entry['decode_ms']))
    print("Checked the recorded memory thresholds and window counts.")
