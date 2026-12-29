"""Recompute the aggregate rates from sanitized native request counters."""
from pathlib import Path
import math,csv,sys
D=Path(__file__).resolve().parent
def read(name):
 with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
loads=read('loads')
runs={x['run']:x for x in loads}
r=read('requests')
pairs={}
def total(a,k):
 return math.fsum(float(x[k]) for x in a)
def rate(a):
 return 1000*total(a,'generated')/total(a,'decode_ms')
for l in loads:
 assert int(l['score_rows'])==int(l['same_score_rows'])==1192
 assert (l['mode']=='R81')==(int(l['peak_extra'])>0)
 d=[x for x in r if x['run']==l['run']]
 assert len(d)==int(l['identical_replies'])
 assert all(x['reused']=='0' and x['identical']=='1' and float(x['decode_ms'])>0 for x in d)
 pairs.setdefault(l['run'][:-1],[]).append(l)
for pp in pairs.values():
 a,b=sorted(pp,key=lambda x:x['mode'])
 assert a['mode']=='R67' and b['mode']=='R81' and a['group']==b['group']
 assert (a['peer_slots']==b['peer_slots'])==(a['paired_slots']==b['paired_slots']=='1')
 f=lambda l:[tuple(z[t] for t in ('request','case','seed','input_tokens','generated')) for z in r if z['run']==l['run']]
 assert f(a)==f(b)
print('Compared',len(pairs),'pairs,',len(r)//2,'reply pairs,',int(total(r,"generated"))//2,'output IDs per arm')
print('Exact scores per paired process',1192)
print('The counters below include only pairs with equal GPU allocations.')
def selection(group,k,m):
 def case(x):
  if k=='all':return True
  if k=='text':return x['case'] in ('conv','prose')
  return x['case']==k
 groups=('first','repeat') if group=='short' else (group,)
 return [x for x in r if (l:=runs[x['run']])['mode']==m and l['group'] in groups and l['paired_slots']=='1' and case(x)]
out=[]
for g,ks in [('first','conv prose'),('repeat','conv prose'),('short','conv prose text'),('other','all'),('extended','conv prose ledger padded'),('mix','conv json prose all')]:
 for k in ks.split():
  a,b=[selection(g,k,m) for m in ['R67','R81']]
  if not a:continue
  assert len(a)==len(b) and total(a,'generated')==total(b,'generated')
  row=dict(group=g,case=k,replies=len(a),tokens=int(total(a,'generated')))
  for key,rr in [('R67',a),('R81',b)]:
   t=total(rr,'generated');w=total(rr,'passes')
   for field,v in [('tps',rate(rr)),('outputs_per_pass',t/w),('ms_per_pass',total(rr,'decode_ms')/w),('input_sec',total(rr,'prompt_ms')/1000)]:
    row[key+'_'+field]=round(v,5)
  row['percent']=round(100*(rate(b)/rate(a)-1),4);out.append(row)
  print(f"{g:9} {k:7} {rate(a):7.2f} {rate(b):7.2f} {row['percent']:+.2f}%")
if '--write' in sys.argv:
 with (D/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
else:
 assert read('summary')==[{k:str(v) for k,v in x.items()} for x in out]
