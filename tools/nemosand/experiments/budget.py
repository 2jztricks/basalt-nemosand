"""Optimistic feasibility test. Correct successors are free when present.
An oracle can shorten any window at will. It sees every future anchor.
Inputs are isolated-prefix logits ranked before any selector correction.
"""
import numpy as np,os,csv
from pathlib import Path
O=Path(__file__).resolve().parents[3] / "docs/nemosand/evidence"
def ranks_for(name):
 return np.loadtxt(O / ("draft-ranks-" + name + ".csv"), delimiter=",", skiprows=1, dtype=int).reshape(-1,15,2)

costs=list(csv.DictReader(open(O/'Nano-extend.csv')))
def best(r,k,widths,ms):
 n=len(r)+1
 dist=np.full(n+1,1e9);dist[0]=0
 cnt=np.zeros(n+1,int)
 full=np.ones(n+1,int);full[:n-1]=1+((r<=k).cumprod(axis=1)).sum(axis=1)
 for w in widths:
  assert w in ms
 # DP over all allowed stops within the longest correct prefix for a given width.
 # Keeping only feasible edges is required even if a list misses then recovers.
 for i in range(n):
  for w in widths:
   v=dist[i]+ms[w]
   for j in range(i+1,min(n,i+w,i+full[i])+1):
    if v<dist[j]:dist[j]=v;cnt[j]=cnt[i]+1
 return dist[n],cnt[n]
def charge(r,k,w,budget):
 n=len(r)+1
 d=np.full((budget+1,n+1),n+1,dtype=np.int32);d[0,0]=0
 for i in range(n):
  lost=0
  for j in range(i+1,min(n,i+w)+1):
   if j>i+1 and r[i,j-i-2]>k:lost+=1
   d[1:,j]=np.minimum(d[1:,j],d[:-1,i]+lost)
 return d[:,n].min()
def minsize(r,ws,ms):
 n=len(r)+1;lo=0;hi=262144
 if best(r,hi,ws,ms)[0]>n/0.8:return None
 while hi>lo+1:
  mid=(lo+hi)//2
  if best(r,mid,ws,ms)[0]<=n/0.8:hi=mid
  else:lo=mid
 return hi
def report():
 rows=[];bounds=[]
 for name in ['conv','prose']:
  ranks=ranks_for(name);n=len(ranks)+1
  ms={int(a['Width']):float(a['Extended ms']) for a in costs if a['Task']==name and int(a['Width'])<=16}
  for label,r in zip(('Ties always win','Ties always lose'),ranks.transpose(2,0,1)):
   for widths,ws in [('8',[8]),('16',[16]),('Adaptive 4-16',sorted(ms))]:
    need=minsize(r,ws,ms)
    bounds.append([name,label,widths,n,need])
    for k in (1,32,129,512,2048,8192,32768,262144):
     t,p=best(r,k,ws,ms)
     cap=int(n/(.8*ms[ws[0]])) if len(ws)==1 else None
     c=charge(r,k,ws[0],cap) if cap and k in [32,129] else ''
     row=[name,label,widths,n,k,p,round(n/p,3),round(t,4),round(n*1000/t,2),cap,c]
     rows.append(row)
     if label.startswith('Ties always win') and k in (32,129):print(row,need)
 for path,h,items in [('Nano-spruce.csv','Task|Tie policy|Width|Tokens|Shortlist|Passes|Emitted per pass|Modeled ms|Oracle t/s|Passes affordable at 800|Minimum absent choices at 800',rows),('Nano-spruce-required.csv','Task|Tie policy|Width|Tokens|Smallest base shortlist for 800',bounds)]:
  with open(path,'x') as f:
   s=csv.writer(f,lineterminator="\n");s.writerow(h.split('|'));s.writerows(items)
if __name__=='__main__':report()
