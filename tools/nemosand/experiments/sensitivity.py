from budget import *
from functools import lru_cache
import random,itertools
def verify():
 rng=random.Random(243)
 for _ in range(90):
  n=rng.randrange(2,11)
  ms={1:1,2:1.6,4:2.1,8:2.7};w=rng.choice([2,4,8]);k=3
  r=np.array([[rng.randint(1,7) for _ in range(7)] for i in range(n-1)])
  @lru_cache(None)
  def oracle(i):
   if i==n:return 0
   return min(ms[m]+oracle(j) for m in ms for j in range(i+1,min(n,i+m)+1) if j==i+1 or (r[i,:j-i-1]<=k).all())
  assert abs(oracle(0)-best(r,k,list(ms),ms)[0])<1e-6
  cap=rng.randint((n+w-1)//w,n)
  @lru_cache(None)
  def lost(i,left):
   if i==n:return 0
   if left<1:return n+1
   return min((sum(a>k for a in r[i,:j-i-1]) if j>i+1 else 0)+lost(j,left-1) for j in range(i+1,min(n,i+w)+1))
  assert lost(0,cap)==charge(r,k,w,cap)
 print('90 random checks passed')
verify()
rows=[]
for name in ['conv','prose']:
 r=ranks_for(name)[:,:,0];n=len(r)+1
 base={int(a['Width']):float(a['Extended ms']) for a in costs if a['Task']==name and int(a['Width'])<=16}
 for row in csv.DictReader(open(O/'Nano-dense-latency.csv')):
  if row['Mode']=='Original' and row['Stream']==name and int(row['Width'])<4:
   base[int(row['Width'])]=float(row['Mean verification ms'])
 for scale in [1,.75,.5]:
  for plus in [0,.5,1.0,2.0]:
   ms={w:v*scale+plus for w,v in base.items()}
   rate=lambda k:n*1000/best(r,k,sorted(ms),ms)[0]
   rates=[round(rate(k),2) for k in (32,129,512,262144)]
   rows.append([name,scale,plus,*rates])
   print(rows[-1])
with open('Nano-spruce-sensitivity.csv','x') as f:
 s=csv.writer(f,lineterminator="\n");s.writerow(['Task','Verification cost multiplier','Draft overhead ms/pass','Oracle top 32 t/s','Oracle top 129 t/s','Oracle top 512 t/s','Oracle all t/s']);s.writerows(rows)
