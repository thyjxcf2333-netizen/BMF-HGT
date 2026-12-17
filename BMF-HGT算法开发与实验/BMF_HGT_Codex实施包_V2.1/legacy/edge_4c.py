from itertools import product, permutations
from collections import defaultdict
import csv
# tasks 0,1 on A; 2,3 on B. Local nodes independent; remote node serial.
orders=[p for p in permutations(range(4)) if p.index(0)<p.index(1) and p.index(2)<p.index(3)]
def exact(l,e,m,q,d,first=None):
 best=None
 for x in product((0,1),repeat=4):
  if first is not None and x[0]!=first:continue
  for p in orders:
   c=[0]*4; free=0
   for i in p:
    r=c[i-1]+m[i//2] if i%2 else 0
    if x[i]:
     free=max(free,r+d)+e[i];c[i]=free+d
    else:c[i]=r+l[i]
   v=max(c[1]+q[0],c[3]+q[1]); z=(v,x,p,tuple(c))
   if best is None or z<best:best=z
 return best
# event-driven greedy: dispatch ready tasks by shortest predicted response or longest remaining manufacturing tail.
def greedy(l,e,m,q,d,mode):
 c=[None]*4; x=[None]*4; free=0;t=0
 while None in c:
  ready=[i for i in range(4) if c[i] is None and (i%2==0 or c[i-1] is not None and c[i-1]+m[i//2]<=t)]
  if not ready:
   t=min(c[i-1]+m[i//2] for i in (1,3) if c[i] is None and c[i-1] is not None);continue
  def remote(i):return max(free,t+d)+e[i]+d
  def key(i):return (min(t+l[i],remote(i)),i) if mode=='compute' else (-(q[i//2]+(m[i//2]+min(l[i+1],e[i+1]+2*d) if i%2==0 else 0)),i)
  i=min(ready,key=key);x[i]=int(remote(i)<t+l[i]);c[i]=remote(i) if x[i] else t+l[i]
  if x[i]:free=c[i]-d
 return max(c[1]+q[0],c[3]+q[1]),tuple(x),tuple(c)
if __name__=='__main__':
 rows=[];example=None;flip=None
 for L,E,mA,mB,qA,qB,d in product((3,5,7),(1,2,3),(1,3,5),(1,3,5),(1,4),(1,4),(0,1,2)):
  l=(L,)*4;e=(E,)*4;m=(mA,mB);q=(qA,qB)
  o=exact(l,e,m,q,d);g=greedy(l,e,m,q,d,'compute');h=greedy(l,e,m,q,d,'manufacture')
  rows.append((L,E,mA,mB,qA,qB,d,o[0],g[0],h[0]))
  if example is None or (g[0]-o[0])/o[0]>example[0]:example=((g[0]-o[0])/o[0],(l,e,m,q,d),o,g,h)
  a=exact(l,e,m,q,d,0);b=exact(l,e,m,q,d,1)
  if flip is None and a[0]!=b[0] and a[1][1]!=b[1][1]:flip=((l,e,m,q,d),a,b)
 with open('/mnt/data/edge_4c_results.csv','w') as f:
  w=csv.writer(f);w.writerow('local edge mA mB qA qB transfer optimal compute_greedy manufacture_greedy'.split());w.writerows(rows)
 for k in (8,9):
  g=[(r[k]-r[7])/r[7] for r in rows];print(k,len(g),sum(v>0 for v in g),sum(g)/len(g),max(g));print([(d,sum((r[k]-r[7])/r[7] for r in rows if r[6]==d)/sum(r[6]==d for r in rows)) for d in (0,1,2)])
 print('max',example);print('conditional',flip)
