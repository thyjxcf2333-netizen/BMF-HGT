from itertools import product
import csv
# event simulation: two jobs C1 -> parallel M and AGV -> C2 -> tail. local dedicated, edge serial, AGV serial.
def solve(L,E,m,q,h,mode):
 def rec(t,c,g,ef,gf,trace,policy=mode):
  if all(x>=0 for x in c):return (max(c[1]+q[0],c[3]+q[1]),trace)
  ready=[i for i in range(4) if c[i]<0 and (i%2==0 or (g[i//2]>=0 and max(c[i-1]+m[i//2],g[i//2])<=t))]
  ag=[j for j in range(2) if g[j]<0 and 0<=c[2*j]<=t and gf<=t]
  # dispatch AGV first when available; exact enumerates choice and waiting
  actions=[]
  for j in ag:actions.append(('g',j,0))
  for i in ready:
   actions.append(('c',i,0))
   if ef<=t:actions.append(('c',i,1))
  future=[v for v in [ef,gf,*[x for x in c if x>=0],*[x for x in g if x>=0],*[c[2*j]+m[j] for j in range(2) if c[2*j]>=0]] if v>t]
  def step(a,pol=policy):
   k,i,x=a;cc=list(c);gg=list(g);ee=ef;ff=gf
   if k=='g':gg[i]=ff=t+h[i]
   else:cc[i]=t+(E if x else L);ee=cc[i] if x else ef
   return rec(t,tuple(cc),tuple(gg),ee,ff,trace+((t,k,i,x),),pol)
  if policy=='opt':
   vals=[step(a) for a in actions]
   if future:vals.append(rec(min(future),c,g,ef,gf,trace,policy))
   return min(vals) if vals else (10**6,trace)
  if policy=='B4' and actions:
   candidates=[(step(a,'B3')[0],a) for a in actions]
   if future:candidates.append((rec(min(future),c,g,ef,gf,trace,'B3')[0],None))
   a=min(candidates,key=lambda z:(z[0],z[1] is None,z[1] or ())) [1]
   return step(a) if a is not None else rec(min(future),c,g,ef,gf,trace,policy)
  if ag:
   j=max(ag,key=lambda j:(q[j]+min(L,E),-j)) if policy!='B1' else min(ag,key=lambda j:(h[j],j))
   return step(('g',j,0))
  if ready:
   def rank(i):
    j=i//2; p=min(L,E) if ef<=t else min(L,ef-t+E)
    if policy=='B1':return (-p,-i)
    if policy=='B2':return (p+(min(L,E) if i%2==0 else 0),-i)
    return (p+q[j]+(max(m[j],h[j])+min(L,E) if i%2==0 else 0),-i)
   i=max(ready,key=rank);x=int(ef<=t and E<L)
   return step(('c',i,x))
  return rec(min(future),c,g,ef,gf,trace,policy)
 return rec(0,(-1,)*4,(-1,)*2,0,0,())
# B4: exact one-step rollout using B3 continuation would need separate state interface; implement below by refactoring.
if __name__=='__main__':
 rows=[]; example=None
 for L,E,ma,mb,qa,qb,ha,hb in product((3,5),(1,2),(1,3),(1,3),(1,4),(1,4),(1,4),(1,4)):
  args=(L,E,(ma,mb),(qa,qb),(ha,hb)); results=[solve(*args,k) for k in ('B1','B2','B3','B4','opt')];v=[r[0] for r in results];rows.append((L,E,ma,mb,qa,qb,ha,hb,*v))
  if example is None or v[2]-v[3]>example[0]:example=(v[2]-v[3],args,results)
 with open('/mnt/data/diagnostic_364.csv','w') as f:
  w=csv.writer(f);w.writerow('L E ma mb qa qb ha hb B1 B2 B3 B4 OPT'.split());w.writerows(rows)
 print('n',len(rows));print('stats',[(sum(r[k]==r[12] for r in rows),sum((r[k]-r[12])/r[12] for r in rows)/len(rows)) for k in range(8,12)]);print('B4 vs B3', [sum((r[11]-r[10])*i>0 for r in rows) for i in (-1,1)],sum(r[11]==r[10] for r in rows));print('example',example)
