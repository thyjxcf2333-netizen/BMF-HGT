"""Paired single-action locality diagnostic. Run python probe4351.py.
Numba implementation checked against probe4343.py. All scenarios synthetic.
"""
import os,time
import numpy as np
import pandas as pd
from numba import njit
from probe4343 import Env
ROOT=os.path.dirname(__file__)
@njit
def simulate(arr,d,station,local,edge,ng,override=-1,alt=-1):
 n=len(arr);w=len(local);nb=w+len(edge)
 c=np.full((n,5),-1,np.int64);st=c.copy();res=c.copy();stamp=c.copy()
 b=np.zeros(nb,np.int64);m=np.zeros(w,np.int64);g=np.zeros(ng,np.int64)
 decisions=np.full((2*n,6),-1,np.int64)
 t=0;dec=0;assigned=0;events=0
 while True:
  idx=np.argsort(c[:,0]*(n+1)+np.arange(n))
  for j in idx:
   k=station[j]
   if 0<=c[j,0]<=t:
    if c[j,1]<0 and m[k]<=t:
     st[j,1]=t;c[j,1]=t+d[j,1];res[j,1]=k;stamp[j,1]=dec;m[k]=c[j,1];assigned+=1
    z=np.argmin(g)
    if c[j,2]<0 and g[z]<=t:
     st[j,2]=t;c[j,2]=t+d[j,2];res[j,2]=z;stamp[j,2]=dec;g[z]=c[j,2];assigned+=1
   if 0<=c[j,3]<=t and c[j,4]<0 and m[k]<=t:
    st[j,4]=t;c[j,4]=t+d[j,4];res[j,4]=k;stamp[j,4]=dec;m[k]=c[j,4];assigned+=1
  if assigned==5*n:break
  best=1e30;bj=-1;bp=-1;bz=-1;ming=np.min(g)
  for j in range(n):
   if arr[j]>t:continue
   k=station[j]
   for p in (0,3):
    if c[j,p]>=0 or (p!=0 and not(0<=c[j,1]<=t and 0<=c[j,2]<=t)):continue
    for z in range(nb):
     if (z<w and z!=k) or b[z]>t:continue
     dur=(local[z] if z<w else edge[z-w]+1)+d[j,p]//3
     score=max(t+dur,m[k])+(0 if p else max(d[j,1],d[j,2]+max(0,ming-t)))+d[j,4]
     if score<best:best=score;bj=j;bp=p;bz=z
  if bj>=0:
   az=-1;k=station[bj]
   if bz>=w:
    if b[k]<=t:az=k
   else:
    for z in range(w,nb):
     if b[z]<=t:
      if az<0 or edge[z-w]<edge[az-w]:az=z
   decisions[dec]=np.array([bj,bp,bz,az,t,5*n-assigned])
   if dec==override:
    assert az==alt and az>=0
    bz=alt
   dur=(local[bz] if bz<w else edge[bz-w]+1)+d[bj,bp]//3
   st[bj,bp]=t;c[bj,bp]=t+dur;res[bj,bp]=bz;stamp[bj,bp]=dec+1;b[bz]=c[bj,bp];dec+=1;assigned+=1
  else:
   nxt=10**12
   for j in range(n):
    if t<arr[j]<nxt:nxt=arr[j]
    for p in range(5):
     if t<c[j,p]<nxt:nxt=c[j,p]
   assert nxt<10**12
   t=nxt;events+=1
 assert dec==2*n
 return st,c,res,stamp,decisions,events

def config(n,w,load,seed):
 e=Env(n,w,seed);r=np.random.default_rng(seed+991)
 e.arr=r.integers(0,max(2,int(n/[.45,1.,2.5][load])),n)
 return e

def args(e):return (e.arr.astype(np.int64),e.d.astype(np.int64),e.station.astype(np.int64),e.local.astype(np.int64),e.edge.astype(np.int64),e.agv)

def validate():
 for n,w in [(10,4),(30,8),(60,16),(120,32)]:
  for load in range(3):
   e=config(n,w,load,42+n+load);st,c,rs,sp,dd,ev=simulate(*args(e));s=e.normalize(e.start());i=0
   while min(s[1][4::5])<0:
    aa=e.actions(s)
    if not aa:s=e.advance(s);continue
    def mech(a):
     j,p,z=a;t,cc,b,m,g=s;k=e.station[j]
     return max(t+e.dur(a),m[k])+(0 if p else max(e.d[j,1],e.d[j,2]+max(0,min(g)-t)))+e.d[j,4]
    a=min(aa,key=mech);assert tuple(dd[i,:3])==a and dd[i,4]==s[0];s=e.step(s,a);i+=1
   assert np.array_equal(c.flatten(),s[1]);assert i==2*n
 print('12 reference trajectory checks passed',flush=True)

def main():
 validate();rows=[];coverage=[];ts=time.perf_counter()
 for n,w in [(30,8),(60,16),(120,32)]:
  for load in range(3):
   for case in range(200):
    seed=935100+n*10000+load*1000+case;e=config(n,w,load,seed);a=args(e)
    st,c,rs,sp,dd,ev=simulate(*a);rng=np.random.default_rng(seed+73)
    eligible=np.flatnonzero(dd[:,3]>=0);coverage.append([n,load,case,len(eligible),2*n])
    for phase in range(3):
     ids=eligible[(eligible>=phase*2*n/3)&(eligible<(phase+1)*2*n/3)]
     if not len(ids):continue
     k=int(rng.choice(ids));j,p,z,alt,t,remaining=map(int,dd[k]);st2,c2,rs2,sp2,dd2,ev2=simulate(*a,k,alt)
     assert np.array_equal(dd[:k],dd2[:k]);assert np.array_equal(dd[k,:2],dd2[k,:2]);assert st2[j,p]==t and rs2[j,p]==alt
     pending=sp>k;changed=(st!=st2)|(c!=c2)|(rs!=rs2);assert not np.any(changed&~pending);assert pending.sum()==remaining
     known=np.broadcast_to((e.arr<=t)[:,None],changed.shape);future=~known
     ii=np.flatnonzero(e.arr<=t);jj=int(np.flatnonzero(ii==j)[0]);sa=(a[0][ii],a[1][ii],a[2][ii],*a[3:]);s0,c0,r0,sp0,d0,_=simulate(*sa)
     assert tuple(d0[k,:3])==(jj,p,z) and d0[k,3]==alt and d0[k,4]==t
     s1,c1,r1,sp1,d1,_=simulate(*sa,k,alt);ch0=(s0!=s1)|(c0!=c1)|(r0!=r1);pn0=sp0>k;assert not np.any(ch0&~pn0)
     rows.append(dict(orders=n,stations=w,load=load,case=case,seed=seed,phase=phase,decision=k,time=t,job=j,task=p,node=z,alt=alt,direction='local_to_edge' if z<w else 'edge_to_local',remaining=remaining,changed=int(changed.sum()),ratio=float(changed.sum()/remaining),known_pending=int((pending&known).sum()),known_changed=int((changed&known).sum()),future_pending=int((pending&future).sum()),future_changed=int((changed&future).sum()),changed_compute=int(changed[:,[0,3]].sum()),changed_manufacturing=int(changed[:,[1,4]].sum()),changed_logistics=int(changed[:,2].sum()),changed_orders=int(changed.any(1).sum()),finish_changed_orders=int((c[:,4]!=c2[:,4]).sum()),snapshot_pending=int(pn0.sum()),snapshot_changed=int(ch0.sum()),snapshot_ratio=float(ch0.sum()/pn0.sum()),flow_delta=float(np.mean(c2[:,4]-c[:,4])),base_flow=float(np.mean(c[:,4]-e.arr))))
   print(n,load,'pairs total',len(rows),'seconds',round(time.perf_counter()-ts,1),flush=True)
   pd.DataFrame(rows).to_csv(ROOT+'/probe4351_pairs.csv',index=False);pd.DataFrame(coverage,columns=['orders','load','case','eligible','decisions']).to_csv(ROOT+'/probe4351_coverage.csv',index=False)
if __name__=='__main__':main()
