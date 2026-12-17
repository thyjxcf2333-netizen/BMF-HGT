"""Conditional two-decision rollout diagnostic, synthetic scenarios.
Reuse probe4353.roll; one future task promoted, preferred node if feasible.
All methods: max 8 full rollouts, same root candidate list and simulator.
"""
import os,sys,time
import numpy as np,pandas as pd
from numba import njit
from probe4351 import config,args,simulate
from probe4352 import checkpoint
from probe4353 import roll,root_candidates
ROOT=os.path.dirname(__file__)
METHODS=['single8','chronological','random','critical','feedback']
@njit(cache=True)
def search(cp,method,seed,budget=8):
 np.random.seed(seed);rr=root_candidates(cp);n=len(cp[0]);d=cp[1];w=len(cp[3]);nr=min(len(rr),budget if method==0 else 4)
 assert nr>0
 rank=np.full(2*n,-1,np.int64);pref=rank.copy();vals=np.full(nr,1e30);ref=np.zeros(n,np.int64);best=1e30;bu=-1;bz=-1;trials=0;changed=0;improved=0;positive=0
 pool=np.full((nr*12,4),-1,np.int64);scores=np.full(nr*12,-1e30);count=0
 for k in range(nr):
  a=rr[k];u,z=a;v,p,c=roll(*cp,rank,pref,a);vals[k]=v
  if k==0:ref=c[:,4].copy()
  if v<best:best=v;bu=u;bz=z
  if method!=0:
   for i in range(1,min(13,len(p))):
    target,node=p[i];j=target//2;alt=cp[2][j] if node>=w else w+np.argmin(cp[4]);delay=c[j,4]-ref[j]
    tail=d[j,4]+(max(d[j,1],d[j,2])+min(cp[3][cp[2][j]],np.min(cp[4])+1) if target%2==0 else 0)
    if method==1:s=-i
    elif method==2:s=np.random.random()
    elif method==3:s=tail-.01*i
    else:s=1000*max(0,delay)*(j!=u//2)+10*(node==z)+tail*.01-.001*i
    pool[count]=np.array([k,target,alt,delay]);scores[count]=s;count+=1
 single=best;ev=nr
 if method!=0:
  seen=np.zeros(count,np.int64)
  while ev<budget and count>0:
   anytrial=False
   for k in np.argsort(vals):
    if ev>=budget:break
    ix=-1;bs=-1e30
    for i in range(count):
     if pool[i,0]==k and seen[i]==0 and scores[i]>bs:ix=i;bs=scores[i]
    if ix<0:continue
    seen[ix]=1;anytrial=True;u,z=rr[k];_,target,alt,delay=pool[ix]
    rank[target]=0;pref[target]=alt;v,pp,_=roll(*cp,rank,pref,rr[k]);rank[target]=-1;pref[target]=-1
    ev+=1;trials+=1;positive+=delay>0
    if v<vals[k]-1e-10:improved+=1
    if v<best-1e-10:best=v;bu=u;bz=z
   if not anytrial:break
  for k in range(nr,min(len(rr),budget)):
   if ev>=budget:break
   u,z=rr[k];v,_,_=roll(*cp,rank,pref,rr[k]);ev+=1
   if v<best:best=v;bu=u;bz=z
 return best,bu,bz,ev,single,trials,improved,positive

def snapshot(e,s):
 t,c,b,m,g=s;ids=np.flatnonzero(e.arr<=t);cp=(e.arr[ids],e.d[ids],e.station[ids],e.local,e.edge,e.agv,int(t),np.asarray(c).reshape(-1,5)[ids],np.asarray(b),np.asarray(m),np.asarray(g));return ids,cp

def main(states,online):
 rows=[];out=[];checks=0
 for n,w in [(30,8),(60,16),(120,32)]:
  for j in range(states):
   seed=43710000+n*10000+j;e=config(n,w,(j//3)%3,seed);a=args(e);st,c,rs,sp,dd,_=simulate(*a);k=int((j%3+.5)*len(dd)/3);t=int(dd[k,4]);_,cp0=checkpoint(a,st,c,rs,sp,k,t,True);cp=(*cp0[:7],cp0[8],*cp0[10:]);rr=root_candidates(cp)
   if j==0:
    for m in range(5):search(cp,m,seed)
   for m in np.random.default_rng(seed).permutation(5):
    start=time.perf_counter_ns();res=search(cp,int(m),seed);us=(time.perf_counter_ns()-start)/1000;rows.append([n,j,(j//3)%3,j%3,METHODS[m],len(rr),len(cp[0]),*res,us])
  pd.DataFrame(rows,columns=['orders','case','load','phase','method','roots','known','flow','action','node','evals','single','trials','improved','positive','us']).to_csv(ROOT+'/probe4371_states.csv',index=False)
  print('states',n,len(rows),flush=True)
  for j in range(online):
   seed=43720000+n*10000+j;e=config(n,w,j%3,seed)
   for m in np.random.default_rng(seed).permutation(5):
    s=e.normalize(e.start());us=0;ev=0;dec=0;trials=0;improved=0
    while min(s[1][4::5])<0:
     aa=e.actions(s)
     if not aa:s=e.advance(s);continue
     start=time.perf_counter_ns();ids,cp=snapshot(e,s);v,u,z,ne,sv,nt,ni,np0=search(cp,int(m),seed+dec);us+=(time.perf_counter_ns()-start)/1000;act=(int(ids[u//2]),int(3*(u%2)),int(z));assert act in aa;s=e.step(s,act);dec+=1;ev+=ne;trials+=nt;improved+=ni
    out.append([n,j,j%3,METHODS[m],np.mean(np.array(s[1][4::5])-e.arr),us/1000,dec,ev,trials,improved])
   pd.DataFrame(out,columns=['orders','case','load','method','flow','ms','decisions','evals','trials','improved']).to_csv(ROOT+'/probe4371_online.csv',index=False)
  print('online',n,len(out),flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 200,int(sys.argv[2]) if len(sys.argv)>2 else 12)
