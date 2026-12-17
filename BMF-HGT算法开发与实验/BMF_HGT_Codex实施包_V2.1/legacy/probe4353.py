"""Feasible schedule local search with learned graph move ranking. Synthetic pilot.
python probe4353.py data | train <graph 0/1> <seed> | states | online <n> <start> <end>
"""
import os,time,sys,random
import numpy as np,pandas as pd,torch
from torch import nn
from numba import njit
from probe4351 import config,args,simulate
from probe4352 import checkpoint
ROOT=os.path.dirname(__file__);torch.set_num_threads(1)
@njit(cache=True)
def roll(arr,d,station,local,edge,ng,t,c0,b0,m0,g0,rank,pref,force):
 n=len(arr);w=len(local);nb=len(b0);c=c0.copy();b=b0.copy();m=m0.copy();g=g0.copy();assigned=np.sum(c>=0);plan=np.full((2*n,2),-1,np.int64);steps=0
 while True:
  idx=np.argsort(c[:,0]*(n+1)+np.arange(n))
  for j in idx:
   k=station[j]
   if 0<=c[j,0]<=t:
    if c[j,1]<0 and m[k]<=t:c[j,1]=t+d[j,1];m[k]=c[j,1];assigned+=1
    z=np.argmin(g)
    if c[j,2]<0 and g[z]<=t:c[j,2]=t+d[j,2];g[z]=c[j,2];assigned+=1
   if 0<=c[j,3]<=t and c[j,4]<0 and m[k]<=t:c[j,4]=t+d[j,4];m[k]=c[j,4];assigned+=1
  if assigned==5*n:break
  best=1e30;bj=-1;bp=-1;bz=-1;ming=np.min(g)
  for j in range(n):
   if arr[j]>t:continue
   k=station[j];p=-1
   if c[j,0]<0:p=0
   elif c[j,3]<0 and 0<=c[j,1]<=t and 0<=c[j,2]<=t:p=3
   if p<0:continue
   u=2*j+(p!=0);zs=-1;bs=1e30
   for z in range(nb):
    if (z<w and z!=k) or b[z]>t:continue
    dur=(local[z] if z<w else edge[z-w]+1)+d[j,p]//3
    v=max(t+dur,m[k])+(0 if p else max(d[j,1],d[j,2]+max(0,ming-t)))+d[j,4]
    if v<bs:bs=v;zs=z
   if zs<0:continue
   z=pref[u]
   if rank[u]>=0:
    bs=rank[u]
    if 0<=z<nb and (z>=w or z==k) and b[z]<=t:zs=z
   if bs<best:best=bs;bj=j;bp=p;bz=zs
  if steps==0 and force[0]>=0:
   bj=force[0]//2;bp=3*(force[0]%2);bz=force[1]
   assert c[bj,bp]<0 and b[bz]<=t and arr[bj]<=t
   assert bz>=w or bz==station[bj]
   assert bp==0 or (0<=c[bj,1]<=t and 0<=c[bj,2]<=t)
  if bj>=0:
   dur=(local[bz] if bz<w else edge[bz-w]+1)+d[bj,bp]//3
   c[bj,bp]=t+dur;b[bz]=c[bj,bp];assigned+=1;plan[steps,0]=2*bj+(bp!=0);plan[steps,1]=bz;steps+=1
  else:
   nxt=10**12
   for j in range(n):
    if t<arr[j]<nxt:nxt=arr[j]
    for p in range(5):
     if t<c[j,p]<nxt:nxt=c[j,p]
   assert nxt<10**12;t=nxt
 return np.mean(c[:,4]-arr),plan[:steps],c
@njit(cache=True)
def moves(cp,plan):
 arr,d,station,local,edge,ng,t,c,b,m,g=cp;w=len(local);lim=min(12,len(plan));out=np.empty((lim*4,3),np.int64);cnt=0
 for i in range(lim):
  u,z=plan[i];k=station[u//2];alt=k if z>=w else w+np.argmin(edge)
  if alt!=z:out[cnt]=np.array([0,i,alt]);cnt+=1
  if z>=w and len(edge)>1:
   e2=-1
   for a in range(len(edge)):
    if a+w!=z and (e2<0 or edge[a]<edge[e2]):e2=a
   out[cnt]=np.array([0,i,w+e2]);cnt+=1
  for delta in (1,3):
   if i+delta<lim and u//2!=plan[i+delta,0]//2:out[cnt]=np.array([1,i,i+delta]);cnt+=1
 return out[:cnt]
@njit(cache=True)
def modify(cp,plan,move):
 n=len(cp[0]);rank=np.full(2*n,-1,np.int64);pref=rank.copy()
 for i in range(len(plan)):
  u,z=plan[i];rank[u]=i;pref[u]=z
 op,i,k=move;u=plan[i,0]
 if op==0:pref[u]=k
 else:
  v=plan[k,0];rank[u],rank[v]=rank[v],rank[u]
 return roll(*cp,rank,pref,np.array([-1,-1],np.int64))
@njit(cache=True)
def base(cp):
 r=np.full(2*len(cp[0]),-1,np.int64);return roll(*cp,r,r,np.array([-1,-1],np.int64))
@njit(cache=True)
def root_candidates(cp):
 arr,d,station,local,edge,ng,t,c,b,m,g=cp;n=len(arr);w=len(local);out=np.empty((n*len(b),2),np.int64);sc=np.empty(len(out));i=0
 for j in range(n):
  p=0 if c[j,0]<0 else 3 if c[j,3]<0 and 0<=c[j,1]<=t and 0<=c[j,2]<=t else -1
  if p<0:continue
  k=station[j]
  for z in range(len(b)):
   if (z<w and z!=k) or b[z]>t:continue
   dur=(local[z] if z<w else edge[z-w]+1)+d[j,p]//3
   out[i]=np.array([2*j+(p!=0),z]);sc[i]=max(t+dur,m[k])+(0 if p else max(d[j,1],d[j,2]+max(0,np.min(g)-t)))+d[j,4];i+=1
 return out[:i][np.argsort(sc[:i],kind='mergesort')]
@njit(cache=True)
def feat(cp,plan,mv):
 arr,d,station,local,edge,ng,t,c,b,m,g=cp;n=len(arr);w=len(local);N=2*n;x=np.zeros((N,16),np.float32);st=np.repeat(station,2);pos=np.full(N,-1,np.int64);node=pos.copy()
 for i in range(len(plan)):pos[plan[i,0]]=i;node[plan[i,0]]=plan[i,1]
 for u in range(N):
  j=u//2;p=3*(u%2);k=station[j];z=node[u]
  x[u]=np.array([u%2,(t-arr[j])/30,d[j,p]/10,d[j,1]/10,d[j,2]/10,d[j,4]/10,max(0,m[k]-t)/10,max(0,np.min(g)-t)/10,max(0,b[k]-t)/10,local[k]/10,np.min(edge)/10,c[j,p]>=0,max(0,c[j,p]-t)/10,pos[u]/max(1,len(plan)),z>=w,max(0,b[z]-t)/10 if z>=0 else 0],np.float32)
 f=np.zeros((len(mv),8),np.float32);ij=np.zeros((len(mv),2),np.int64)
 for k in range(len(mv)):
  op,i,a=mv[k];u,z=plan[i];v=plan[a,0] if op else u
  old=local[z] if z<w else edge[z-w]+1;new=old if op else local[a] if a<w else edge[a-w]+1
  ij[k]=np.array([u,v]);f[k]=np.array([op,i/12,(a-i)/12 if op else 0,(old-new)/10,0 if op else max(0,b[a]-t)/10,0 if op else a>=w,st[u]==st[v],x[u,1]-x[v,1]],np.float32)
 return x,st,ij,f
class Graph(nn.Module):
 def __init__(self,graph=True):
  super().__init__();self.graph=graph;h=32;self.enc=nn.Linear(16,h);self.layers=nn.ModuleList([nn.Linear(h*4,h) for _ in range(2)]);self.head=nn.Sequential(nn.Linear(h*2+8,48),nn.ReLU(),nn.Linear(48,1))
 def forward(self,o):
  x,st,ij,f=o;h=self.enc(x).relu()
  for l in self.layers:
   if self.graph:
    cnt=torch.bincount(st,minlength=int(st.max())+1).float().clamp_min(1);agg=torch.zeros(len(cnt),h.shape[-1]).index_add_(0,st,h)/cnt[:,None];sibling=h[torch.arange(len(h))^1];glob=h.mean(0).expand_as(h);h=h+l(torch.cat([h,sibling,agg[st],glob],1)).relu()
   else:h=h+l(torch.cat([h,h,h,h],1)).relu()
  return self.head(torch.cat([h[ij[:,0]],h[ij[:,1]],f],1)).flatten()
def tensor(o):return tuple(torch.from_numpy(v) for v in o)
def state(n,w,load,seed,phase):
 a=args(config(n,w,load,seed));st,c,rs,sp,dd,_=simulate(*a);k=min(len(dd)-1,int((phase+.5)*len(dd)/3));t=int(dd[k,4]);_,cp=checkpoint(a,st,c,rs,sp,k,t,True);return (cp[0],cp[1],cp[2],cp[3],cp[4],cp[5],cp[6],cp[8],cp[10],cp[11],cp[12])
def data():
 ds=[];start=time.perf_counter()
 for i in range(900):
  n,w=[(30,8),(60,16)][i%2];cp=state(n,w,(i//3)%3,8200000+i,i%3);v,p,c=base(cp);mv=moves(cp,p)
  if len(mv):
   o=feat(cp,p,mv);y=np.array([(v-modify(cp,p,a)[0])*len(cp[0])/10 for a in mv],np.float32);ds.append((tensor(o),torch.from_numpy(y)))
  if i==0:
   r=np.full(2*len(cp[0]),-1,np.int64)
   assert np.array_equal(p[0],root_candidates(cp)[0]); assert all(cp[0]<=cp[6])
 print('data',len(ds),sum(len(y) for o,y in ds),round(time.perf_counter()-start,1),flush=True);torch.save(ds,ROOT+'/probe4353_data.pt')
def train(g,seed):
 ds=torch.load(ROOT+'/probe4353_data.pt',weights_only=False);torch.manual_seed(seed);net=Graph(bool(g));opt=torch.optim.Adam(net.parameters(),lr=.001);rng=random.Random(seed);curves=[]
 for ep in range(6):
  ids=list(range(len(ds)));rng.shuffle(ids);losses=[]
  for k in range(0,len(ids),24):
   loss=[]
   for i in ids[k:k+24]:
    o,y=ds[i];p=net(o);loss.append(nn.functional.smooth_l1_loss(p,y)+.3*(-(y/.3).softmax(0)*p.log_softmax(0)).sum())
   l=torch.stack(loss).mean();opt.zero_grad();l.backward();opt.step();losses.append(l.item())
  curves.append([g,seed,ep+1,np.mean(losses)])
 torch.save(net.state_dict(),ROOT+f'/probe4353_{g}_{seed}.pt');pd.DataFrame(curves,columns=['graph','seed','epoch','loss']).to_csv(ROOT+f'/probe4353_curve_{g}_{seed}.csv',index=False);print('train',g,seed,round(curves[0][-1],4),round(curves[-1][-1],4),flush=True)
@torch.no_grad()
def search(cp,method,net,rng,budget_us=1500,maxeval=100):
 start=time.perf_counter_ns();v,p,_=base(cp);initial=v;ev=1
 if method=='mechanism':return v,p[0],ev,(time.perf_counter_ns()-start)/1000,initial
 if method.startswith('root'):
  cand=root_candidates(cp);r=np.full(2*len(cp[0]),-1,np.int64)
  for a in cand[:3] if method=='root3' else cand:
   if np.array_equal(a,p[0]):continue
   if (time.perf_counter_ns()-start)/1000>=budget_us or ev>=maxeval:break
   vv,pp,_=roll(*cp,r,r,a);ev+=1
   if vv<v:v,p=vv,pp
 else:
  while ev<maxeval and (time.perf_counter_ns()-start)/1000<budget_us:
   mv=moves(cp,p)
   if not len(mv):break
   if method=='random':ids=rng.permutation(len(mv))
   elif method=='heuristic':
    _,_,_,f=feat(cp,p,mv);ids=np.argsort(-(f[:,3]+.3*f[:,7]-.2*f[:,1]),kind='stable')
   else:ids=np.argsort(-net(tensor(feat(cp,p,mv))).numpy(),kind='stable')
   bv=v;bp=p;tested=0
   for i in ids:
    if ev>=maxeval or (time.perf_counter_ns()-start)/1000>=budget_us:break
    vv,pp,_=modify(cp,p,mv[i]);ev+=1;tested+=1
    if vv<bv-1e-10:bv,bp=vv,pp;break
   if bv>=v-1e-10 or not tested:break
   v,p=bv,bp
 return v,p[0],ev,(time.perf_counter_ns()-start)/1000,initial

def loadnets():
 nets={}
 for g in [0,1]:
  for s in [0,1]:
   m=Graph(bool(g));m.load_state_dict(torch.load(ROOT+f'/probe4353_{g}_{s}.pt',weights_only=True));m.eval();nets[g,s]=m
 return nets

def methods(nets):return [('mechanism',-1,None),('root3',-1,None),('root_time',-1,None),('random',-1,None),('heuristic',-1,None)]+[(('graph' if g else 'mlp'),s,m) for (g,s),m in nets.items()]
def warm(nets):
 cp=state(30,8,1,9999,1);rng=np.random.default_rng(123)
 for name,s,m in methods(nets):search(cp,name,m,rng,10000,10)

def states():
 nets=loadnets();warm(nets);rows=[];start=time.perf_counter();rng=np.random.default_rng(123)
 for n,w in [(30,8),(60,16),(120,32)]:
  for i in range(200):
   cp=state(n,w,(i//3)%3,9300000+n*1000+i,i%3);mm=methods(nets)
   for k in rng.permutation(len(mm)):
    name,s,m=mm[k];v,a,ev,us,initial=search(cp,name,m,rng,1500,100);rows.append([n,i,(i//3)%3,name,s,v,initial,ev,us,len(cp[0])])
  print('states',n,len(rows),round(time.perf_counter()-start,1),flush=True)
  pd.DataFrame(rows,columns=['orders','case','load','method','seed','flow','initial','evals','us','known']).to_csv(ROOT+'/probe4353_states.csv',index=False)

def online(n,lo,hi):
 nets=loadnets();warm(nets);rows=[];start=time.perf_counter();rng=np.random.default_rng(453+lo);w=n*0+{30:8,60:16,120:32}[n]
 for i in range(lo,hi):
  e=config(n,w,i%3,9700000+n*1000+i);mm=methods(nets)
  for k in rng.permutation(len(mm)):
   name,seed,net=mm[k];s=e.normalize(e.start());total=0;evs=0;count=0;over=0
   while min(s[1][4::5])<0:
    aa=e.actions(s)
    if not aa:s=e.advance(s);continue
    t,c,b,m,g=s;ids=np.flatnonzero(e.arr<=t);cp=(e.arr[ids],e.d[ids],e.station[ids],e.local,e.edge,e.agv,t,np.array(c).reshape(-1,5)[ids],np.array(b),np.array(m),np.array(g))
    v,a,ev,us,_=search(cp,name,net,rng,1500,100);act=(int(ids[a[0]//2]),int(3*(a[0]%2)),int(a[1]));assert act in aa;s=e.step(s,act);total+=us;evs+=ev;count+=1;over+=us>1500
   rows.append([n,i,i%3,name,seed,np.mean(np.array(s[1][4::5])-e.arr),total/1000,evs,count,over])
  print('online',n,i,round(time.perf_counter()-start,1),flush=True)
  pd.DataFrame(rows,columns=['orders','case','load','method','seed','flow','ms','evals','decisions','over']).to_csv(ROOT+f'/probe4353_online_{n}_{lo}.csv',index=False)
if __name__=='__main__':
 cmd=sys.argv[1];globals()[cmd](*map(int,sys.argv[2:]))
