import numpy as np, torch, random, time, copy, csv, sys
from torch import nn
from collections import deque
from probe4343 import Env
torch.set_num_threads(1)
class E(Env):
 def __init__(self,n,w,seed):
  super().__init__(n,w,seed);self.arr=np.random.default_rng(seed+991).integers(0,max(2,int(n/[.7,1,1.5][seed%3])),n)
 def ready(self):
  s=self.start()
  while not self.actions(s):s=self.advance(s)
  return s
 def next(self,s,a):
  ns=self.step(s,a)
  while min(ns[1][4::5])<0 and not self.actions(ns):ns=self.advance(ns)
  done=min(ns[1][4::5])>=0;t=s[0];u=max(ns[1][4::5]) if done else ns[0];cost=sum(max(0,min(u,v if v>=0 else u)-max(t,int(r))) for v,r in zip(ns[1][4::5],self.arr))/30
  return ns,-cost,done
 def snapshot(self,s):
  t,c,b,m,g=s;ids=np.flatnonzero(self.arr<=t);e=copy.copy(self);e.n=len(ids);e.arr=self.arr[ids].copy();e.d=self.d[ids].copy();e.station=self.station[ids].copy();ss=(t,tuple(c[5*j+p] for j in ids for p in range(5)),b,m,g)
  assert [(int(ids[j]),p,z) for j,p,z in e.actions(ss)]==self.actions(s)
  return e,ss
 def obs(self,s):
  t,c,b,m,g=s;ids=np.flatnonzero(self.arr<=t);J=len(ids);off=5*J;N=off+len(b)+len(m)+len(g);X=np.zeros((N,16),np.float32);F=[];T=[];ix={int(j):i for i,j in enumerate(ids)}
  def edge(i,j):F.append(i);T.append(j)
  for u,j in enumerate(ids):
   k=int(self.station[j]);i=5*u
   for p in range(5):
    x=X[i+p];x[0 if p in (0,3) else 2 if p==2 else 1]=1;x[6:]=[self.d[j,p]/10,(t-self.arr[j])/30,c[5*j+p]>=0,0<=c[5*j+p]<=t,max(0,c[5*j+p]-t)/10,p/4,max(0,m[k]-t)/10,max(0,min(g)-t)/10,self.local[k]/10,min(self.edge)/10]
   for a,bb in [(0,1),(0,2),(1,3),(2,3),(3,4)]:edge(i+a,i+bb)
   for p in (0,3):
    for z in [k,*range(self.w,len(b))]:edge(i+p,off+z)
   for p in (1,4):edge(i+p,off+len(b)+k)
   for z in range(len(g)):edge(i+2,off+len(b)+len(m)+z)
  for z,v in enumerate((*b,*m,*g)):
   x=X[off+z];x[3 if z<len(b) else 4 if z<len(b)+len(m) else 5]=1;x[10]=max(0,v-t)/10;x[9]=v<=t
   if z<len(b):x[6]=(self.local[z] if z<self.w else self.edge[z-self.w])/10;x[15]=z>=self.w
  A=[];B=[];feat=[]
  for j,p,z in self.actions(s):
   k=self.station[j];d=self.dur((j,p,z));A.append(5*ix[j]+p);B.append(off+z);feat.append([d/10,p/3,float(z>=self.w),max(0,m[k]-t-d)/10,max(0,min(g)-t-d)/10,(self.d[j,4]+(0 if p else max(self.d[j,1],self.d[j,2])))/10])
  return tuple(torch.as_tensor(a,dtype=dt) for a,dt in [(X,torch.float32),(F,torch.long),(T,torch.long),(A,torch.long),(B,torch.long),(np.array(feat).reshape(-1,6),torch.float32)])
 def mech(self,s,a):
  j,p,z=a;t,c,b,m,g=s;k=self.station[j];return max(t+self.dur(a),m[k])+(0 if p else max(self.d[j,1],self.d[j,2]+max(0,min(g)-t)))+self.d[j,4]
class Net(nn.Module):
 def __init__(self,feedback=True):
  super().__init__();self.feedback=feedback;h=32;self.enc=nn.Linear(16,h);self.fwd=nn.ModuleList(nn.Linear(h,h) for _ in range(2));self.rev=nn.ModuleList(nn.Linear(h,h) for _ in range(2));self.gate=nn.ModuleList(nn.Linear(3*h,h) for _ in range(2));self.norm=nn.ModuleList(nn.LayerNorm(h) for _ in range(2));self.head=nn.Sequential(nn.Linear(3*h+6,64),nn.ReLU(),nn.Linear(64,1));self.val=nn.Linear(h+1,1)
 def forward(self,obs):
  X=[];F=[];T=[];A=[];B=[];Z=[];G=[];AG=[];length=[];off=0
  for i,(x,f,t,a,b,z) in enumerate(obs):
   X.append(x);F.append(f+off);T.append(t+off);A.append(a+off);B.append(b+off);Z.append(z);G.append(torch.full((len(x),),i,dtype=torch.long));AG.append(torch.full((len(a),),i,dtype=torch.long));length.append(len(a));off+=len(x)
  x,f,t,a,b,z,g,ag=[torch.cat(v) for v in (X,F,T,A,B,Z,G,AG)];h=self.enc(x).relu();ones=torch.ones(len(f),1);df=torch.zeros(len(h),1).index_add_(0,t,ones).clamp_min(1);dr=torch.zeros(len(h),1).index_add_(0,f,ones).clamp_min(1)
  for k in range(2):
   mf=torch.zeros_like(h).index_add_(0,t,self.fwd[k](h[f]))/df;mr=torch.zeros_like(h).index_add_(0,f,self.rev[k](h[t]))/dr
   if self.feedback:
    gate=self.gate[k](torch.cat([h,mf,mr],1)).sigmoid();u=gate*mf+(1-gate)*mr
   else:u=(mf+mr)/2
   h=self.norm[k](h+u).relu()
  cnt=torch.zeros(len(obs),1).index_add_(0,g,torch.ones(len(h),1));glob=torch.zeros(len(obs),h.shape[1]).index_add_(0,g,h)/cnt;q=self.head(torch.cat([h[a],h[b],glob[ag],z],1)).flatten();v=self.val(torch.cat([glob,cnt/100],1)).flatten();return list(q.split(length)),v
 def single(self,o):
  q,v=self([o]);return q[0],v[0]
def train(mode,seed,episodes):
 torch.manual_seed(seed);rng=random.Random(seed);net=Net(mode!='generic');target=copy.deepcopy(net);opt=torch.optim.Adam(net.parameters(),lr=.001);buf=deque(maxlen=10000);batch=[];curves=[];ts=time.perf_counter();count=updates=imagined=0
 for ep in range(episodes):
  n,w=(10,4) if ep%3==0 else (30,8);e=E(n,w,100000+seed*10000+ep);s=e.ready();traj=[]
  while True:
   o=e.obs(s);a=e.actions(s)
   with torch.no_grad():
    q,v=net.single(o);dist=torch.distributions.Categorical(logits=q);i=int(dist.sample()) if mode=='ppo' else rng.randrange(len(q)) if rng.random()<max(.1,1-ep/(episodes*.7)) else int(q.argmax());lp=float(dist.log_prob(torch.tensor(i)))
   ns,r,d=e.next(s,a[i]);count+=1;traj.append((o,i,r,lp));buf.append((o,i,r,None if d else e.obs(ns)))
   if mode=='dyna' and count%3==0:
    ee,ss=e.snapshot(s);k=rng.randrange(len(a));nnn,rr,dd=ee.next(ss,ee.actions(ss)[k]);buf.append((o,k,rr,None if dd else ee.obs(nnn)));imagined+=1
   s=ns
   if d:break
  curves.append(float(np.mean(np.array(s[1][4::5])-e.arr)))
  if mode=='ppo':
   ret=0
   for o,i,r,lp in reversed(traj):ret+=r;batch.append((o,i,lp,ret))
   if (ep+1)%4==0 or ep==episodes-1:
    for _ in range(2):
     inds=list(range(len(batch)));rng.shuffle(inds)
     for start in range(0,len(inds),32):
      b=[batch[k] for k in inds[start:start+32]];qs,vs=net([x[0] for x in b]);rr=torch.tensor([x[3] for x in b]);lp=torch.stack([q.log_softmax(0)[x[1]] for q,x in zip(qs,b)]);ratio=(lp-torch.tensor([x[2] for x in b])).exp();adv=rr-vs.detach();adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6);ent=torch.stack([-(q.softmax(0)*q.log_softmax(0)).sum() for q in qs]).mean();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.1*(vs-rr).square().mean()-.01*ent;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();updates+=1
    batch=[]
  else:
   for _ in range(5):
    b=rng.sample(list(buf),min(24,len(buf)));qs,_=net([x[0] for x in b]);pred=torch.stack([q[x[1]] for q,x in zip(qs,b)]);y=torch.tensor([x[2] for x in b]);non=[i for i,x in enumerate(b) if x[3] is not None]
    with torch.no_grad():
     if non:
      qo,_=net([b[i][3] for i in non]);qt,_=target([b[i][3] for i in non]);y[non]+=torch.stack([t[q.argmax()] for q,t in zip(qo,qt)])
    loss=nn.functional.smooth_l1_loss(pred,y);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();updates+=1
   if ep%5==0:target.load_state_dict(net.state_dict())
  if (ep+1)%20==0:print('train',mode,seed,ep+1,round(np.mean(curves[-20:]),3),round(time.perf_counter()-ts,1),flush=True)
 return net,[mode,seed,episodes,count,updates,imagined,time.perf_counter()-ts,np.mean(curves[:20]),np.mean(curves[-20:])],curves
class Node:
 def __init__(self,e,s,net,done=False):
  self.s=s;self.done=done;self.a=[] if done else e.actions(s);self.children={};self.N=np.zeros(len(self.a));self.W=np.zeros(len(self.a))
  if done:self.value=0.;self.P=np.zeros(0)
  else:
   q,_=net.single(e.obs(s));q=q.numpy();self.value=float(q.max());self.P=np.exp(np.clip((q-q.max())/max(.1,float(q.std())), -30,0));self.P/=self.P.sum()
def tree(e,s,net,budget=8,depth=5):
 root=Node(e,s,net)
 for _ in range(budget):
  node=root;path=[];v=node.value
  for d in range(depth):
   if node.done:v=0.;break
   avg=np.divide(node.W,node.N,out=np.full_like(node.W,node.value),where=node.N>0);i=int(np.argmax(avg+1.5*node.P*np.sqrt(1+node.N.sum())/(1+node.N)))
   if i not in node.children:
    ns,r,done=e.next(node.s,node.a[i]);child=Node(e,ns,net,done);node.children[i]=(child,r);path.append((node,i,r));v=child.value;break
   child,r=node.children[i];path.append((node,i,r));node=child;v=node.value
  for node,i,r in reversed(path):v+=r;node.N[i]+=1;node.W[i]+=v
 return int(np.argmax(root.N))
@torch.no_grad()
def evaluate(e,net,mode):
 s=e.ready();tm=0;mx=0;ds=0;reward=0
 while True:
  a=e.actions(s);t=time.perf_counter()
  if mode=='greedy':i=min(range(len(a)),key=lambda i:e.dur(a[i]))
  elif mode=='mechanism':i=min(range(len(a)),key=lambda i:e.mech(s,a[i]))
  elif mode=='rollout':
   ee,ss=e.snapshot(s);aa=ee.actions(ss);ks=sorted(range(len(aa)),key=lambda i:ee.mech(ss,aa[i]))[:3];i=min(ks,key=lambda k:ee.run(ee.step(ss,aa[k]),'mechanism')[0])
  elif mode=='mcts':
   ee,ss=e.snapshot(s);i=tree(ee,ss,net)
  elif mode=='hybrid':
   ee,ss=e.snapshot(s);q,_=net.single(ee.obs(ss));best=-1e30;i=int(q.argmax())
   for k in q.topk(min(3,len(a))).indices.tolist():
    ns,r,d=ee.next(ss,ee.actions(ss)[k]);v=r+(0 if d else float(net.single(ee.obs(ns))[0].max()))
    if v>best:best=v;i=k
  else:q,_=net.single(e.obs(s));i=int(q.argmax())
  elapsed=time.perf_counter()-t;tm+=elapsed;mx=max(mx,elapsed);ds+=1;s,r,d=e.next(s,a[i]);reward+=r
  if d:
   flow=float(np.mean(np.array(s[1][4::5])-e.arr));assert abs(-reward*30/e.n-flow)<1e-6;return flow,tm,mx,ds

def append(path,header,rows):
 import os
 exists=os.path.exists(path)
 with open(path,'a') as f:
  w=csv.writer(f)
  if not exists:w.writerow(header)
  w.writerows(rows)
def test(net,mode,seed,cases):
 for n,w in [(10,4),(30,8),(60,16)]:
  rows=[]
  for j in range(cases):
   v,t,m,d=evaluate(E(n,w,20000+j),net,mode);rows.append([seed,n,j,mode,v,t,m,d])
  append('/mnt/data/probe4345.csv',['seed','orders','case','method','flow','seconds','max_decision_seconds','decisions'],rows);print('test',mode,seed,n,round(np.mean([r[4] for r in rows]),3),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];seed=int(sys.argv[2]);episodes=int(sys.argv[3]);cases=int(sys.argv[4]);e=E(30,8,123);s=e.ready();e2=copy.deepcopy(e);hidden=e.arr>s[0];e2.arr[hidden]+=100;e2.d[hidden]+=100
 assert all(torch.equal(a,b) for a,b in zip(e.obs(s),e2.obs(s)));a,ss=e.snapshot(s);b,tt=e2.snapshot(s);assert ss==tt and np.array_equal(a.d,b.d) and np.array_equal(a.arr,b.arr);print('hidden arrival invariance passed',int(hidden.sum()),flush=True)
 if mode in ['greedy','mechanism','rollout']:test(None,mode,-1,cases)
 else:
  net,meta,curves=train(mode,seed,episodes);append('/mnt/data/probe4345_training.csv',['mode','seed','episodes','decisions','updates','imagined','seconds','first20','last20'],[meta]);append('/mnt/data/probe4345_curves.csv',['mode','seed','episode','flow'],[[mode,seed,i+1,v] for i,v in enumerate(curves)]);torch.save(net.state_dict(),f'/mnt/data/probe4345_{mode}_{seed}.pt');test(net,mode,seed,cases)
  if mode=='dqn':test(net,'hybrid',seed,cases);test(net,'mcts',seed,cases)
