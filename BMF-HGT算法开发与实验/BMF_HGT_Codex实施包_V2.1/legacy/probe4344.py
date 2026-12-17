import torch,numpy as np,random,time,csv,copy
from torch import nn
from probe4343 import Env
torch.set_num_threads(1)
class E(Env):
 def __init__(self,n,w,seed):
  super().__init__(n,w,seed);self.arr=np.random.default_rng(seed+991).integers(0, max(2,n),n)
 def obs(self,s):
  t,c,b,m,g=s; a=self.actions(s); x=np.zeros((self.n,15),np.float32)
  for j in range(self.n):
   if self.arr[j]>t:continue
   k=self.station[j];x[j]=[1,* (self.d[j]/10),* [max(-1,v-t)/10 if v>=0 else -1 for v in c[5*j:5*j+5]],self.local[k]/10,max(0,m[k]-t)/10,max(0,min(g)-t)/10,(t-self.arr[j])/30]
  f=np.array([[self.dur(z)/10,float(z[1]>0),float(z[2]>=self.w),max(0,m[self.station[z[0]]]-t-self.dur(z))/10] for z in a],np.float32)
  return torch.tensor(x),torch.tensor([z[0] for z in a]),torch.tensor(f),torch.tensor(self.station)
 def next(self,s,a):
  ns=self.step(s,a)
  while min(ns[1][4::5])<0 and not self.actions(ns):ns=self.advance(ns)
  done=min(ns[1][4::5])>=0;t=s[0];u=ns[0] if not done else max(ns[1][4::5]);cost=sum(max(0,min(u,v if v>=0 else u)-max(t,int(r))) for v,r in zip(ns[1][4::5],self.arr))/self.n/30
  return ns,-cost,done
class Net(nn.Module):
 def __init__(self,feedback=True):
  super().__init__();self.feedback=feedback;self.enc=nn.Linear(15,32);self.msg=nn.Linear(64,32);self.rev=nn.Linear(64,32);self.gate=nn.Linear(64,32);self.q=nn.Sequential(nn.Linear(68,48),nn.ReLU(),nn.Linear(48,1));self.v=nn.Linear(32,1)
 def forward(self,o):
  x,j,f,k=o;h=self.enc(x).relu();mask=x[:,0:1];adj=(k[:,None]==k[None,:]).float()*mask.T;glob=(h*mask).sum(0)/mask.sum().clamp(min=1)
  for _ in range(2):
   m=self.msg(torch.cat([h,adj@h/adj.sum(1,keepdim=True).clamp(min=1)],1));r=self.rev(torch.cat([h,glob.expand_as(h)],1));g=self.gate(torch.cat([m,r],1)).sigmoid();h=(h+(g*m+(1-g)*r if self.feedback else (m+r)/2)).relu();glob=(h*mask).sum(0)/mask.sum().clamp(min=1)
  return self.q(torch.cat([h[j],glob.expand(len(j),-1),f],1)).flatten(),self.v(glob).squeeze()
def start(e):
 s=e.start()
 while not e.actions(s):s=e.advance(s)
 return s
def train(mode,seed):
 torch.manual_seed(seed);random.seed(seed);net=Net(mode!='generic');target=copy.deepcopy(net);opt=torch.optim.Adam(net.parameters(),lr=.001);buf=[];batch=[];ts=time.perf_counter()
 for ep in range(60):
  e=E(10 if ep%2==0 else 30,4 if ep%2==0 else 8,random.randrange(10000));s=start(e);traj=[]
  while True:
   o=e.obs(s)
   with torch.no_grad():q,v=net(o);dist=torch.distributions.Categorical(logits=q);i=int(dist.sample()) if mode=='ppo' else random.randrange(len(q)) if random.random()<max(.15,1-ep/45) else int(q.argmax());lp=dist.log_prob(torch.tensor(i))
   ns,r,d=e.next(s,e.actions(s)[i]);traj.append((o,i,r,lp));buf.append((o,i,r,None if d else e.obs(ns)));s=ns
   if d:break
  if mode=='ppo':
   ret=0
   for o,i,r,lp in reversed(traj):ret+=r;batch.append((o,i,lp,ret))
   if ep%5==4:
    for _ in range(2):
     for chunk in np.array_split(np.random.default_rng(ep).permutation(len(batch)),max(1,len(batch)//32)):
      losses=[]
      for idx in chunk:
       o,i,lp,ret=batch[idx];q,v=net(o);dist=torch.distributions.Categorical(logits=q);ratio=(dist.log_prob(torch.tensor(i))-lp).exp();adv=ret-v.detach();losses.append(-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)+.5*(v-ret)**2-.01*dist.entropy())
      opt.zero_grad();torch.stack(losses).mean().backward();opt.step()
    batch=[]
  else:
   for _ in range(3):
    losses=[]
    for o,i,r,no in random.sample(buf,min(16,len(buf))):
     q,_=net(o)
     with torch.no_grad():y=r+(float(target(no)[0].max()) if no is not None else 0)
     losses.append((q[i]-y)**2)
    opt.zero_grad();torch.stack(losses).mean().backward();opt.step()
   if ep%5==0:target.load_state_dict(net.state_dict())
 print('trained',mode,seed,time.perf_counter()-ts,flush=True);return net
# Search uses one-step physical transitions and learned Q leaf, or depth-2 beam. Future arrivals are known to simulator: oracle forecast, not deployable online.
def evaluate(e,net,mode):
 s=start(e);tm=0
 while True:
  a=e.actions(s);t=time.perf_counter()
  if mode=='greedy':i=min(range(len(a)),key=lambda i:e.dur(a[i]))
  elif mode=='mechanism':i=min(range(len(a)),key=lambda i:max(s[0]+e.dur(a[i]),s[3][e.station[a[i][0]]])+e.d[a[i][0],4]+(0 if a[i][1] else max(e.d[a[i][0],1],e.d[a[i][0],2]+max(0,min(s[4])-s[0]))))
  else:
   with torch.no_grad():
    q,_=net(e.obs(s));i=int(q.argmax())
    if mode=='hybrid':
     best=-1e9
     for z in q.topk(min(3,len(a))).indices.tolist():
      ns,r,d=e.next(s,a[z]);v=r+(0 if d else float(net(e.obs(ns))[0].max()))
      if v>best:best=v;i=z
  tm+=time.perf_counter()-t;s,r,d=e.next(s,a[i])
  if d:return float(np.mean(np.array(s[1][4::5])-e.arr)),tm
if __name__=='__main__':
 rows=[]
 for seed in [0,1]:
  for mode in ['ppo','dqn','generic']:
   net=train(mode,seed)
   for n,w in [(10,4),(30,8),(60,16)]:
    for j in range(12):
     e=E(n,w,20000+j)
     for method in ([mode,'hybrid'] if mode=='dqn' else [mode]):
      v,t=evaluate(e,net,method);rows.append([seed,n,j,method,v,t])
   with open('/mnt/data/probe4344.csv','w') as f:
    wr=csv.writer(f);wr.writerow(['seed','orders','case','method','flow','seconds']);wr.writerows(rows)
 for n,w in [(10,4),(30,8),(60,16)]:
  for j in range(12):
   for method in ['greedy','mechanism']:
    v,t=evaluate(E(n,w,20000+j),None,method);rows.append([-1,n,j,method,v,t])
 with open('/mnt/data/probe4344.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['seed','orders','case','method','flow','seconds']);wr.writerows(rows)
