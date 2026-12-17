import numpy as np, torch, random,csv,time,copy
from torch import nn
from functools import lru_cache
torch.set_num_threads(1)
class Env:
 def __init__(self,seed):
  r=random.Random(seed);self.L=[r.randint(3,9) for _ in range(4)];self.E=[r.randint(1,4) for _ in range(4)];self.M=[r.randint(1,8) for _ in range(2)];self.H=[r.randint(1,8) for _ in range(2)];self.Q=[r.randint(1,6) for _ in range(2)]
 def norm(self,s):
  t,c,g,e=s;g=list(g)
  if max(g)<=t:
   a=[j for j in range(2) if g[j]<0 and 0<=c[2*j]<=t]
   if a:j=min(a,key=lambda j:(c[2*j],j));g[j]=t+self.H[j]
  return t,c,tuple(g),e
 def actions(self,s):
  t,c,g,e=s;a=[]
  for i in range(4):
   j=i//2
   if c[i]<0 and (i%2==0 or (g[j]>=0 and max(c[i-1]+self.M[j],g[j])<=t)):
    a.append(2*i)
    if e<=t:a.append(2*i+1)
  if self.future(s):a.append(8)
  return a
 def future(self,s):
  t,c,g,e=s;return [x for x in (*c,*g,e,*[c[2*j]+self.M[j] for j in range(2) if c[2*j]>=0]) if x>t]
 def step(self,s,a):
  t,c,g,e=s;c=list(c);old=t
  if a==8:t=min(self.future(s))
  else:
   i,k=divmod(a,2);c[i]=t+(self.E if k else self.L)[i];e=c[i] if k else e
  done=min(c)>=0
  # cost integrates active orders; terminal tail is charged exactly
  cost=sum(max(0,min(t,c[2*j+1]+self.Q[j] if c[2*j+1]>=0 else t)-old) for j in range(2))/2
  if done:cost+=sum(max(0,c[2*j+1]+self.Q[j]-t) for j in range(2))/2
  return self.norm((t,tuple(c),g,e)),-cost/20,done
 def x(self,s):
  t,c,g,e=s;return torch.tensor([self.L[i]/10 for i in range(4)]+[v/10 for v in self.E+self.M+self.H+self.Q]+[max(-1,v-t)/10 if v>=0 else -2 for v in c+g]+[max(0,e-t)/10],dtype=torch.float32)
 def start(self):return (0,(-1,)*4,(-1,)*2,0)
class Net(nn.Module):
 def __init__(self):super().__init__();self.body=nn.Sequential(nn.Linear(21,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU());self.a=nn.Linear(64,9);self.v=nn.Linear(64,1)
 def forward(self,x):h=self.body(x);return self.a(h),self.v(h).squeeze(-1)
def mask(e,s):m=torch.zeros(9,dtype=torch.bool);m[e.actions(s)]=True;return m
def train(mode,seed):
 torch.manual_seed(seed);random.seed(seed);net=Net();target=copy.deepcopy(net);opt=torch.optim.Adam(net.parameters(),lr=.001);buf=[];start=time.perf_counter()
 for ep in range(600):
  e=Env(random.randrange(400));s=e.start();traj=[]
  while True:
   x=e.x(s);m=mask(e,s)
   with torch.no_grad():q,v=net(x);dist=torch.distributions.Categorical(logits=q.masked_fill(~m,-1e9));a=int(dist.sample()) if mode=='PPO' else random.choice(e.actions(s)) if random.random()<max(.1,1-ep/450) else int(q.masked_fill(~m,-1e9).argmax());lp=dist.log_prob(torch.tensor(a))
   ns,r,d=e.step(s,a);traj.append((x,m,a,r,lp,v));buf.append((x,a,r,e.x(ns),mask(e,ns) if not d else torch.ones(9,dtype=torch.bool),d));s=ns
   if d:break
  if mode=='PPO':
   if ep%10==0:batch=[]
   ret=0
   for x,m,a,r,lp,v in reversed(traj):ret=r+ret;batch.append((x,m,a,lp,ret))
   if ep%10==9:
    x,m,a,lp,ret=zip(*batch);x=torch.stack(x);m=torch.stack(m);a=torch.tensor(a);lp=torch.stack(lp);ret=torch.tensor(ret);adv=ret-net(x)[1].detach();adv=(adv-adv.mean())/(adv.std()+1e-6)
    for _ in range(4):
     q,v=net(x);dist=torch.distributions.Categorical(logits=q.masked_fill(~m,-1e9));ratio=(dist.log_prob(a)-lp).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(v-ret).square().mean()-.01*dist.entropy().mean();opt.zero_grad();loss.backward();opt.step()
  elif len(buf)>=64:
   for _ in range(3):
    x,a,r,n,m,d=zip(*random.sample(buf[-10000:],64));q=net(torch.stack(x))[0].gather(1,torch.tensor(a)[:,None]).flatten()
    with torch.no_grad():y=torch.tensor(r)+(~torch.tensor(d))*target(torch.stack(n))[0].masked_fill(~torch.stack(m),-1e9).max(1).values
    loss=(q-y).square().mean();opt.zero_grad();loss.backward();opt.step()
   if ep%20==0:target.load_state_dict(net.state_dict())
 return net,time.perf_counter()-start
def rollout(e,s):
 total=0
 while True:
  a=min(e.actions(s),key=lambda a: 100 if a==8 else (e.E if a%2 else e.L)[a//2]);s,r,d=e.step(s,a);total+=r
  if d:return total

def evaluate(net,mode):
 vals=[];times=[];gaps=[]
 for seed in range(500,600):
  e=Env(seed);s=e.start();total=0;tm=0
  @lru_cache(None)
  def exact(s):return max(r if d else r+exact(ns) for a in e.actions(s) for ns,r,d in [e.step(s,a)])
  opt=exact(s)
  while True:
   t=time.perf_counter()
   with torch.no_grad():
    if mode=='rollout':a=max(e.actions(s),key=lambda a: (lambda ns,r,d:r if d else r+rollout(e,ns))(*e.step(s,a)))
    elif mode=='guided':
     q=net(e.x(s))[0];aa=sorted(e.actions(s),key=lambda a:float(q[a]),reverse=True)[:2];a=max(aa,key=lambda a:(lambda ns,r,d:r if d else r+rollout(e,ns))(*e.step(s,a)))
    else:a=int(net(e.x(s))[0].masked_fill(~mask(e,s),-1e9).argmax())
   tm+=time.perf_counter()-t;s,r,d=e.step(s,a);total+=r
   if d:break
  vals.append(-20*total);gaps.append(20*(opt-total));times.append(tm*1000)
 return np.mean(vals),np.mean(gaps),np.mean(times)
if __name__=='__main__':
 rows=[]
 for seed in range(3):
  for mode in ['PPO','DQN']:
   net,t=train(mode,seed);row=[mode,seed,*evaluate(net,mode),t];rows.append(row);print(row,flush=True)
   if mode=='DQN':row=['guided',seed,*evaluate(net,'guided'),t];rows.append(row);print(row,flush=True)
 row=['rollout',0,*evaluate(None,'rollout'),0];rows.append(row);print(row,flush=True)
 with open('/mnt/data/probe4342.csv','w') as f:w=csv.writer(f);w.writerow(['mode','seed','flow','gap','decision_ms_per_episode','train_seconds']);w.writerows(rows)
