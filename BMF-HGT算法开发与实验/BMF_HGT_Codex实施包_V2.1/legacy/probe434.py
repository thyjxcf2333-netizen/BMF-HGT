import torch, random, numpy as np, csv
from functools import lru_cache
from time import perf_counter
torch.set_num_threads(1)
# Two orders, dedicated local processors, shared edge and AGV. All orders arrived.
def instance(seed):
 r=random.Random(seed); L=tuple(r.randint(3,9) for _ in range(4)); E=tuple(r.randint(1,4) for _ in range(4)); M=tuple(r.randint(1,8) for _ in range(2)); H=tuple(r.randint(1,8) for _ in range(2)); Q=tuple(r.randint(1,6) for _ in range(2))
 @lru_cache(None)
 def solve(t,c,g,e):
  g=list(g)
  if max(g)<=t:
   ready=[j for j in range(2) if g[j]<0 and 0<=c[2*j]<=t]
   if ready:
    j=min(ready,key=lambda j:(c[2*j],j));g[j]=t+H[j]
  g=tuple(g)
  if min(c)>=0:return sum(c[2*j+1]+Q[j] for j in range(2))/2
  a=[]
  for j in range(2):
   if c[2*j]<0:a.append(2*j)
   elif c[2*j+1]<0 and g[j]>=0 and max(c[2*j]+M[j],g[j])<=t:a.append(2*j+1)
  vals=[]
  for i in a:
   for k in range(2):
    if k and e>t:continue
    cc=list(c);cc[i]=t+(E[i] if k else L[i]);vals.append(solve(t,tuple(cc),g,cc[i] if k else e))
  f=[x for x in (*c,*g,e,*[c[2*j]+M[j] for j in range(2) if c[2*j]>=0]) if x>t]
  if f:vals.append(solve(min(f),c,g,e))
  return min(vals)
 xs=[];ys=[]
 for j in range(2):
  for k in range(2):
   c=[-1]*4;c[2*j]=(E if k else L)[2*j];ys.append(solve(0,tuple(c),(-1,-1),c[2*j] if k else 0))
   # 8 nodes: C1,M,L,C2 for each order; typed features and candidate marker
   x=[]
   for b in range(2):
    for typ in range(4):
     v=[float(typ==z) for z in range(4)]+[L[2*b+(typ==3)]/10 if typ in (0,3) else 0,E[2*b+(typ==3)]/10 if typ in (0,3) else 0,M[b]/10 if typ==1 else H[b]/10 if typ==2 else Q[b]/10 if typ==3 else 0,float(b==j and typ==0),float(b==j and typ==0 and k),0,0]
     if typ==0:v[-2]=min(max(0,L[2*b]-E[2*b]),max(0,L[2*b]-0))/10;v[-1]=max(M[b],H[b])/10
     x.append(v)
   xs.append(x)
 return xs,ys
X=[];Y=[]
for s in range(600):
 x,y=instance(s);X.extend(x);Y.extend(y)
X=torch.tensor(X);Y=torch.tensor(Y)/20
# directed precedence, reverse, shared AGV and edge competition
A=torch.zeros(4,8,8)
for b in (0,4):
 for i,j in [(0,1),(0,2),(1,3),(2,3)]:A[0,b+j,b+i]=1;A[1,b+i,b+j]=1
A[2,2,6]=A[2,6,2]=1
for i in (0,3,4,7):
 for j in (0,3,4,7):
  if i!=j:A[3,i,j]=1
class Net(torch.nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.enc=torch.nn.Linear(11,48);self.layers=torch.nn.ModuleList([torch.nn.Linear(48,48) for _ in range(8)]);self.gate=torch.nn.Linear(96,48);self.out=torch.nn.Sequential(torch.nn.Linear(96,64),torch.nn.ReLU(),torch.nn.Linear(64,1));self.att=torch.nn.MultiheadAttention(48,4,batch_first=True)
 def forward(self,x):
  marker=x[:,:,7:8];z=x.clone()
  if self.mode!='feedback':z[:,:,-2:]=0
  h=self.enc(z).relu()
  for l in range(2):
   if self.mode=='transformer':m=self.att(h,h,h,need_weights=False)[0]
   elif self.mode=='generic':
    a=A.sum(0).clamp(max=1);m=self.layers[l](a@h/(a.sum(-1,keepdim=True).clamp(min=1)))
   else:
    ms=[self.layers[4*l+r](A[r]@h/A[r].sum(-1,keepdim=True).clamp(min=1)) for r in range(4)]
    if self.mode=='feedback':
     g=self.gate(torch.cat([ms[0],ms[1]],-1)).sigmoid();m=g*ms[0]+(1-g)*ms[1]+ms[2]+ms[3]
    else:m=sum(ms)
   h=(h+m).relu()
  return self.out(torch.cat([h.mean(1),(h*marker).sum(1)],-1)).squeeze(-1)
rows=[]
for mode in ['generic','hetero','transformer','feedback']:
 for seed in [0,1,2]:
  torch.manual_seed(seed);net=Net(mode);opt=torch.optim.Adam(net.parameters(),lr=.002);t=perf_counter()
  for ep in range(15):
   for idx in torch.randperm(1600).split(64):
    loss=(net(X[idx])-Y[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
  train=perf_counter()-t
  with torch.no_grad():
   p=net(X[2000:]).reshape(-1,4);y=Y[2000:].reshape(-1,4);chosen=y.gather(1,p.argmin(1,keepdim=True)).flatten();best=y.min(1).values
   row=[mode,seed,float((p-y).abs().mean()*20),float((chosen-best).mean()*20),float((chosen==best).float().mean()),float((chosen.mean()/best.mean()-1)*100),train];rows.append(row);print(row,flush=True)
with open('/mnt/data/probe434.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','seed','mae','regret','optimal_rate','relative_loss_pct','train_seconds']);w.writerows(rows)
