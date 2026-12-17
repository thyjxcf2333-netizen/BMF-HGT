import time,random,csv,os,sys
import numpy as np, torch
from torch import nn
from probe4345 import E,Net
torch.set_num_threads(1); ROOT=os.path.dirname(__file__); SCALES=[(10,4),(30,8),(60,16)]
def choose(e,s):
 a=e.actions(s);return sorted(range(len(a)),key=lambda k:e.mech(s,a[k]))[:8]
def subset(o,ks):
 x,f,t,a,b,z=o;return x,f,t,a[ks],b[ks],z[ks]
def labels(e,s,ks):
 ee,ss=e.snapshot(s);a=ee.actions(ss);return torch.tensor([ee.run(ee.step(ss,a[k]),'mechanism')[0]*ee.n/10 for k in ks],dtype=torch.float32)
def data(episodes,scales,base,points):
 rng=random.Random(base);ds=[]
 for ep in range(episodes):
  n,w=scales[ep%len(scales)];e=E(n,w,base+ep);s=e.ready();j=0;sample=set(rng.sample(range(2*n),min(points,2*n)))
  while True:
   a=e.actions(s);ks=choose(e,s);k=ks[0]
   if j in sample and len(ks)>1:
    y=labels(e,s,ks);ds.append((n,base+ep,subset(e.obs(s),ks),y-y.mean()));k=ks[int(y.argmin())]
   if rng.random()<.15:k=rng.choice(ks)
   s,r,d=e.next(s,a[k]);j+=1
   if d:break
 return ds
class RelLayer(nn.Module):
 def __init__(self,h=32):
  super().__init__();self.q=nn.Linear(h,h);self.k=nn.Linear(h,h);self.v=nn.Linear(h,h);self.rel=nn.Embedding(72,h);self.rs=nn.Embedding(72,1);self.norm=nn.LayerNorm(h);self.ff=nn.Sequential(nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,h));self.norm2=nn.LayerNorm(h)
 def forward(self,h,f,t,r):
  q=self.q(h)[t];k=self.k(h)[f];v=self.v(h)[f]+self.rel(r);s=(q*k).sum(-1)/h.shape[1]**.5+self.rs(r).flatten();mx=torch.full((len(h),),-1e9).scatter_reduce_(0,t,s.detach(),reduce='amax',include_self=True);w=(s-mx[t]).exp();den=torch.zeros(len(h)).index_add_(0,t,w).clamp_min(1e-8);m=torch.zeros_like(h).index_add_(0,t,v*(w/den[t])[:,None]);h=self.norm(h+m);return self.norm2(h+self.ff(h))
class ActionNet(nn.Module):
 def __init__(self,conditional=True):
  super().__init__();self.conditional=conditional;h=32;self.enc=nn.Linear(16,h);self.layers=nn.ModuleList(RelLayer(h) for _ in range(2));self.aq=nn.Sequential(nn.Linear(2*h+6,h),nn.GELU(),nn.Linear(h,h));self.ak=nn.Linear(h,h);self.av=nn.Linear(h,h);self.head=nn.Sequential(nn.Linear(3*h+6,64),nn.GELU(),nn.Linear(64,1))
 def forward(self,obs):
  X=[];F=[];T=[];A=[];B=[];Z=[];G=[];AG=[];lens=[];off=0
  for i,(x,f,t,a,b,z) in enumerate(obs):
   X.append(x);F.append(f+off);T.append(t+off);A.append(a+off);B.append(b+off);Z.append(z);G.append(torch.full((len(x),),i,dtype=torch.long));AG.append(torch.full((len(a),),i,dtype=torch.long));lens.append(len(a));off+=len(x)
  x,f,t,a,b,z,g,ag=map(torch.cat,(X,F,T,A,B,Z,G,AG));typ=x[:,:6].argmax(1);r=typ[f]*6+typ[t];f,t,r=torch.cat([f,t]),torch.cat([t,f]),torch.cat([r,r+36]);h=self.enc(x)
  for layer in self.layers:h=layer(h,f,t,r)
  if self.conditional:
   qq=self.aq(torch.cat([h[a],h[b],z],1));kk=self.ak(h);vv=self.av(h);ctx=[];start=0
   for i,l in enumerate(lens):
    end=start+l;idx=g==i;ctx.append((qq[start:end]@kk[idx].T/32**.5).softmax(-1)@vv[idx]);start=end
   ctx=torch.cat(ctx)
  else:
   cnt=torch.bincount(g,minlength=len(obs)).float().clamp_min(1);ctx=(torch.zeros(len(obs),32).index_add_(0,g,h)/cnt[:,None])[ag]
  return list(self.head(torch.cat([h[a],h[b],ctx,z],1)).flatten().split(lens)),None
def make(arch):return Net(False) if arch=='gnn' else ActionNet(arch!='rel')
def train(ds,arch,mode,seed,epochs=8):
 torch.manual_seed(seed);rng=random.Random(seed);net=make(arch);opt=torch.optim.Adam(net.parameters(),lr=.001);cur=[]
 for ep in range(epochs):
  ids=list(range(len(ds)));rng.shuffle(ids);ls=[]
  for start in range(0,len(ids),24):
   batch=[ds[i] for i in ids[start:start+24]];q,_=net([b[2] for b in batch]);loss=[]
   for p,b in zip(q,batch):
    y=b[3];p=p-p.mean();ce=-p.log_softmax(0)[y.argmin()];soft=-(torch.softmax(-y/.5,0)*p.log_softmax(0)).sum();reg=nn.functional.smooth_l1_loss(p,-y);loss.append(ce if mode=='choice' else reg+.5*soft)
   l=torch.stack(loss).mean();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();ls.append(float(l.detach()))
  cur.append(np.mean(ls))
 print('trained',arch,mode,seed,len(ds),round(cur[0],4),round(cur[-1],4),flush=True);return net,cur
@torch.no_grad()
def ranking(net,ds,arch,mode,seed):
 rows=[]
 for start in range(0,len(ds),32):
  b=ds[start:start+32];q,_=net([x[2] for x in b]);
  for p,(n,case,o,y) in zip(q,b):
   diff=float(y[int(p.argmax())]-y.min());rows.append([arch,mode,seed,n,case,diff,int(diff<1e-6),float(((p-p.mean()+y).abs()).mean()) if mode=='value' else float('nan')])
 return rows
@torch.no_grad()
def run(e,net,method):
 s=e.ready();tm=0.;count=0;evals=0;mx=0
 while True:
  t=time.perf_counter();a=e.actions(s);ks=choose(e,s);k=ks[0]
  if method in ['rollout2','rollout3','rollout8']:
   ks=ks[:int(method[-1])];k=ks[int(labels(e,s,ks).argmin())];evals+=len(ks)
  elif method in ['direct','search2','search3'] and len(ks)>1:
   q,_=net([subset(e.obs(s),ks)]);top=q[0].topk(min(len(ks),1 if method=='direct' else int(method[-1]))).indices.tolist();sel=[ks[i] for i in top];k=sel[0]
   if method!='direct':k=sel[int(labels(e,s,sel).argmin())];evals+=len(sel)
  dt=time.perf_counter()-t;tm+=dt;mx=max(mx,dt);count+=1;s,r,d=e.next(s,a[k])
  if d:return np.mean(np.array(s[1][4::5])-e.arr),tm,mx,count,evals
def write(path,header,rows):
 with open(path,'w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='data':
  tag,ep,base=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);ds=data(ep,SCALES[:2] if tag.startswith('train') else SCALES,base,10 if tag.startswith('train') else 6);torch.save(ds,ROOT+'/probe4347_'+tag+'.pt');print(tag,len(ds),sum(len(x[3]) for x in ds),flush=True)
 elif cmd=='train':
  import glob
  ds=sum([torch.load(p,weights_only=False) for p in sorted(glob.glob(ROOT+'/probe4347_train*.pt'))],[]);test=sum([torch.load(p,weights_only=False) for p in sorted(glob.glob(ROOT+'/probe4347_test*.pt'))],[]);arch,mode,seed=sys.argv[2],sys.argv[3],int(sys.argv[4]);net,curve=train(ds,arch,mode,seed);tag=f'{arch}_{mode}_{seed}';torch.save(net.state_dict(),ROOT+'/probe4347_'+tag+'.pt');write(ROOT+'/probe4347_rank_'+tag+'.csv',['arch','mode','seed','orders','case','regret_sumflow_div10','optimal','mae'],ranking(net,test,arch,mode,seed));write(ROOT+'/probe4347_curve_'+tag+'.csv',['epoch','loss'],enumerate(curve,1))
 elif cmd=='eval':
  arch,mode,seed=sys.argv[2],sys.argv[3],int(sys.argv[4]);method=sys.argv[5];n,w=SCALES[int(sys.argv[6])];net=None
  if arch!='baseline':net=make(arch);net.load_state_dict(torch.load(ROOT+f'/probe4347_{arch}_{mode}_{seed}.pt',weights_only=True));net.eval()
  rows=[]
  for j in range(30):rows.append([arch,mode,seed,method,n,j,*run(E(n,w,630000+j),net,method)])
  print('eval',arch,mode,seed,method,n,round(np.mean([r[6] for r in rows]),4),flush=True);write(ROOT+f'/probe4347_eval_{arch}_{mode}_{seed}_{method}_{n}.csv',['arch','mode','seed','method','orders','case','flow','seconds','max_seconds','decisions','rollouts'],rows)
