import os,sys,time,random,csv,inspect
import numpy as np,torch
from torch import nn
from probe4345 import E,Net,evaluate,train
ROOT=os.path.dirname(os.path.abspath(__file__)); SCALES=[(10,4),(30,8),(60,16)]; CASES=30; NDEMO=80; NEP=120

def save(name,header,rows):
 with open(f'{ROOT}/{name}.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
def teacher(e,s,rank=None):
 ee,ss=e.snapshot(s);aa=ee.actions(ss);ks=sorted(range(len(aa)),key=lambda k:ee.mech(ss,aa[k]))[:3] if rank is None else rank[:3]
 return min(ks,key=lambda k:ee.run(ee.step(ss,aa[k]),'mechanism')[0])
def data():
 rng=random.Random(2026);ds=[]
 for ep in range(NDEMO):
  n,w=SCALES[ep%2];e=E(n,w,300000+ep);s=e.ready();traj=[]
  while True:
   o=e.obs(s);a=e.actions(s);i=teacher(e,s);k=rng.randrange(len(a)) if rng.random()<.1 else i
   ns,r,d=e.next(s,a[k]);traj.append((o,i,r));s=ns
   if d:break
  ret=0
  for o,i,r in reversed(traj):ret+=r;ds.append((o,i,ret))
  if (ep+1)%20==0:print('demo',ep+1,len(ds),flush=True)
 torch.save(ds,f'{ROOT}/probe4346_demo.pt')
def pretrain(net,seed):
 ds=torch.load(f'{ROOT}/probe4346_demo.pt',weights_only=False);rng=random.Random(seed);opt=torch.optim.Adam(net.parameters(),lr=.001);cur=[]
 for ep in range(4):
  ids=list(range(len(ds)));rng.shuffle(ids);acc=[];ces=[]
  for start in range(0,len(ids),32):
   b=[ds[i] for i in ids[start:start+32]];q,v=net([x[0] for x in b]);ce=-torch.stack([p.log_softmax(0)[x[1]] for p,x in zip(q,b)]).mean();rr=torch.tensor([x[2] for x in b]);loss=ce+.05*(v-rr).square().mean();acc.append(sum(int(p.argmax())==x[1] for p,x in zip(q,b))/len(b));ces.append(float(ce.detach()));opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
  cur.append((ep+1,np.mean(acc),np.mean(ces)));print('bc',seed,*cur[-1],flush=True)
 return cur
# Reuse exact previous PPO update logic, with shared scenario pool and initial network.
# Both scratch and pretrained use identical RL budget, optimizer and scenario schedule.
src=inspect.getsource(train).replace('def train(mode,seed,episodes):','def finetune(mode,seed,episodes,net):').replace("net=Net(mode!='generic');",'').replace('lr=.001','lr=.0003').replace('(10,4) if ep%3==0 else (30,8)','(10,4) if ep%2==0 else (30,8)').replace('100000+seed*10000+ep','400000+ep')
exec(src,dict(train.__globals__),globals())
@torch.no_grad()
def run(e,net,mode):
 s=e.ready();tm=mx=rew=count=0
 while True:
  a=e.actions(s);t=time.perf_counter()
  if mode=='mechanism':i=min(range(len(a)),key=lambda k:e.mech(s,a[k]))
  elif mode=='rollout':i=teacher(e,s)
  elif mode=='policy':i=int(net.single(e.obs(s))[0].argmax())
  elif mode=='search':
   q,_=net.single(e.obs(s));i=teacher(e,s,q.topk(min(3,len(q))).indices.tolist())
  elif mode=='short':
   ee,ss=e.snapshot(s);q,_=net.single(ee.obs(ss));ks=q.topk(min(3,len(q))).indices.tolist();vs=[]
   for k in ks:
    ns,r,d=ee.next(ss,ee.actions(ss)[k]);vs.append(r+(0 if d else float(net.single(ee.obs(ns))[1])))
   i=ks[int(np.argmax(vs))]
  dt=time.perf_counter()-t;tm+=dt;mx=max(mx,dt);s,r,d=e.next(s,a[i]);rew+=r;count+=1
  if d:
   flow=float(np.mean(np.array(s[1][4::5])-e.arr));assert abs(flow+rew*30/e.n)<1e-6;return flow,tm,mx,count
HEADER=['architecture','seed','method','orders','case','flow','seconds','max_decision_seconds','decisions']
def test(net,arch,seed,method,mode):
 rows=[]
 for n,w in SCALES:
  for j in range(CASES):rows.append([arch,seed,method,n,j,*run(E(n,w,500000+j),net,mode)])
  print('eval',arch,seed,method,n,round(np.mean([r[5] for r in rows if r[3]==n]),4),flush=True)
  save(f'probe4346_{arch}_{seed}_{method}',HEADER,rows)
def main():
 cmd=sys.argv[1]
 if cmd=='data':data();return
 if cmd=='baseline':
  for m in ['mechanism','rollout']:test(None,'baseline',-1,m,m)
  return
 arch=sys.argv[2];seed=int(sys.argv[3]);torch.manual_seed(seed);net=Net(arch=='feedback');t=time.perf_counter()
 if cmd=='train':
  bc=pretrain(net,seed);torch.save(net.state_dict(),f'{ROOT}/probe4346_{arch}_{seed}_bc.pt');save(f'probe4346_{arch}_{seed}_bc_curve',['epoch','accuracy','ce'],bc);test(net,arch,seed,'bc','policy');net,meta,cur=finetune('ppo',seed,NEP,net);tag='bcppo'
 elif cmd=='scratch':net,meta,cur=finetune('ppo',seed,NEP,net);tag='scratch'
 elif cmd in ['search','short']:
  net.load_state_dict(torch.load(f'{ROOT}/probe4346_{arch}_{seed}_bcppo.pt',weights_only=True));test(net,arch,seed,cmd,cmd);return
 torch.save(net.state_dict(),f'{ROOT}/probe4346_{arch}_{seed}_{tag}.pt');save(f'probe4346_{arch}_{seed}_{tag}_curve',['episode','flow'],enumerate(cur,1));print('trained',arch,seed,tag,meta,round(time.perf_counter()-t,2),flush=True);test(net,arch,seed,tag,'policy')
if __name__=='__main__':main()
