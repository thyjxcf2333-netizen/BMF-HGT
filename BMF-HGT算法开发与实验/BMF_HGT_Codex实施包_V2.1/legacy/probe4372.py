"""Fresh held-out mechanism pilot; reuse checkpoints, no new training.
Graph-guided root ranking plus model rollout; optional second conditional move.
"""
import time,sys,random,os
import numpy as np,pandas as pd,torch
from probe4345 import E,Net
from probe4347 import make,choose,subset
from probe4353 import roll
from probe4371 import snapshot
ROOT=os.path.dirname(__file__);torch.set_num_threads(1)

def load():
 nets={}
 for i in range(2):
  for name,arch,mode in [('gnn','gnn','value'),('rel','rel','value'),('action','action','value'),('choice','action','choice')]:
   m=make(arch);m.load_state_dict(torch.load(f'{ROOT}/probe4347_{arch}_{mode}_{i}.pt',weights_only=True));nets[name,i]=m.eval()
  for name,tag in [('bc','bc'),('ppo','bcppo'),('scratch','scratch')]:
   m=Net(True);m.load_state_dict(torch.load(f'{ROOT}/probe4346_feedback_{i}_{tag}.pt',weights_only=True));nets[name,i]=m.eval()
 return nets

def roots(e,s,ks,aa):
 ids,cp=snapshot(e,s);rr=np.array([[2*np.searchsorted(ids,aa[k][0])+(aa[k][1]!=0),aa[k][2]] for k in ks],dtype=np.int64);return cp,rr

def calc(cp,rr,i):
 r=np.full(2*len(cp[0]),-1,np.int64);return roll(*cp,r,r,rr[i])

def joint(cp,rr,idx):
 vals=[];plans=[];cs=[];idx=idx[:2]
 for i in idx:
  v,p,c=calc(cp,rr,i);vals.append(v);plans.append(p);cs.append(c)
 best=int(np.argmin(vals));bv=vals[best];bi=idx[best];cnt=len(idx)
 ref=cs[0][:,4];w=len(cp[3]);d=cp[1];n=len(cp[0]);rk=np.full(2*n,-1,np.int64);pref=rk.copy()
 for h,i in enumerate(idx):
  p=plans[h];c=cs[h];pool=[]
  for pos,(u,z) in enumerate(p[1:13],1):
   j=u//2;k=cp[2][j];alt=k if z>=w else w+np.argmin(cp[4]);gain=max(0,(cp[3][z] if z<w else cp[4][z-w]+1)-(cp[3][alt] if alt<w else cp[4][alt-w]+1));delay=max(0,c[j,4]-ref[j]);tail=d[j,4]+(max(d[j,1],d[j,2]) if u%2==0 else 0)
   pool.append((delay*(1+gain)+.1*gain+.001*tail-.00001*pos,int(u),int(alt)))
  if pool:
   _,u,z=max(pool);rk[u]=0;pref[u]=z;v,_,_=roll(*cp,rk,pref,rr[i]);rk[u]=-1;pref[u]=-1;cnt+=1
   if v<bv:bv=v;bi=i
 return bi,bv,cnt

@torch.inference_mode()
def states(cases):
 nets=load();rows=[];t0=time.perf_counter()
 for n,w in [(30,8),(60,16),(120,32)]:
  for j in range(cases):
   e=E(n,w,43729000+n*1000+j);s=e.ready();target=int((j%3+.5)*2*n/3);step=0
   while step<target or len(e.actions(s))<2:
    aa=e.actions(s);ks=choose(e,s);s,_,done=e.next(s,aa[ks[0]]);step+=1
    if done:break
   if step>=2*n:continue
   aa=e.actions(s);ks=choose(e,s);cp,rr=roots(e,s,ks,aa);y=np.array([calc(cp,rr,i)[0] for i in range(len(ks))]);opt=y.min();base=y[0];o=subset(e.obs(s),ks)
   rranks={k:v([o])[0][0].argsort(descending=True).tolist() for k,v in nets.items()}
   for (name,seed),idx in {**rranks,('mechanism',-1):list(range(len(ks)))}.items():
    for k in [1,2,4]:
     vv=min(y[idx[:k]]);rows.append([n,j,step,len(ks),name,seed,k,vv,opt,base,vv-opt,min(k,len(ks))])
   for name,seed,idx in [('action_joint',i,rranks['action',i]) for i in range(2)]+[('mechanism_joint',-1,list(range(len(ks))))]:
    i,v,cnt=joint(cp,rr,idx);rows.append([n,j,step,len(ks),name,seed,4,v,opt,base,y[i]-opt,cnt])
  pd.DataFrame(rows,columns=['orders','case','step','candidates','method','seed','budget','predicted_flow','root_oracle','initial_flow','root_regret','evals']).to_csv(ROOT+'/probe4372_states.csv',index=False);print('states',n,len(rows),'elapsed',round(time.perf_counter()-t0,1),flush=True)

@torch.inference_mode()
def online(cases):
 nets=load();path=ROOT+'/probe4372_online.csv';out=pd.read_csv(path).values.tolist() if os.path.exists(path) else [];t0=time.perf_counter()
 completed={(int(r[0]),int(r[1])) for r in out if sum(1 for q in out if q[:2]==r[:2])==19}
 for n,w in [(30,8),(60,16),(120,32)]:
  if len(sys.argv)>3 and n!=int(sys.argv[3]):continue
  for j in range(cases):
   if (n,j) in completed:continue
   configs=[('mechanism',-1),('mechanism2',-1),('mechanism4',-1)]+[(name,i) for name in ('gnn','rel','action','choice','ppo','scratch','action2','action_joint') for i in range(2)]
   random.Random(j+n).shuffle(configs)
   for mode,seed in configs:
    e=E(n,w,43739000+n*1000+j);s=e.ready();tm=0.;ev=0;dcount=0
    while True:
     t=time.perf_counter_ns();aa=e.actions(s);ks=choose(e,s);k=0;cnt=0
     if len(ks)>1:
      if mode.startswith('mechanism'):
       if mode!='mechanism':
        cp,rr=roots(e,s,ks,aa);idx=list(range(min(len(ks),int(mode[-1]))));k=min(idx,key=lambda i:calc(cp,rr,i)[0]);cnt=len(idx)
      else:
       name='action' if mode.startswith('action') else mode
       q=nets[name,seed]([subset(e.obs(s),ks)])[0][0];idx=q.argsort(descending=True).tolist();k=idx[0]
       if mode in ('action2','action_joint'):
        cp,rr=roots(e,s,ks,aa)
        if mode=='action2':k=min(idx[:2],key=lambda i:calc(cp,rr,i)[0]);cnt=min(2,len(idx))
        else:k,_,cnt=joint(cp,rr,idx)
     tm+=(time.perf_counter_ns()-t)/1e6;ev+=cnt;dcount+=1;s,_,done=e.next(s,aa[ks[k]])
     if done:break
    out.append([n,j,mode,seed,np.mean(np.array(s[1][4::5])-e.arr),tm,ev,dcount])
   pd.DataFrame(out,columns=['orders','case','method','seed','flow','ms','evals','decisions']).to_csv(ROOT+'/probe4372_online.csv',index=False);print('online',n,j,len(out),round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='states':states(int(sys.argv[2]))
 else:online(int(sys.argv[2]))
