"""Route selection diagnostic; same environment and compiled rollout; reuse trained checkpoints."""
import os,time,random,sys
import numpy as np,pandas as pd,torch
from probe4345 import E
from probe4347 import choose,subset,make
from probe4353 import roll
ROOT=os.path.dirname(__file__);torch.set_num_threads(1)
def fast_cost(e,s,aa,ks):
 t,c,b,m,g=s;ids=np.flatnonzero(e.arr<=t)
 cp=(e.arr[ids].astype(np.int64),e.d[ids].astype(np.int64),e.station[ids].astype(np.int64),e.local.astype(np.int64),e.edge.astype(np.int64),e.agv,int(t),np.asarray(c,dtype=np.int64).reshape(-1,5)[ids],np.asarray(b,dtype=np.int64),np.asarray(m,dtype=np.int64),np.asarray(g,dtype=np.int64))
 r=np.full(2*len(ids),-1,np.int64);out=[]
 for k in ks:
  j,p,z=aa[k];j=int(np.searchsorted(ids,j));v,_,_=roll(*cp,r,r,np.array([2*j+(p!=0),z],np.int64));out.append(v)
 return np.asarray(out)
def validate():
 ncheck=0;mx=0
 for n,w in [(30,8),(60,16),(120,32)]:
  for case in range(2):
   e=E(n,w,436000+case);s=e.ready();i=0
   while True:
    aa=e.actions(s);ks=choose(e,s);k=ks[0]
    if i%(n//3)==0:
     ee,ss=e.snapshot(s);a=ee.actions(ss);old=np.array([ee.run(ee.step(ss,a[k]),'mechanism')[0] for k in ks]);new=fast_cost(e,s,aa,ks);mx=max(mx,float(np.max(abs(old-new))));assert np.allclose(old,new,rtol=0,atol=1e-10),(n,i,old,new);ncheck+=len(ks)
    s,_,d=e.next(s,aa[k]);i+=1
    if d:break
 print('validated candidate evaluations',ncheck,'max difference',mx,flush=True)
@torch.inference_mode()
def run(n,w,case,mode,net,threshold):
 e=E(n,w,43690000+n*1000+case);s=e.ready();tm=0;times=[];rolls=0;triggers=0
 while True:
  t=time.perf_counter_ns();aa=e.actions(s);ks=choose(e,s);k=ks[0];cnt=0
  if len(ks)>1 and mode!='rule':
   if mode=='A':
    sel=ks[:3];k=sel[int(fast_cost(e,s,aa,sel).argmin())];cnt=len(sel)
   else:
    q=net([subset(e.obs(s),ks)])[0][0];idx=q.argsort(descending=True).tolist();k=ks[idx[0]];gap=float(q[idx[0]]-q[idx[1]])
    if mode=='C' and gap<=threshold:
     sel=[ks[j] for j in idx[:3]];k=sel[int(fast_cost(e,s,aa,sel).argmin())];cnt=len(sel)
  dt=(time.perf_counter_ns()-t)/1000;tm+=dt;times.append(dt);rolls+=cnt;triggers+=cnt>0
  s,_,done=e.next(s,aa[k]);
  if done:return [np.mean(np.array(s[1][4::5])-e.arr),tm/1000,np.percentile(times,95),max(times),rolls,triggers]
def main():
 validate();nets=[]
 for i in range(2):
  net=make('action');net.load_state_dict(torch.load(f'{ROOT}/probe4347_action_value_{i}.pt',weights_only=True));nets.append(net.eval())
 th=np.load(ROOT+'/probe4348_threshold.npy');rows=[];cases=int(sys.argv[1]);start=time.perf_counter()
 for n,w in [(30,8),(60,16),(120,32)]:
  for j in range(cases):
   cfg=[('rule',-1),('A',-1)]+[(m,i) for m in ['B','C'] for i in range(2)];random.Random(n+j).shuffle(cfg)
   for m,i in cfg:rows.append([n,j,i,m,*run(n,w,j,m,nets[max(i,0)],th[max(i,0)])])
   pd.DataFrame(rows,columns=['orders','case','seed','route','flow','ms','p95_us','max_us','rollouts','triggers']).to_csv(ROOT+'/route_screen_436.csv',index=False)
   print('completed',n,j+1,'of',cases,'elapsed',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':main()
