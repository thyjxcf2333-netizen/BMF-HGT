import csv,time,math,random,os,sys
import numpy as np, torch
from probe4347 import make,choose,subset,labels
from probe4345 import E
ROOT=os.path.dirname(__file__);torch.set_num_threads(1)
def load(seed):
 net=make('action');net.load_state_dict(torch.load(f'{ROOT}/probe4347_action_value_{seed}.pt',weights_only=True));return net.eval()
def rank(e,s,net):
 ks=choose(e,s)
 if len(ks)==1:return ks,float('inf')
 q=net([subset(e.obs(s),ks)])[0][0];p=q.argsort(descending=True).tolist();return [ks[i] for i in p],float(q[p[0]]-q[p[1]])
def calibrate(net,seed):
 rows=[]
 for j in range(24):
  e=E(30,8,810000+j);s=e.ready();rng=random.Random(930000+j);sample=set(rng.sample(range(60),12));i=0
  while True:
   a=e.actions(s);ks,gap=rank(e,s,net);k=ks[0]
   if i in sample and len(ks)>1:
    y=labels(e,s,ks[:3]).numpy();rows.append([seed,j,i,gap,float(y[0]-min(y)),len(ks)]);k=ks[int(y.argmin())]
   s,_,done=e.next(s,a[k]);i+=1
   if done:break
 return rows
def score(e,s):return e.run(s,'mechanism')[0]
def treeplan(e,s,rootks,method):
 aa=e.actions(s);roots=[];cnt=0
 for k in rootks[:3]:
  ns,_,done=e.next(s,aa[k]);v=score(e,ns);cnt+=1;roots.append(dict(k=k,s=ns,done=done,best=v,total=v,n=1,children=None,used=0))
 if method=='beam':
  for r in sorted(roots,key=lambda r:r['best'])[:2]:
   if r['done']:continue
   a=e.actions(r['s']);ids=choose(e,r['s'])[:2]
   for k in ids:
    ns,_,_=e.next(r['s'],a[k]);v=score(e,ns);cnt+=1;r['best']=min(r['best'],v)
  return min(roots,key=lambda r:r['best'])['k'],cnt
 # Restricted depth-2 UCT (not unrestricted MCTS). Same 7 rollout cap as beam.
 for r in roots:r['children']=[] if r['done'] else choose(e,r['s'])[:4]
 while cnt<7:
  cand=[r for r in roots if r['used']<len(r['children'])]
  if not cand:break
  r=min(cand,key=lambda r:r['total']/r['n']-.3*math.sqrt(math.log(cnt+1)/r['n']))
  k=r['children'][r['used']];a=e.actions(r['s']);ns,_,_=e.next(r['s'],a[k]);v=score(e,ns);cnt+=1;r['used']+=1;r['n']+=1;r['total']+=v;r['best']=min(r['best'],v)
 return min(roots,key=lambda r:r['total']/r['n'])['k'],cnt
@torch.no_grad()
def run(e,net,method,threshold,case):
 s=e.ready();tm=0;mx=0;calls=0;eligible=0;search=0;dec=0;rng=random.Random(333000+case)
 while True:
  t=time.perf_counter();a=e.actions(s);ks=choose(e,s);k=ks[0];cnt=0
  if len(ks)>1:
   eligible+=1
   if method.startswith('baseline'):
    sel=ks[:int(method[-1])];k=sel[int(labels(e,s,sel).argmin())];cnt=len(sel)
   else:
    ks,gap=rank(e,s,net);k=ks[0]
    if method in ['beam','uct']:
     ee,ss=e.snapshot(s);k,cnt=treeplan(ee,ss,ks,method)
    elif method=='fixed3' or (method=='adaptive' and gap<=threshold) or (method=='random50' and rng.random()<.5):
     sel=ks[:3];k=sel[int(labels(e,s,sel).argmin())];cnt=len(sel)
  dt=time.perf_counter()-t;tm+=dt;mx=max(mx,dt);dec+=1;calls+=cnt;search+=cnt>0;s,_,done=e.next(s,a[k])
  if done:return [float(np.mean(np.array(s[1][4::5])-e.arr)),tm,mx,dec,eligible,search,calls]
def write(name,header,rows):
 with open(f'{ROOT}/{name}','w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
if __name__=='__main__':
 nets=[load(i) for i in range(2)]
 if sys.argv[1]=='cal':
  cal=[];th=[]
  with torch.no_grad():
   for i,net in enumerate(nets):
    c=calibrate(net,i);cal+=c;th.append(float(np.median([r[3] for r in c])));print('calibration',i,len(c),th[-1],flush=True)
  write('probe4348_calibration.csv',['seed','case','decision','gap','search_gain_sumflow_div10','candidates'],cal)
  np.save(ROOT+'/probe4348_threshold.npy',th)
 else:
  n,start,end=map(int,sys.argv[1:4]);w={30:8,60:16}[n];th=np.load(ROOT+'/probe4348_threshold.npy');rows=[];header=['orders','case','seed','method','flow','seconds','max_seconds','decisions','eligible','searches','rollouts']
  for j in range(start,end):
   configs=[(-1,'baseline2'),(-1,'baseline3'),(0,'beam'),(0,'uct')]+[(i,m) for i in range(2) for m in ['direct','fixed3','adaptive','random50']]
   random.Random(19+j).shuffle(configs)
   for i,m in configs:rows.append([n,j,i,m,*run(E(n,w,850000+j),nets[max(i,0)],m,th[max(i,0)],j)])
   write(f'probe4348_{n}_{start}.csv',header,rows)
   print('test',n,j,len(rows),flush=True)
