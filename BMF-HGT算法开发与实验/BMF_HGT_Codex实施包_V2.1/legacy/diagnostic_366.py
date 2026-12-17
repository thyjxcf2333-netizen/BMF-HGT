import random, csv, time, copy, statistics as st
from pathlib import Path
# job: release, actual durations [local C1, edge C1, M, AGV, local C2, edge C2, tail], noisy estimates
# state stage 0 ready C1,1 running C1,2 parallel M/G,3 ready C2,4 running C2,5 tail,6 done
# actual durations hidden from policy; simulator reveals completion events only.
def scenario(seed,kind):
 r=random.Random(seed); jobs=[]; t=0
 for i in range(8):
  if i: t+=r.randint(0,4) if kind in ('D1','D5') else 0
  base=[6,3,r.randint(2,6),r.randint(2,6),6,3,r.randint(2,8)]
  actual=base.copy()
  for k in ([3] if kind=='D2' else [0,1,4,5] if kind=='D3' else [0,1,2,3,4,5,6] if kind=='D5' else []):actual[k]=max(1,base[k]+r.randint(-2,3))
  jobs.append((t,actual,base))
 return jobs
# state per job [stage, compute remaining, machine remaining, AGV remaining (-1 queued), tail remaining, completion]; edge owner, AGV owner
# dedicated local per job; shared edge and AGV; FIFO AGV by readiness time (stored separately)
def init(n):return [[-1,0,0,0,0,-1,-1] for _ in range(n)],-1,-1

def advance(s,t,jobs,forecast=False):
 a,e,g=s
 for i,x in enumerate(a):
  if x[0]==-1 and jobs[i][0]<=t:x[0]=0
 for i,x in enumerate(a):
  d=jobs[i][1]
  if x[0] in (1,4) and x[1]==0:
   if e==i:e=-1
   if x[0]==1:x[0]=2;x[2]=d[2];x[3]=-1;x[6]=t
   else:x[0]=5;x[4]=d[6]
  if x[0]==2 and x[2]==0 and x[3]==0:x[0]=3
  if x[0]==5 and x[4]==0:x[0]=6;x[5]=t
 if g>=0 and a[g][3]==0:g=-1
 if g<0:
  q=[i for i,x in enumerate(a) if x[0]==2 and x[3]==-1]
  if q:g=min(q,key=lambda i:(a[i][6],i));a[g][3]=jobs[g][1][3]
 return a,e,g

def actions(s):
 a,e,g=s;return [(i,k) for i,x in enumerate(a) if x[0] in (0,3) for k in (0,1) if k==0 or e<0]
def dispatch(s,act,jobs):
 a,e,g=s;i,k=act;x=a[i];x[1]=jobs[i][1][(0 if x[0]==0 else 4)+k];x[0]+=1
 return a,i if k else e,g

def tick(s):
 for x in s[0]:
  for k in (1,2,3,4):
   if x[k]>0:x[k]-=1
 return s

def rank(s,act,est,cross=False):
 a,e,g=s;i,k=act;x=a[i];d=est[i];p=d[(0 if x[0]==0 else 4)+k];tail=d[6]
 if x[0]==0:
  tail+=max(d[2],d[3])+min(d[4:6])
  if cross:
   backlog=sum(dj[3] for j,dj in enumerate(est) if j!=i and a[j][0]==2 and a[j][3]==-1)+(est[g][3] if g>=0 else 0)
   tail+=max(d[2],d[3]+max(0,backlog-p))-max(d[2],d[3])-d[3]
 return tail-p

def rollout(s,t,act,est,releases):
 # only released jobs, estimated durations; residuals of running tasks replaced by estimates (not actual)
 s=copy.deepcopy(s); js=[(releases[i],d,d) for i,d in enumerate(est)];s=dispatch(s,act,js)
 while t<2000:
  aa=actions(s)
  while aa:
   b=max(aa,key=lambda z:(rank(s,z,est),-z[0],z[1]));s=dispatch(s,b,js);aa=actions(s)
  if all(x[0] in (-1,6) for x in s[0]):return sum(x[5]-releases[i] for i,x in enumerate(s[0]) if x[0]==6)
  t+=1;s=advance(tick(s),t,js)
 raise RuntimeError('timeout')

def run(jobs,policy):
 n=len(jobs);s=init(n);t=0;evals=0;elapsed=0; starts={}; est=[j[2] for j in jobs]; rel=[j[0] for j in jobs]
 while t<2000:
  s=advance(s,t,jobs)
  if all(x[0]==6 for x in s[0]):return sum(x[5]-rel[i] for i,x in enumerate(s[0]))/n,t,evals,elapsed
  aa=actions(s)
  while aa:
   clock=time.perf_counter(); a,e,g=s
   # mask unreleased jobs and actual remaining times; elapsed time since resource start not used, conservative estimate of residual.
   known=[(d if policy not in ('C','G0') else [6,3,4,4,6,3,5]) if a[i][0]>=0 else [6,3,4,4,6,3,5] for i,d in enumerate(est)]
   if policy=='C':b=min(aa,key=lambda z:(known[z[0]][(0 if a[z[0]][0]==0 else 4)+z[1]],z[0],-z[1]))
   else:
    snap=copy.deepcopy(s)
    for i,x in enumerate(snap[0]):
     d=known[i]
     for k in (1,2,3,4):
      if x[k]>0:x[k]=d[(1 if e==i else 0)+(4 if x[0]==4 else 0)] if k==1 else d[{2:2,3:3,4:6}[k]]
    # unseen releases never enter forecast
    rr=[rel[i] if a[i][0]>=0 else 100000 for i in range(n)]
    if policy=='G0':known=[[6,3,4,4,6,3,5] for _ in range(n)]
    cand=sorted(aa,key=lambda z:(-rank(snap,z,known,policy=='X2'),z))[:2]
    b=min(cand,key=lambda z:(rollout(snap,t,z,known,rr),z));evals+=len(cand)
   elapsed+=time.perf_counter()-clock;s=dispatch(s,b,jobs);aa=actions(s)
  t+=1;s=tick(s)
 raise RuntimeError('timeout')
if __name__=='__main__':
 rows=[]
 for kind in ('D0','D1','D2','D3','D5'):
  for seed in range(100):
   jobs=scenario(seed,kind)
   for p in ('C','G0','G2','X2'):
    rows.append((kind,seed,p,*run(jobs,p)))
 with open(Path(__file__).with_suffix('.csv'),'w') as f:
  w=csv.writer(f);w.writerow(['scenario','seed','policy','mean_flow','makespan','evaluations','decision_seconds']);w.writerows(rows)
 for kind in ('D0','D1','D2','D3','D5'):
  rr={p:[x for x in rows if x[0]==kind and x[2]==p] for p in ('C','G0','G2','X2')}
  print(kind,[(p,*[round(st.mean(x[k] for x in v),4) for k in (3,4,5,6)]) for p,v in rr.items()]);print('X wins ties losses',*[sum((x[3]-g[3])*sign>0 for x,g in zip(rr['X2'],rr['G2'])) for sign in (-1,1)],sum(x[3]==g[3] for x,g in zip(rr['X2'],rr['G2'])))
