import numpy as np,time,csv,heapq
# deterministic predicted durations; actual arrivals revealed online
class Env:
 def __init__(self,n,w,seed):
  r=np.random.default_rng(seed);self.n=n;self.w=w;self.station=np.arange(n)%w;self.arr=np.zeros(n,dtype=int);self.d=r.integers(2,10,(n,5));self.local=r.integers(5,11,w);self.edge=r.integers(2,5,max(1,w//4));self.agv=max(1,w//4)
 def start(self):return (0,tuple([-1]*self.n*5),tuple([0]*(self.w+len(self.edge))),tuple([0]*self.w),tuple([0]*self.agv))
 def normalize(self,s):
  t,c,b,m,g=s;c=list(c);m=list(m);g=list(g)
  for j in sorted(range(self.n),key=lambda j:(c[5*j],j)):
   i=5*j;k=self.station[j]
   if 0<=c[i]<=t:
    if c[i+1]<0 and m[k]<=t:c[i+1]=t+int(self.d[j,1]);m[k]=c[i+1]
    z=min(range(len(g)),key=lambda z:g[z])
    if c[i+2]<0 and g[z]<=t:c[i+2]=t+int(self.d[j,2]);g[z]=c[i+2]
   if 0<=c[i+3]<=t and c[i+4]<0 and m[k]<=t:c[i+4]=t+int(self.d[j,4]);m[k]=c[i+4]
  return t,tuple(c),b,tuple(m),tuple(g)
 def actions(self,s):
  t,c,b,m,g=s;out=[]
  for j in range(self.n):
   if self.arr[j]>t:continue
   i=5*j;k=self.station[j]
   for p in (0,3):
    if c[i+p]>=0 or (p and not(0<=c[i+1]<=t and 0<=c[i+2]<=t)):continue
    for z in [k,*range(self.w,len(b))]:
     if b[z]<=t:out.append((j,p,z))
  return out
 def dur(self,a):
  j,p,z=a;return int(self.local[z] if z<self.w else self.edge[z-self.w]+1)+int(self.d[j,p])//3
 def step(self,s,a):
  t,c,b,m,g=s;c=list(c);b=list(b);j,p,z=a;c[5*j+p]=t+self.dur(a);b[z]=c[5*j+p];return self.normalize((t,tuple(c),tuple(b),m,g))
 def advance(self,s):
  t,c,b,m,g=s;f=[x for x in (*c,*b,*m,*g,*self.arr) if x>t];return self.normalize((min(f),c,b,m,g))
 def run(self,s,mode='greedy',budget=2):
  tm=0;dec=0
  while min(s[1][4::5])<0:
   a=self.actions(s)
   if not a:s=self.advance(s);continue
   start=time.perf_counter()
   def score(x):return self.dur(x)
   def mech(x):
    j,p,z=x;t,c,b,m,g=s;k=self.station[j];return max(t+self.dur(x),m[k])+(0 if p else max(self.d[j,1],self.d[j,2]+max(0,min(g)-t)))+self.d[j,4]
   if mode=='greedy':x=min(a,key=score)
   elif mode=='mechanism':x=min(a,key=mech)
   else:
    # equal number of full rollouts; future arrivals hidden in planning by excluding unreleased orders from score, but simulator still knows them: explicitly diagnostic oracle forecast
    aa=sorted(a,key=score if mode=='rollout' else mech)[:budget];x=min(aa,key=lambda x:self.run(self.step(s,x),'greedy')[0])
   tm+=time.perf_counter()-start;dec+=1;s=self.step(s,x)
  return float(np.mean(np.array(s[1][4::5])-self.arr)),tm,dec
if __name__=='__main__':
 rows=[]
 for n,w in [(10,4),(30,8),(60,16)]:
  for seed in range(5):
   e=Env(n,w,seed+1000)
   for mode in ['greedy','mechanism','rollout','mechanism_rollout']:
    v,t,d=e.run(e.start(),mode);rows.append((n,w,seed,mode,v,t,d))
  print(n,flush=True)
 with open('/mnt/data/probe4343.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['orders','stations','seed','mode','flow','seconds','decisions']);wr.writerows(rows)
