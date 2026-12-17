"""Paired diagnostic on existing synthetic simulator, not paper reproductions."""
import os,time,inspect
import numpy as np,pandas as pd
from numba import njit
from probe4353 import state,base,roll,root_candidates
# Common complete-trajectory evaluator, common mechanism continuation.
# Change only candidate ordering, all candidates use same information and objective.
@njit(cache=True)
def candidates(cp,mode):
 arr,d,station,local,edge,ng,t,c,b,m,g=cp;n=len(arr);w=len(local);out=np.empty((n*len(b),2),np.int64);sc=np.empty(len(out));i=0
 for j in range(n):
  p=0 if c[j,0]<0 else 3 if c[j,3]<0 and 0<=c[j,1]<=t and 0<=c[j,2]<=t else -1
  if p<0:continue
  k=station[j]
  for z in range(len(b)):
   if (z<w and z!=k) or b[z]>t:continue
   dur=(local[z] if z<w else edge[z-w]+1)+d[j,p]//3
   if mode==0: # earliest released ready compute task then earliest finish
    sc[i]=(arr[j] if p==0 else max(c[j,1],c[j,2]))*100000+dur
   elif mode==1:sc[i]=dur
   elif mode==2: # critical path rank inspired by HEFT, not original HEFT
    avg=(local[k]+np.sum(edge+1))/(1+len(edge));rem=avg+d[j,3]//3+d[j,4]
    if p==0:rem+=avg+d[j,0]//3+max(d[j,1],d[j,2])
    sc[i]=-100000*rem+dur
   else:sc[i]=max(t+dur,m[k])+(0 if p else max(d[j,1],d[j,2]+max(0,np.min(g)-t)))+d[j,4]
   out[i,0]=2*j+(p!=0);out[i,1]=z;i+=1
 return out[:i][np.argsort(sc[:i],kind='mergesort')]
@njit(cache=True)
def evaluate(cp,mode,k):
 ca=candidates(cp,mode);n=len(cp[0]);r=np.full(2*n,-1,np.int64);best=1e30
 for a in ca[:k]:
  v,_,_=roll(*cp,r,r,a);best=min(v,best)
 return best,len(ca),min(k,len(ca))
def main():
 cp=state(30,8,1,7654321,1)
 assert np.array_equal(candidates(cp,3),root_candidates(cp));evaluate(cp,0,3)
 rows=[]
 for n,w in [(30,8),(60,16),(120,32)]:
  for i in range(200):
   cp=state(n,w,(i//3)%3,43610000+n*1000+i,i%3)
   assert np.array_equal(candidates(cp,3),root_candidates(cp));b,p,c=base(cp)
   for mode in range(4):
    for k in (1,3):
     t=time.perf_counter_ns();v,available,ev=evaluate(cp,mode,k);us=(time.perf_counter_ns()-t)/1000
     rows.append([n,i,(i//3)%3,i%3,mode,k,v,b,available,ev,us])
   assert abs(rows[-2][6]-b)<1e-9
  print(n,len(rows),flush=True)
  df=pd.DataFrame(rows,columns=['orders','case','load','phase','rank','budget','snapshot_flow','mechanism_initial','available','evals','us']);df.to_csv(os.path.join(os.path.dirname(__file__),'baseline_audit_4361.csv'),index=False)
if __name__=='__main__':main()
