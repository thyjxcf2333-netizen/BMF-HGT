"""Extend paired online tests, preserve first 6 cases per size."""
from probe4371 import *
if __name__=='__main__':
 old=pd.read_csv(ROOT+'/probe4371_online.csv');out=old.values.tolist();done={(int(r[0]),int(r[1]),str(r[3])) for r in out};limit=int(sys.argv[1]);start0=time.perf_counter()
 for n,w in [(30,8),(60,16),(120,32)]:
  for j in range(limit):
   seed=43720000+n*10000+j;e=config(n,w,j%3,seed)
   for m in np.random.default_rng(seed).permutation(5):
    if (n,j,METHODS[m]) in done:continue
    s=e.normalize(e.start());us=0;ev=0;dec=0;trials=0;improved=0
    while min(s[1][4::5])<0:
     aa=e.actions(s)
     if not aa:s=e.advance(s);continue
     start=time.perf_counter_ns();ids,cp=snapshot(e,s);v,u,z,ne,sv,nt,ni,np0=search(cp,int(m),seed+dec);us+=(time.perf_counter_ns()-start)/1000;act=(int(ids[u//2]),int(3*(u%2)),int(z));assert act in aa;s=e.step(s,act);dec+=1;ev+=ne;trials+=nt;improved+=ni
    out.append([n,j,j%3,METHODS[m],np.mean(np.array(s[1][4::5])-e.arr),us/1000,dec,ev,trials,improved])
   pd.DataFrame(out,columns=old.columns).to_csv(ROOT+'/probe4371_online.csv',index=False)
  print('online',n,len(out),'elapsed',round(time.perf_counter()-start0,1),flush=True)
