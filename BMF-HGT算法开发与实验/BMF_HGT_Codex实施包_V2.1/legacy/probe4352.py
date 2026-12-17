"""Exact incremental score evaluation and conservative suffix reuse.
Run: python probe4352.py [cases per scale/load, default 200].
Synthetic known-order forecasts; same deterministic policy as probe4351.
"""
import time, os, sys
import numpy as np
import pandas as pd
from numba import njit
from probe4351 import simulate, config, args
ROOT=os.path.dirname(__file__)
@njit
def equivalent(t,c,b,m,g,cc,bb,mm,gg,live):
    for i in range(len(b)):
        if live:
            if max(t,b[i])!=max(t,bb[i]):return False
        elif b[i]!=bb[i]:return False
    for i in range(len(m)):
        if live:
            if max(t,m[i])!=max(t,mm[i]):return False
        elif m[i]!=mm[i]:return False
    for i in range(len(g)):
        if g[i]!=gg[i]:return False # historical idle ordering affects AGV selection
    for j in range(len(c)):
        for p in range(5):
            x=c[j,p];y=cc[j,p]
            if x==y:continue
            if not live or x<0 or y<0 or x>t or y>t:return False
            if p==0 and (c[j,1]<0 or c[j,2]<0 or c[j,4]<0):return False
    return True
@njit
def run(arr,d,station,local,edge,ng,t0,st0,c0,r0,b0,m0,g0,first_j,first_p,first_z,mode,record,tt,counts,tc,tb,tm,tg,nt,finalst,finalc,finalr):
    n=len(arr);w=len(local);nb=len(b0);t=t0
    st=st0.copy();c=c0.copy();rs=r0.copy();b=b0.copy();m=m0.copy();g=g0.copy()
    assigned=np.sum(c>=0);initial=assigned;steps=0;evals=0;hits=0;reuse=0;tests=0;idxtrace=0;events=0;first=True
    # 0 full; 1 generic exact state reuse; 2 dependency cache+live suffix;
    # 3 live suffix only; 4 dependency cache only
    cache=np.full((n,5),-1,np.int64);scores=np.full(n,1e30);nodes=np.full(n,-1,np.int64);cachet=-1
    while True:
        idx=np.argsort(c[:,0]*(n+1)+np.arange(n))
        for j in idx:
            k=station[j]
            if 0<=c[j,0]<=t:
                if c[j,1]<0 and m[k]<=t:
                    st[j,1]=t;c[j,1]=t+d[j,1];rs[j,1]=k;m[k]=c[j,1];assigned+=1
                z=np.argmin(g)
                if c[j,2]<0 and g[z]<=t:
                    st[j,2]=t;c[j,2]=t+d[j,2];rs[j,2]=z;g[z]=c[j,2];assigned+=1
            if 0<=c[j,3]<=t and c[j,4]<0 and m[k]<=t:
                st[j,4]=t;c[j,4]=t+d[j,4];rs[j,4]=k;m[k]=c[j,4];assigned+=1
        if assigned==5*n:break
        if record:
            tt[idxtrace]=t;counts[idxtrace]=assigned;tc[idxtrace]=c;tb[idxtrace]=b;tm[idxtrace]=m;tg[idxtrace]=g;idxtrace+=1
        if not first and (mode==1 or mode==2 or mode==3):
            lo=np.searchsorted(tt[:nt],t,'left');hi=np.searchsorted(tt[:nt],t,'right')
            for i in range(lo,hi):
                if counts[i]!=assigned:continue
                tests+=1
                if equivalent(t,c,b,m,g,tc[i],tb[i],tm[i],tg[i],mode!=1):
                    for j in range(n):
                        for p in range(5):
                            if c[j,p]<0:
                                st[j,p]=finalst[j,p];c[j,p]=finalc[j,p];rs[j,p]=finalr[j,p];reuse+=1
                    return st,c,rs,steps,evals,hits,reuse,tests,idxtrace,events,initial
        if first:
            bj=first_j;bp=first_p;bz=first_z;first=False
            assert bj>=0 and bz>=0 and b[bz]<=t and c[bj,bp]<0
        else:
            best=1e30;bj=-1;bp=-1;bz=-1;ming=np.min(g)
            usecache=mode==2 or mode==4
            if usecache and cachet!=t:
                cache[:,:]=-1;cachet=t
            mask=0
            if usecache:
                for z in range(w,nb):
                    if b[z]<=t:mask|=1<<(z-w)
            for j in range(n):
                if arr[j]>t:continue
                k=station[j];p=-1
                if c[j,0]<0:p=0
                elif c[j,3]<0 and 0<=c[j,1]<=t and 0<=c[j,2]<=t:p=3
                if p<0:continue
                k1=int(b[k]<=t);k2=mask;k3=max(t,m[k]);k4=max(t,ming) if p==0 else 0
                if usecache and cache[j,0]==p and cache[j,1]==k1 and cache[j,2]==k2 and cache[j,3]==k3 and cache[j,4]==k4:
                    score=scores[j];z=nodes[j];hits+=1
                else:
                    score=1e30;z=-1
                    tail=d[j,4]+(0 if p==3 else max(d[j,1],d[j,2]+max(0,ming-t)))
                    for zz in range(nb):
                        if (zz<w and zz!=k) or b[zz]>t:continue
                        dur=(local[zz] if zz<w else edge[zz-w]+1)+d[j,p]//3
                        v=max(t+dur,m[k])+tail;evals+=1
                        if v<score:score=v;z=zz
                    if usecache:
                        cache[j,0]=p;cache[j,1]=k1;cache[j,2]=k2;cache[j,3]=k3;cache[j,4]=k4;scores[j]=score;nodes[j]=z
                if score<best:best=score;bj=j;bp=p;bz=z
        if bj>=0:
            dur=(local[bz] if bz<w else edge[bz-w]+1)+d[bj,bp]//3
            st[bj,bp]=t;c[bj,bp]=t+dur;rs[bj,bp]=bz;b[bz]=c[bj,bp];assigned+=1;steps+=1
        else:
            nxt=10**12
            for j in range(n):
                if t<arr[j]<nxt:nxt=arr[j]
                for p in range(5):
                    if t<c[j,p]<nxt:nxt=c[j,p]
            assert nxt<10**12;t=nxt;events+=1
    return st,c,rs,steps,evals,hits,reuse,tests,idxtrace,events,initial

def trace(n,w,nb,ng):
    cap=8*n+10
    return (np.empty(cap,np.int64),np.empty(cap,np.int64),np.empty((cap,n,5),np.int64),np.empty((cap,nb),np.int64),np.empty((cap,w),np.int64),np.empty((cap,ng),np.int64))
def checkpoint(a,st,c,rs,sp,k,t,known):
    arr,d,station,local,edge,ng=a;ii=np.flatnonzero(arr<=t) if known else np.arange(len(arr));mask=sp[ii]<=k
    s=np.where(mask,st[ii],-1);cc=np.where(mask,c[ii],-1);rr=np.where(mask,rs[ii],-1)
    b=np.zeros(len(local)+len(edge),np.int64);m=np.zeros(len(local),np.int64);g=np.zeros(ng,np.int64)
    for p in range(5):
        r=b if p in (0,3) else g if p==2 else m
        np.maximum.at(r,rr[mask[:,p],p],cc[mask[:,p],p])
    return ii,(arr[ii],d[ii],station[ii],local,edge,ng,t,s,cc,rr,b,m,g)
def experiment(n,w,load,case,diagnostic=False):
    seed=93520000+n*10000+load*1000+case;e=config(n,w,load,seed);a=args(e)
    st,c,rs,sp,dd,_=simulate(*a);rng=np.random.default_rng(seed+73);eligible=np.flatnonzero(dd[:,3]>=0);rows=[]
    for phase in range(3):
        ids=eligible[(eligible>=phase*2*n/3)&(eligible<(phase+1)*2*n/3)]
        if not len(ids):continue
        k=int(rng.choice(ids));j,p,z,alt,t,_=map(int,dd[k]);ii,cp=checkpoint(a,st,c,rs,sp,k,t,not diagnostic);jj=int(np.flatnonzero(ii==j)[0]);nn=len(ii)
        tr=trace(nn,w,len(cp[-3]),e.agv);empty=trace(0,w,len(cp[-3]),e.agv);dummy=cp[7:10]
        def call(node,mode,record=False,ref=None):
            if ref is None:return run(*cp,jj,p,node,mode,record,*(tr if record else empty),0,*dummy)
            return run(*cp,jj,p,node,mode,False,*tr,ref[8],*ref[:3])
        ts=time.perf_counter_ns();base=call(z,0);base_ns=time.perf_counter_ns()-ts
        ts=time.perf_counter_ns();ref=call(z,0,True);ref_ns=time.perf_counter_ns()-ts
        assert all(np.array_equal(x,y) for x,y in zip(base[:3],ref[:3]))
        results={}
        for mode in rng.permutation(5):
            mode=int(mode);ts=time.perf_counter_ns();r=call(alt,mode,False,ref if mode in (1,2,3) else None);ns=time.perf_counter_ns()-ts;results[mode]=(r,ns)
        full,full_ns=results[0]
        if case%20==0:
            aa=cp[:6];r0=simulate(*aa);r1=simulate(*aa,k,alt)
            assert all(np.array_equal(x,y) for x,y in zip(ref[:3],r0[:3]))
            assert all(np.array_equal(x,y) for x,y in zip(full[:3],r1[:3]))
        pending=5*nn-full[10];changed=np.sum((ref[0]!=full[0])|(ref[1]!=full[1])|(ref[2]!=full[2]))
        for mode,(r,ns) in results.items():
            ok=all(np.array_equal(x,y) for x,y in zip(full[:3],r[:3]));assert ok,(n,load,case,k,mode)
            rows.append(dict(orders=n,load=load,case=case,phase=phase,diagnostic=int(diagnostic),known_orders=nn,decision=k,pending=pending,changed=changed,mode=mode,correct=int(ok),time_us=ns/1000,base_us=base_ns/1000,reference_us=ref_ns/1000,compute_steps=r[3],candidate_checks=r[4],cache_hits=r[5],reused_tasks=r[6],state_tests=r[7],events=r[9],flow=np.mean(r[1][:,4]-cp[0])))
    return rows
if __name__=='__main__':
    count=int(sys.argv[1]) if len(sys.argv)>1 else 200
    experiment(30,8,1,0);experiment(30,8,1,0,True)
    rows=[];start=time.perf_counter()
    for n,w in [(30,8),(60,16),(120,32)]:
        for load in range(3):
            for case in range(count):rows.extend(experiment(n,w,load,case))
            print(n,load,'pairs',len(rows)//5,'seconds',round(time.perf_counter()-start,2),flush=True)
            pd.DataFrame(rows).to_csv(ROOT+'/probe4352_results.csv',index=False)
    df=pd.DataFrame(rows)
    df.groupby(['orders','mode']).agg(pairs=('correct','size'),correct=('correct','sum'),time_us=('time_us','mean'),base_us=('base_us','mean'),reference_us=('reference_us','mean'),compute_steps=('compute_steps','mean'),candidate_checks=('candidate_checks','mean'),cache_hits=('cache_hits','mean'),reused_tasks=('reused_tasks','mean'),reuse_rate=('reused_tasks',lambda x:(x>0).mean()),events=('events','mean')).reset_index().to_csv(ROOT+'/probe4352_summary.csv',index=False)
