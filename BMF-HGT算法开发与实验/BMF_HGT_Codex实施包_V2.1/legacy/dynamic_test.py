from itertools import product
# two independent manufacturing stations; each has two compute operations on one shared server.
# release r, compute durations a,b, intermediate manufacturing m, final manufacturing q

def solve(A,B):
    jobs=[A,B]; out=[]
    for seq in [(0,0,1,1),(0,1,0,1),(0,1,1,0),(1,0,0,1),(1,0,1,0),(1,1,0,0)]:
        ready=[A[0],B[0]]; n=[0,0]; t=0; trace=[]; ends=[0,0]
        for i in seq:
            r,a,m,b,q=jobs[i]; k=n[i]; start=max(t,ready[i]); t=start+(a if k==0 else b); trace.append((i,k,ready[i],start,t)); n[i]+=1
            if k==0: ready[i]=t+m
            else: ends[i]=t+q
        out.append((max(ends),seq,trace,sum(e-s for _,_,_,s,e in trace)))
    # online shortest ready compute, ties station index; never intentionally idle
    ready=[A[0],B[0]]; n=[0,0]; t=0; trace=[]; ends=[0,0]
    while sum(n)<4:
        eligible=[i for i in range(2) if n[i]<2 and ready[i]<=t]
        if not eligible: t=min(ready[i] for i in range(2) if n[i]<2); continue
        i=min(eligible,key=lambda i:(jobs[i][1 if n[i]==0 else 3],i)); r,a,m,b,q=jobs[i]; k=n[i]; start=t;t+=a if k==0 else b;trace.append((i,k,ready[i],start,t));n[i]+=1
        if k==0:ready[i]=t+m
        else:ends[i]=t+q
    return min(out), (max(ends),tuple(x[0] for x in trace),trace),out
if __name__=='__main__':
    import statistics
    gaps=[]; best=None; by={}; idle=0
    for a,b,m,n,q,z,r in product(range(1,5),range(1,5),range(1,5),range(1,5),range(1,5),range(1,5),range(3)):
        A=(0,a,m,b,q); B=(r,b,n,a,z); opt,greedy,all_=solve(A,B); g=greedy[0]-opt[0]; gaps.append(g/opt[0]); by.setdefault(r,[]).append(g/opt[0]);
        if best is None or g/opt[0]>best[0]:best=(g/opt[0],A,B,opt,greedy,all_)
    print(len(gaps),sum(x>0 for x in gaps),statistics.mean(gaps),max(gaps));print([(r,len(v),sum(x>0 for x in v),statistics.mean(v)) for r,v in by.items()]);print(best)
