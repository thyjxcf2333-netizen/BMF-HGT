"""Paired online timing probes; identical P1 states, one active CPU worker."""
from multiprocessing import get_context
from statistics import mean
from time import perf_counter
from .online import LARGE,policy,tie_scores,torch,Decide
from .common import *
from .aggregate import REPORT

class Original(Decide):
    def scores(self,g):
        return tie_scores(super().scores(g))

@torch.inference_mode()
def profile(job):
    key,method=job
    n,c,m,s=key
    sc=scene(*key)
    env=Active(sc)
    folder='stress' if n==2000 else 'first'
    prefix='_'.join(map(str,key))
    ref=json.loads((BASE/'442'/folder/f'{prefix}_short.json').read_text())
    assert ref['row']['sha']==signature(sc)
    agent=Original('bmf') if method=='original' else policy(method)
    probes=48
    indices={int((i+.5)*len(ref['actions'])/probes) for i in range(probes)}
    rows=[]
    cold_start=perf_counter()
    agent(env.observe())
    cold=perf_counter()-cold_start
    agent.parts.clear()
    for i,(t,j,k,cpu,reward) in enumerate(ref['actions']):
        if i in indices:
            start=perf_counter()
            obs=env.observe()
            choice=agent(obs)
            elapsed=perf_counter()-start
            assert choice in tuple(obs.actions())
            rows.append([i,*choice,elapsed])
        assert env.time==t and env.step((j,k,cpu))[1]==reward
    env.check()
    assert len(rows)==probes
    save(BASE/'448/timing'/f'{prefix}_{method}.json',dict(key=key,method=method,
         parts=agent.parts,probes=rows,cold_s=cold,checkpoint=agent.hash))
    result=dict(n=n,mode=m,method=method,probes=probes,cold_ms=cold*1000,
                ms=mean(v[-1] for v in rows)*1000,peak_mib=memory())
    for name in ('pool','graph','inference','search'):
        result[name+'_ms']=agent.parts[name+'_s']*1000/probes
    return result

if __name__=='__main__':
    out=metadata(448,'timing')
    torch.set_num_threads(1)
    jobs=[((n,'C4',m,442011 if n==2000 else 442001),method)
          for n in LARGE['timing_scales'] for m in ('A','B')
          for method in ['original',*LARGE['timing_methods']]]
    with get_context('fork').Pool(1,maxtasksperchild=1) as workers:
        rows=[]
        for r in workers.imap(profile,jobs):
            rows.append(r)
            print(r['n'],r['mode'],r['method'],round(r['ms'],3),flush=True)
    table(REPORT/'timing.csv',rows)
    table(out/'timing.csv',rows)
    total=diff=0
    for p in (out/'timing').glob('*original.json'):
        old,new=[json.loads(Path(str(p).replace('original',name)).read_text())['probes']
                 for name in ('original','bmf')]
        for a,b in zip(old,new,strict=True):
            total+=1
            diff+=a[:-1]!=b[:-1]
    print('paired probes',total,'different actions',diff)
