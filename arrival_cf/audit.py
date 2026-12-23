"""Offline audit only. Use realized futures to check reconstruction after scoring."""
from .common import N,K,OUT,read,scene,Simulator,EFT,completed,check
from .freeze import states
from .experiment import options
from .predict import branch


def audit(split):
    groups=states(split)
    path=iter(read(split+'_path'))
    count=0
    for r in read('inputs'):
        if r['split']!=split:
            continue
        l,i=r['load'],int(r['case'])
        sc=scene(l,i)
        env=Simulator(sc)
        for k in range(K):
            obs=env.observe()
            act=EFT(obs)
            opts=options(obs,act)
            if len(opts)>1:
                rows=groups.pop((l,i,k))
                extra=tuple(o for o in sc.orders if o.arrival>obs.time)
                for opt,row in zip(opts,rows,strict=True):
                    assert (act.node,opt.node)==(int(row['eft']),int(row['node']))
                    total,_=branch(obs,extra,sc.scale,opt)
                    assert total==sum(map(int,row['flows'].split()))==float(row['actual_flow'])*N
                    count+=1
            _,reward,_=env.step(act)
            p=next(path)
            assert p['load']==l
            fields=('case','step','time','order','task','eft','reward')
            assert tuple(int(p[x]) for x in fields)==(i,k,obs.time,act.order,act.task,act.node,reward)
        completed(env)
    assert not groups and next(path,None) is None
    print(split,count,'reconstructed candidate totals agree with full-state clones')


if __name__=='__main__':
    check()
    for split in ('freeze','test'):
        audit(split)
