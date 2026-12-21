"""Policy-independent latency floors on the frozen pilot. No new rollouts."""
from statistics import mean
from jso.common import get_cases
from .shared import OUT,P,TABLE,read,save


def floors(ins):
    assert ins.users==ins.servers==1
    ue=P['local_cycles_per_s']
    es=P['edge_core_cycles_per_s']
    cycles=sum(t.cycles for t in ins.tasks)
    # Relax all placement restrictions, communication, queueing and contention.
    # Work conservation allows perfect pooling. The path bound allows unlimited
    # copies of the fastest core but keeps each task indivisible.
    path=[]
    for t in ins.tasks:
        path.append(max((path[j] for j,_ in t.parents),default=0.)+1000*t.cycles/max(ue,es))
    pool=1000*cycles/(ue+es*P['edge_cores'])
    return dict(n=len(path),seed=ins.seed,cycles=cycles,pool_ms=pool,path_ms=max(path),
                floor_ms=max(max(path),pool))


def run():
    original=read(OUT/'original_check.csv')
    rows=[]
    for n in (10,15):
        for split in ('test','validation'):
            group=[]
            for ins in get_cases(n,split):
                r=floors(ins)
                if split=='test':
                    group_obs=[x for x in original if int(x['seed'])==ins.seed and int(x['n'])==n]
                    assert len(group_obs)==7
                    assert all(float(x['application_ms'])>=r['floor_ms']-1e-8 for x in group_obs)
                group.append(dict(split=split,**r))
            rows.extend(group)
            print(n,split,len(group),'pool, path, combined, paper JSO-PPO',
                  *(round(mean(r[k] for r in group),3) for k in ('pool_ms','path_ms','floor_ms')),
                  TABLE[n]['JSO-PPO'])
    save('pilot_bounds.csv',rows)


if __name__=='__main__':
    run()
