"""Merge supplementary certificates without changing original experiment files."""
from dataclasses import asdict
from statistics import mean
from .evaluate import DEST,weights,setup,rollout,metrics,summarize
from .common import OUT,get_cases,table,sha,dump
from .env import MEC
from .dag import L,read,P


def main():
    setup()
    out=OUT/'review'
    out.mkdir(exist_ok=False)
    result,diagnostics=[],[]
    for n in L['tasks']:
        model=weights(n)
        for ins in get_cases(n,'test'):
            stem=f'{n}_{ins.seed}.json'
            log=read(DEST/'traces'/stem)
            pred,_=rollout(model,ins,False)
            assert [asdict(e) for e in pred.events]==log['JSO-PPO']
            if (OUT/'certificates'/stem).exists():
                log['Optimal']=read(OUT/'certificates'/stem)
            for name,steps in log.items():
                env=MEC(ins)
                for e in steps:
                    env.step(e['task'],e['node'])
                    assert asdict(env.events[-1])==e
                result.append(dict(tasks=n,method=name,instance_hash=sha(ins.encode().encode()),
                                   legal=1,**metrics(env)))
            a,b=log['JSO-PPO'],log['Remote']
            diagnostics.append(dict(tasks=n,seed=ins.seed,gap=pred.audit(),
                same_placement=int({e['task']:e['node'] for e in a}=={e['task']:e['node'] for e in b}),
                same_order=int([e['task'] for e in a]==[e['task'] for e in b]),
                local_lower_ms=n*P['task_cycles_range'][0]*1000/P['local_cycles_per_s']))
    summary,paired=summarize(result)
    table(out/'cases.csv',result)
    table(out/'summary.csv',summary)
    table(out/'paired.csv',paired)
    table(out/'mechanisms.csv',diagnostics)
    stats=dict(episodes=len(result),actions=sum(r['tasks'] for r in result),
        illegal=sum(r['illegal'] for r in result),frozen_policy_replays=len(diagnostics),
        same_placement=sum(r['same_placement'] for r in diagnostics),
        same_order=sum(r['same_order'] for r in diagnostics),
        mean_gap={n:mean(r['gap'] for r in diagnostics if r['tasks']==n) for n in L['tasks']})
    dump(out/'audit.json',stats)
    print(stats)


if __name__=='__main__':
    main()
