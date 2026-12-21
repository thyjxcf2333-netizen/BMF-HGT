"""Evaluate the fixed final policies. An incomplete exact search never supplies a score."""
from dataclasses import asdict
import csv
from multiprocessing import get_context
from statistics import mean,stdev
import torch
from .common import OUT,ROOT,config,commit,dump,get_cases,sha,table
from .dag import L,read
from .env import MEC
from .baselines import RULES,exact,play,rule
from .train import model_code,metrics
from .ppo import setup,rollout,Policy

TRAIN=OUT/'pilot'
DEST=OUT/'evaluation'
SCORES=('latency_ms','energy_j','cost')


def weights(n):
    meta=read(TRAIN/'pass.json')
    assert meta['config']==config() and meta['code']==model_code()
    path=TRAIN/f'policy_{n}.pt'
    assert sha(path.read_bytes())==meta['weights'][path.name]
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['tasks']==n and ck['config']==config()
    net=Policy()
    net.load_state_dict(ck['model'])
    return net.eval()


def summarize(rows):
    with (ROOT/'reference/table4.csv').open() as f:
        ref={int(r['tasks']):r for r in csv.DictReader(f)}
    summary,paired=[],[]
    for n in L['tasks']:
        case=[r for r in rows if r['tasks']==n]
        policy={r['seed']:r for r in case if r['method']=='JSO-PPO'}
        for name in (*RULES,'JSO-PPO','Optimal','DRLTO','PPO-CO'):
            block=[r for r in case if r['method']==name]
            count=len(block)
            complete=count==len(policy)
            row=dict(tasks=n,method=name,n=count,table4_ms=float(ref[n][name]))
            for k in SCORES:
                data=[r[k] for r in block]
                row[k]=mean(data) if complete else ''
                row[k+'_sd']=stdev(data) if complete else ''
            row['relative_error_pct']=100*(row['latency_ms']/row['table4_ms']-1) if complete else ''
            row['status']='pilot' if complete else ('search_limit' if name=='Optimal' else 'not_run')
            summary.append(row)
            if count and name!='JSO-PPO':
                for k in SCORES:
                    delta=[policy[r['seed']][k]-r[k] for r in block]
                    paired.append(dict(tasks=n,reference=name,metric=k,n=count,
                        mean_difference=mean(delta),sd=stdev(delta) if count>1 else '',
                        wins=sum(x< -1e-10 for x in delta),ties=sum(abs(x)<=1e-10 for x in delta),
                        losses=sum(x>1e-10 for x in delta)))
    return summary,paired


def check(env):
    base=MEC(env.ins)
    for expected in env.events:
        base.step(expected.task,expected.node)
        assert expected==base.events[-1]
    assert base.audit()==env.audit()
    assert base.info()==env.info()


def optimize(ins):
    best,visited=exact(ins)
    return best,visited


def run():
    setup()
    DEST.mkdir(exist_ok=False,parents=True)
    rows,search=[],[]
    for n in L['tasks']:
        net=weights(n)
        cases=get_cases(n,'test')
        with get_context('fork').Pool(4) as pool:
            sols=pool.map(optimize,cases,chunksize=1)
        for ins,(best,visited) in zip(cases,sols,strict=True):
            results={}
            for name in RULES:
                env=MEC(ins)
                results[name]=play(env,rule(env,name))
            results['JSO-PPO']=rollout(net,ins,False)[0]
            assert abs(results['Local'].info()['objective']-1)<1e-10
            if best is not None:
                assert all(env.info()['objective']+1e-10>=best.info()['objective']
                           for env in results.values())
                results['Optimal']=best
            search.append(dict(tasks=n,seed=ins.seed,visited=visited,certified=int(best is not None)))
            trace={}
            for name,env in results.items():
                check(env)
                rows.append(dict(tasks=n,method=name,instance_hash=sha(ins.encode().encode()),
                    legal=1,**metrics(env)))
                trace[name]=[asdict(e) for e in env.events]
            dump(DEST/f'traces/{n}_{ins.seed}.json',trace)
        print(n,'tasks, certified',sum(b is not None for b,_ in sols),'of',len(cases),flush=True)
    summary,paired=summarize(rows)
    for name,data in [('cases',rows),('search',search),('summary',summary),('paired',paired)]:
        table(DEST/(name+'.csv'),data)
    dump(DEST/'metadata.json',dict(commit=commit(),config=config(),weights=read(TRAIN/'pass.json')['weights'],
        replay_count=len(rows),steps=sum(r['tasks'] for r in rows),illegal=sum(r['illegal'] for r in rows)))


if __name__=='__main__':
    run()
