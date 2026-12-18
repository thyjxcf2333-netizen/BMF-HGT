"""Paired episodes, fresh process per episode. P1 validates every joint action."""
import json
import platform
import sys
from multiprocessing import get_context
from statistics import mean
from time import perf_counter

from src.env.__main__ import ROOT, git
from src.phase44.common import Active, memory, signature, save, table
from src.phase44.online import Fast, torch
from .dispatch import Dispatch
from .scenario import generate, concurrency, OUT, REPORT

CFG = json.loads((ROOT/'configs/concurrency.json').read_text())


@torch.inference_mode()
def episode(job):
    group, case, seed, edges, method = job
    n, initial, interval, pause = CFG['cases'][case]
    sc = generate(n, seed, edges, initial, interval, pause)
    path = OUT/group/f'{case}_{edges}_{seed}_{method}.json'
    env = Active(sc)
    policy = Dispatch(method) if method in ('fcfs','heft') else Fast(method)
    actions = []
    while not env.done:
        start = perf_counter()
        obs = env.observe()
        action = policy(obs)
        elapsed = perf_counter()-start
        _, reward, _ = env.step(action)
        actions.append([obs.time,*action,reward,elapsed,len(obs.orders)])
    env.check()
    assert len(actions)==4*n and -env.total_reward==sum(env.flow_times.values())
    info, timeline = concurrency(sc,env.flow_times)
    row = dict(case=case, n=n, edges=edges, seed=seed, method=method,
               flow=env.mean_flow, throughput=n/(timeline[-1][0]-timeline[0][0]),
               ms=1000*mean(a[-2] for a in actions), mib=memory(),
               decision_mean=mean(a[-1] for a in actions), **info, signature=signature(sc))
    save(path,dict(row=row,actions=actions,flows=env.flow_times,timeline=timeline,
                   parts=getattr(policy,'parts',{}),model=getattr(policy,'hash',None)))
    return row


def run(group):
    torch.set_num_threads(1)
    pilot = group=='verify'
    cases = ['high'] if pilot else ['long','stress','high','standard']
    edges = [2,4] if pilot else [{'fixed':2,'expanded':4}[group.split('_')[0]]]
    seeds = [510006] if pilot else CFG['seeds']
    if group.endswith('_extra'):
        cases, seeds = ['high'], CFG['extra']
    if group.endswith('_replication'):
        cases, seeds = ['high'], CFG['replication']
    if (OUT/(group+'_meta.json')).exists():
        raise FileExistsError('Use a fresh output folder to protect prior episodes.')
    jobs = [(group,c,s,e,m) for c in cases for s in seeds for e in edges for m in CFG['methods']]
    save(OUT/(group+'_meta.json'),dict(sha=git('rev-parse','HEAD'),config=CFG,python=platform.python_version(),
                                     torch=torch.__version__,command=sys.argv,platform=platform.platform()))
    start = perf_counter()
    rows = []
    with get_context('fork').Pool(min(CFG['workers'],len(jobs)),maxtasksperchild=1) as workers:
        for row in workers.imap_unordered(episode,jobs):
            rows.append(row)
            print(len(rows),len(jobs),round(perf_counter()-start,1),row['case'],row['edges'],
                  row['seed'],row['method'],row['peak'],round(row['in_band'],3),round(row['decision_mean'],1),flush=True)
    table(OUT/(group+'.csv'),sorted(rows,key=lambda r:(r['case'],r['edges'],r['seed'],r['method'])))


if __name__ == '__main__':
    run(sys.argv[1])
