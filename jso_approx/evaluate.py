"""Paired frozen-head substitutions. No fitting or checkpoint selection."""
import json
import torch
from jso.env import MEC
from jso.baselines import ranks
from jso.common import dump,table,commit,sha
from jso.model import batch
from jso.ppo import setup
from .data import cases,CFG,OUT
from .experiment import Snapshot,load_model,episodes
from .baseline import record,RULES,run_rule

# task/node labels J (learned), H (HEFT), R (smallest ready id / offload if allowed).
HEADS=('JJ','HJ','JH','RJ','JR')


@torch.no_grad()
def hybrid(net,items,name):
    envs=[MEC(ins) for h,ins in items]
    views=[Snapshot(e) for e in envs]
    priorities=[ranks(e) if name[0]=='H' else {} for e in envs]
    probs=[[] for e in envs]
    while not envs[0].done:
        obs=batch([view.get(e) for view,e in zip(views,envs)])
        tl,nl,_=net(obs)
        learned=tl.masked_fill(~obs['task'],-torch.inf).argmax(1).tolist()
        p=nl[:,:2].softmax(-1)[:,1].tolist()
        loc=nl[:,:2].argmax(1).tolist()
        for j,e in enumerate(envs):
            if name[0]=='J':
                i=learned[j]
            else:
                i=min(e.ready(),key=lambda a:(-priorities[j].get(a,0),a))
            if not e.jobs[i].local:
                probs[j].append(p[j])
            if name[1]=='H':
                m=min(e.nodes(i),key=lambda a:e.preview(i,a).finish)
            else:
                m=0 if e.jobs[i].local else (1 if name[1]=='R' else loc[j])
            e.step(i,m)
    return [dict(**record(e,h,name),remote_prob=sum(pr)/len(pr) if name[1]=='J' else '')
            for (h,_),e,pr in zip(items,envs,probs)]


def frozen():
    expanded=json.loads((OUT/'gate.json').read_text())['accepted']
    seeds=CFG['seeds'] if expanded else CFG['seeds'][:1]
    sizes=CFG['sizes'] if expanded else [10]
    k=CFG['expanded_checkpoints'][-1] if expanded else CFG['pilot_updates']
    models={}
    for seed in seeds:
        d=OUT/f'seed{seed}'
        f=json.loads((d/'frozen.json').read_text())
        assert f['update']==k and all(sha((d/p).read_bytes())==h for p,h in f['models'].items())
        models[seed]=load_model(seed,k)
    return models,sizes


def run():
    setup()
    models,sizes=frozen()
    # Compare accelerated actions with the original masked policy before test.
    for n in sizes:
        probe=list(cases(n,'validation',5))
        for net in models.values():
            a=hybrid(net,probe,'JJ')
            b=episodes(net,probe,True,verify=True)[0]
            assert [r['actions'] for r in a]==[r['actions'] for r in b]
    print('Frozen-model & reference greedy checks passed',flush=True)
    directory=OUT/'test'
    directory.mkdir()
    for n in sizes:
        items=list(cases(n,'test'))
        rows=[dict(seed=0,**run_rule(ins,h,m),remote_prob='') for h,ins in items for m in RULES]
        for seed,net in models.items():
            for m in HEADS:
                rows.extend(dict(seed=seed,**r) for r in hybrid(net,items,m))
        assert len(rows)==(len(models)*len(HEADS)+3)*CFG['test_per_size']
        table(directory/f'n{n}.csv',rows)
        print(n,len(rows),'evaluations',flush=True)
    dump(directory/'complete.json',dict(commit=commit(),seeds=list(models),sizes=sizes))


if __name__=='__main__':
    run()
