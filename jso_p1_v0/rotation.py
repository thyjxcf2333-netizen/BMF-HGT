"""Descriptive post-hoc slot and mask rotation test, no new policy fitting."""
import csv
from collections import Counter
import json
import torch
from jso.ppo import setup
from src.env import Simulator
from src.env.audit import audit
from .common import OUT,CFG,IDS,scene,table
from .train import restore,check
from .policy import encode,batch


@torch.inference_mode()
def run():
    check()
    setup()
    seed=CFG['first']
    model=restore(seed,'v0')
    with (OUT/f'seed{seed}/v0_validation.csv').open() as f:
        val={int(r['case']):r for r in csv.DictReader(f) if r['mode']=='greedy' and r['update']=='16'}
    rows=[]
    for split in ('validation','test'):
        for case in IDS[split]:
            env=Simulator(scene(case))
            tally=Counter()
            actions=[]
            while not env.done:
                s,choices=encode(env.observe())
                n=len(choices)
                rotated={**s}
                if n>1:
                    for key in ('tasks','loc'):
                        rotated[key]=s[key].clone()
                        rotated[key][:n]=torch.roll(s[key][:n],1,dims=0)
                # Paired input differs solely by a rotation of task rows and their masks.
                first,other=model.decide(batch([s,rotated]),greedy=True)[0].tolist()
                i,m=first
                a=choices[i][m]
                slot=3 if n>=4 else 1 if n>=2 else 0
                fixed=next(x for x in choices[slot] if x is not None)
                tally['rule_hits']+=int(a==fixed)
                if n>1:
                    tally['multi']+=1
                    tally['same_slot']+=int(other[0]==i)
                    tally['same_task']+=int((other[0]-1)%n==i)
                    tally['second']+=int(i==1)
                    tally['fourth']+=int(i==3)
                actions.append(a)
                env.step(a)
            audit(env)
            if split=='validation':
                assert '|'.join(f'{a.order}.{a.task}.{a.node}' for a in actions)==val[case]['actions']
            else:
                saved=json.loads((OUT/'test'/f'{case}_v0.json').read_text())
                assert [list(a) for a in actions]==[e[1] for e in saved['events']]
            rows.append(dict(split=split,case=case,steps=len(actions),
                **{k:tally[k] for k in ('rule_hits','multi','same_slot','same_task','second','fourth')}))
        print(split,{k:sum(r[k] for r in rows if r['split']==split) for k in list(rows[0])[2:]})
    table(OUT/'rotation.csv',rows)


if __name__=='__main__':
    run()
