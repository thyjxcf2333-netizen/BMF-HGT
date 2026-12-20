"""Supplementary zero-rollout ablation and single-process timing repeat."""
from random import Random
import torch
from src.action_value.common import (Active, actor, choose, git, read, save, setup, table,
                                     alternatives, visible)
from .run import OUT, keys, scenario, episode, groups
from .policy import CFG, sampled_worlds

SERIAL=OUT/'serial'


@torch.inference_mode()
def repeat():
    setup()
    SERIAL.mkdir(parents=True,exist_ok=False)
    net=actor()
    rows=[]
    for key in keys('main'):
        scene,seed=key
        sc=scenario(key)
        prior=read(OUT/'main'/f'{scene}_{seed}.json')
        choose(net,Active(sc).observe())
        methods=['immediate']
        if seed<CFG['main'][scene][0]+3:
            methods+=list(prior)
        Random(f'serial/{key}').shuffle(methods)
        data={}
        for m in methods:
            log=episode(key,sc,m,net)
            if m in prior:
                assert log['steps']==prior[m]['steps']
            assert log['row']['signature']==prior['full']['row']['signature']
            data[m]=log
            rows.append(log['row'])
        save(SERIAL/f'{scene}_{seed}.json',data)
    table(SERIAL/'cases.csv',rows)
    table(SERIAL/'summary.csv',groups(rows))
    # Re-evaluate the previous implementation on new pilot inputs only.
    checked=0
    for scene,seed in keys('pilot'):
        env=Active(scenario((scene,seed)))
        log=read(OUT/'pilot'/f'{scene}_{seed}.json')['full']
        for step,z in zip(log['steps'],log['logs'],strict=True):
            x=env.observe()
            a=choose(net,x)
            opts=alternatives(x,a)
            if opts:
                assert sampled_worlds(x,checked,4)[:2]==sampled_worlds(x,checked,2)
                before=[0]+[t[1] for t in visible(net,x,opts)]
                assert before==[(v-z['values'][0])/16 for v in z['values']]
                a=min(zip(before,opts),key=lambda r:(r[0],r[1]!=a,r[1].node))[1]
                checked+=1
            assert list(a)==step[1:4]
            env.step(a)
    save(SERIAL/'metadata.json',dict(commit=git('rev-parse','HEAD'),old_scores_checked=checked,
        serial_repeats=len(rows)-len(keys('main')),immediate_cases=len(keys('main'))))
    print(read(SERIAL/'metadata.json'))


if __name__=='__main__':
    repeat()
