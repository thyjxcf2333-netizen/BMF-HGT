"""Verify frozen checkpoints, data provenance and a post-hoc neural-free comparator."""
import json
from statistics import mean
from jso.baselines import ranks,play
from jso.env import MEC
from jso.common import sha,table
from jso.ppo import setup
from .data import cases,CFG,OUT,read,REF
from .baseline import record
from .evaluate import frozen,hybrid


def run():
    setup()
    assert sha(REF.read_bytes())==CFG['zip_sha256']
    models,sizes=frozen()
    prior=read('manifest.csv')
    groups={r['h']:r['split'] for r in prior}
    assert len(groups)==len(prior)==7000
    assert sum(len(r['copies'].split('|')) for r in prior)==7700
    assert all(('old' in r['copies'])==(r['split']=='quarantine') for r in prior)
    for s in models:
        assert all(groups[r['h']]=='train' for r in read(f'seed{s}/train.csv'))
        for phase in ('validation','expanded'):
            if (OUT/f'seed{s}/{phase}.csv').exists():
                assert all(groups[r['h']]=='validation' for r in read(f'seed{s}/{phase}.csv'))
    print('Inputs and checkpoints verified')
    extra=[]
    comparisons=0
    for n in sizes:
        items=list(cases(n,'test'))
        saved={(r['h'],r['method'],int(r['seed'])):r for r in read(f'test/n{n}.csv')}
        for s,net in models.items():
            for r in hybrid(net,items,'JJ'):
                old=saved[r['h'],'JJ',s]
                assert r['actions']==old['actions'] and r['cost']==float(old['cost'])
        for h,ins in items:
            # Use the same upward ranks and tie-breaks, no policy call.
            env=MEC(ins)
            priority=ranks(env)
            def choose(e):
                i=min(e.ready(),key=lambda a:(-priority[a],a))
                return i,int(not e.jobs[i].local)
            play(env,choose)
            r=record(env,h,'HEFT-order+Remote')
            for s in models:
                old=saved[h,'HJ',s]
                assert r['actions']==old['actions'] and r['cost']==float(old['cost'])
                comparisons+=1
            extra.append(r)
    table(OUT/'rule_control.csv',extra)
    print('JJ model replay and HJ equivalence:',comparisons,'pairs per comparison')
    print('HEFT order + Remote',*(mean(r[k] for r in extra) for k in ('cost','ms','energy_j')))


if __name__=='__main__':
    run()
