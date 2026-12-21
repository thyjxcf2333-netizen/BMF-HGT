"""Explicit acceptance gates, no checkpoint selection on test data."""
from dataclasses import asdict
from statistics import mean
import platform
import subprocess
import sys
import torch
from .common import OUT,ROOT,config,commit,get_cases,sha,table,dump
from .dag import C,L,generate,read
from .ppo import setup,rollout,Trainer


def metrics(env):
    inf=env.info()
    return dict(seed=env.ins.seed,latency_ms=1000*mean(inf['latency_s']),
                energy_j=mean(inf['energy_j']),cost=inf['objective'],
                reward=sum(e.reward for e in env.events),gap=env.audit(),illegal=0)


def model_code():
    return {p.name:sha(p.read_bytes()) for p in sorted(ROOT.glob('*.py'))
            if p.stem in ('common','model','dag','env','baselines','ppo','train')}


def smoke(out):
    for module in ('test_env','test_ppo'):
        run=subprocess.run([sys.executable,'-B','-m','unittest','jso.tests.'+module,'-v'],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=ROOT.parent)
        (out/(module+'.log')).write_bytes(run.stdout)
        run.check_returncode()
    setup()
    tr=Trainer()
    samples=[]
    logs=[]
    for s in range(L['smoke_episodes']):
        env,path=rollout(tr.old,generate(L['smoke_seed']+s,C['tasks_per_ue']),True)
        samples.extend(path)
        logs.append(metrics(env))
    before=[p.detach().clone() for p in tr.policy.parameters()]
    stat=tr.update(samples)
    assert any(not torch.equal(a,b) for a,b in zip(before,tr.policy.parameters()))
    assert all(r['grad_norm']>0 for r in stat)
    env,_=rollout(tr.policy,generate(L['smoke_seed']+L['smoke_episodes'],10),False)
    dump(out/'events.json',[asdict(e) for e in env.events])
    table(out/'episodes.csv',logs)
    table(out/'updates.csv',stat)
    print('Passed smoke:',len(samples),'actions, deterministic evaluation',metrics(env))


def validate(net,instances,n,iteration):
    rows=[]
    for ins in instances:
        for mode in ('completed','scheduled'):
            env,_=rollout(net,ins,False,mode)
            rows.append(dict(tasks=n,update=iteration,ready=mode,**metrics(env)))
    return rows


def pilot(out):
    gate=read(OUT/'smoke/pass.json')
    if gate['config']!=config() or gate['code']!=model_code():
        raise RuntimeError('smoke acceptance no longer matches implementation')
    for n in L['tasks']:
        setup()
        tr=Trainer()
        train=get_cases(n,'train')
        validation=get_cases(n,'validation')
        results=validate(tr.policy,validation,n,0)
        rows,stats,samples=[],[],[]
        iteration=0
        for k,ins in enumerate(train,1):
            env,path=rollout(tr.old,ins,True)
            rows.append(dict(tasks=n,episode=k,**metrics(env)))
            samples.extend(path)
            if k%L['episodes_per_update']==0 or k==len(train):
                iteration+=1
                stats.extend(dict(tasks=n,update=iteration,**r) for r in tr.update(samples))
                samples=[]
                results.extend(validate(tr.policy,validation,n,iteration))
        table(out/f'curve_{n}.csv',rows)
        table(out/f'updates_{n}.csv',stats)
        table(out/f'validation_{n}.csv',results)
        torch.save(dict(model=tr.policy.state_dict(),config=config(),tasks=n,
                        commit=commit(),seed=C['training_seed']),out/f'policy_{n}.pt')
        print(n,'tasks',len(train),'episodes',iteration,'updates',
              sum(s['steps'] for s in stats if s['epoch']==1),'decisions')


if __name__=='__main__':
    name=sys.argv[1]
    fn={'smoke':smoke,'pilot':pilot}[name]
    out=OUT/name
    out.mkdir(exist_ok=False,parents=True)
    fn(out)
    dump(out/'pass.json',dict(commit=commit(),config=config(),code=model_code(),
         python=platform.python_version(),torch=str(torch.__version__),device=C['device'],
         platform=platform.platform(),weights={p.name:sha(p.read_bytes()) for p in out.glob('*.pt')}))
