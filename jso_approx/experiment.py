"""Batched rollout adapter. The pilot's environment, model, loss and GAE stay unchanged."""
from random import Random
from statistics import mean
from math import isfinite
import json
import sys
import torch
from jso.model import batch,observation,T,M
from jso.ppo import Trainer,setup,gae
from jso.env import MEC
from jso.common import table,dump,commit,sha
from .data import cases,CFG,OUT,P,L
from .baseline import record

PILOT=CFG['pilot_updates']
FIRST=CFG['seeds'][0]
B=CFG['batch_graphs']


class Snapshot:
    def __init__(self,env):
        self.initial=observation(env)

    def get(self,env):
        # Only status, placement, eligibility, and resource availability vary.
        if not env.events:
            return self.initial
        s=self.initial.copy()
        n=len(env.jobs)
        s['tasks']=s['tasks'].clone()
        s['tasks'][:n,3:]=torch.tensor([(env.status(i)/3,(-1 if e is None else e.node)/M)
                                       for i,e in enumerate(env.at)])
        s['task']=torch.zeros(T,dtype=torch.bool)
        s['task'][env.ready()]=True
        for key,t in [('users',env.local[0]),('servers',min(env.cores[0]))]:
            s[key]=s[key].clone()
            s[key][0,1]=t/L['time_unit_s']
        return s


@torch.no_grad()
def episodes(net,items,greedy,training=False,verify=False):
    envs=[MEC(ins) for h,ins in items]
    views=[Snapshot(s) for s in envs]
    paths=[[] for s in envs]
    for k in range(max(len(s.jobs) for s in envs)):
        ids=[i for i,s in enumerate(envs) if not s.done]
        states=[views[i].get(envs[i]) for i in ids]
        if verify:
            for i,s in zip(ids,states):
                assert all(torch.equal(s[key],v) for key,v in observation(envs[i]).items())
        actions,lp,v,*_=net.decide(batch(states),greedy=greedy)
        for j,i in enumerate(ids):
            a,m=actions[j].tolist()
            _,reward,_,_=envs[i].step(a,m)
            if training:
                paths[i].append((states[j],actions[j],lp[j].item(),v[j].item(),reward))
    samples=[]
    if training:
        for path in paths:
            targets=gae([p[4] for p in path],[p[3] for p in path])
            samples.extend([(*p[:3],a,t) for p,(a,t) in zip(path,targets)])
    return [record(s,h,'JSO') for s,(h,_) in zip(envs,items)],samples


def validate(net,items,update):
    results=[]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CFG['validation_sampling_seed'])
        for draw in range(CFG['validation_draws']+1):
            for j in range(0,len(items),64):
                rows,_=episodes(net,items[j:j+64],draw==0)
                results.extend(dict(update=update,draw=draw,**r) for r in rows)
    print('validation',update,'greedy/sampled',*[round(mean(r['cost'] for r in results
            if (r['draw']==0)==g),6) for g in (True,False)],flush=True)
    return results


def schedule(extended):
    items=list(cases(10,'train',PILOT*B+(96 if extended else 0)))
    train=items[:PILOT*B]
    if extended:
        pools={n:items[PILOT*B:] if n==10 else list(cases(n,'train',96)) for n in CFG['sizes']}
        rng=Random(CFG['train_order_seed'])
        for j in range(0,96,32):
            block=[item for p in pools.values() for item in p[j:j+32]]
            rng.shuffle(block)
            train+=block
    assert len({h for h,_ in train})==len(train)
    return train


def save_model(tr,out,seed,k):
    torch.save(dict(model=tr.policy.state_dict(),seed=seed,update=k,commit=commit(),
                    lock=sha((OUT/'input_lock.json').read_bytes())),out/f'model{k}.pt')


def load_model(seed,k):
    from jso.model import Policy
    p=OUT/f'seed{seed}'/f'model{k}.pt'
    ck=torch.load(p,map_location='cpu',weights_only=True)
    assert ck['seed']==seed and ck['update']==k and ck['lock']==sha((OUT/'input_lock.json').read_bytes())
    net=Policy()
    net.load_state_dict(ck['model'])
    return net.eval()


def gate(val):
    m={k:mean(r['cost'] for r in val if r['update']==k and r['draw']) for k in CFG['pilot_checkpoints']}
    return dict(accepted=m[12]<m[0] and m[16]<m[0],sampled=m,commit=commit())


def main(seed):
    assert seed in CFG['seeds'] and json.loads((OUT/'baseline_pass.json').read_text())['legal']
    if seed!=FIRST:
        assert json.loads((OUT/'gate.json').read_text())['accepted']
    out=OUT/f'seed{seed}'
    out.mkdir()
    setup()
    torch.manual_seed(seed)
    tr=Trainer()
    val=list(cases(10,'validation',CFG['pilot_val_graphs']))
    rows,updates=[],[]
    train=schedule(False)
    save_model(tr,out,seed,0)
    results=validate(tr.policy,val,0)
    def step(k):
        r,samples=episodes(tr.old,train[(k-1)*B:k*B],False,True,verify=(k in (1,17)))
        logs=tr.update(samples)
        assert all(isfinite(v) for row in logs for v in row.values())
        assert any(row['grad_norm']>0 for row in logs)
        rows.extend(dict(update=k,**x) for x in r)
        updates.extend(dict(update=k,**x) for x in logs)
    def flush():
        table(out/'train.csv',rows)
        table(out/'updates.csv',updates)
        table(out/'validation.csv',results)
    for k in range(1,PILOT+1):
        step(k)
        if k in CFG['pilot_checkpoints']:
            results+=validate(tr.policy,val,k)
    save_model(tr,out,seed,PILOT)
    flush()
    acceptance=gate(results)
    dump(out/'pilot.json',acceptance)
    if seed==FIRST:
        dump(OUT/'gate.json',acceptance)
    if json.loads((OUT/'gate.json').read_text())['accepted']:
        print('Expansion authorized by locked validation gate',flush=True)
        train=schedule(True)
        val=[item for n in CFG['sizes'] for item in cases(n,'validation',CFG['expanded_val_per_size'])]
        with torch.random.fork_rng(devices=[]):
            extra=validate(load_model(seed,0),val,0)
        extra+=validate(tr.policy,val,PILOT)
        for k in range(PILOT+1,CFG['expanded_checkpoints'][-1]+1):
            step(k)
            if k in CFG['expanded_checkpoints']:
                extra+=validate(tr.policy,val,k)
                table(out/'expanded.csv',extra)
                flush()
        save_model(tr,out,seed,k)
    dump(out/'frozen.json',dict(seed=seed,update=k,commit=commit(),torch=str(torch.__version__),
        models={p.name:sha(p.read_bytes()) for p in sorted(out.glob('model*.pt'))}))


if __name__=='__main__':
    main(int(sys.argv[1]))
