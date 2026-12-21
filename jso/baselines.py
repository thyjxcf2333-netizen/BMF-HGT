"""Common-environment references. Optimal always optimizes Eq. 19."""
from copy import copy
from random import Random
from statistics import mean
from .dag import P,L
from .env import MEC,transfer

RULES=('Local','Remote','RR','Random','HEFT')


def ranks(env):
    out={}
    for i in reversed(range(len(env.jobs))):
        t=env.jobs[i]
        work=mean(t.cycles/P['edge_core_cycles_per_s' if m else 'local_cycles_per_s']
                  for m in env.nodes(i))
        out[i]=work+max((out[j]+mean(transfer(a,b,bits)[0]
            for a in env.nodes(i) for b in env.nodes(j)) for j,bits in env.children[i]),default=0.)
    return out


def rule(env,name):
    priority=ranks(env) if name=='HEFT' else {}
    rng=Random(L['random_policy_seed']+env.ins.seed)
    def act(s):
        i=min(s.ready(),key=lambda j:(-priority.get(j,0),j))
        if name=='Local' or s.jobs[i].local:
            return i,0
        if name=='Remote':
            return i,1+len(s.events)%s.M
        if name=='RR':
            return i,len(s.events)%(s.M+1)
        if name=='Random':
            return i,rng.choice(s.nodes(i))
        if name=='HEFT':
            return i,min(s.nodes(i),key=lambda m:s.preview(i,m).finish)
        raise KeyError(name)
    return act


def play(env,act):
    while not env.done:
        env.step(*act(env))
    env.audit()
    return env


def branch(env,i,m):
    child=copy(env)
    for k in ('at','events','local','span','energy','latency'):
        setattr(child,k,getattr(env,k).copy())
    child.cores=[r.copy() for r in env.cores]
    child.up=[r.copy() for r in env.up]
    child._place(i,m)
    return child


def exact(instance,limit=L['exact_max_states'],prune=True):
    # Future task finish times and energies cannot reduce a partial makespan or energy.
    root=MEC(instance)
    best=None
    count=0
    def visit(s):
        nonlocal best,count
        count+=1
        if count>limit:
            raise OverflowError
        if s.done:
            if best is None or s.info()['objective']<best.info()['objective']:
                best=s
            return
        if prune and best is not None:
            bound=mean(P['latency_weight']*max(s.latency[u],s.span[u])/den[0]+
                       P['energy_weight']*s.energy[u]/den[1] for u,den in enumerate(s.den))
            if bound>best.info()['objective']+1e-12:
                return
        for i in s.ready():
            for m in reversed(s.nodes(i)):
                visit(branch(s,i,m))
    try:
        visit(root)
    except OverflowError:
        return None,limit
    best.audit()
    return best,count
