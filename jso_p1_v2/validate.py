"""Read-only estimator checks and validation gate before any test policy call."""
from statistics import mean
from time import perf_counter
import torch
from jso.ppo import setup
from jso.dag import P
from src.env import Simulator
from src.rl import gae
from jso_node.experiment import checked_flows
from jso_p1_v0.train import scaled,priority_rate
from jso_p1_v1.train import collect
from .common import (read,load,IDS,OUT,CFG,core,STEPS,BUDGET,scene,check,dump,commit,table)
from .paired import simulate,target
from .loss import unpack,terms


@torch.no_grad()
def replay(net,rows):
    envs=[Simulator(scene(int(r['case']))) for r in rows]
    paths=[[] for _ in rows]
    for k in range(STEPS):
        states,choices=zip(*(core.encode(e.observe(),'C') for e in envs))
        indices=[]
        for row,opts in zip(rows,choices):
            a=tuple(map(int,row['actions'].split('|')[k].split('.')))
            indices.append(next((i,m) for i,line in enumerate(opts) for m,x in enumerate(line) if x==a))
        actions=torch.tensor(indices)
        _,lp,v,*_=net.decide(core.batch(states),actions)
        for b,(i,m) in enumerate(indices):
            _,r,_=envs[b].step(choices[b][i][m])
            assert r==int(rows[b]['rewards'].split('|')[k])
            paths[b].append((states[b],actions[b],lp[b].item(),v[b].item(),scaled(r)))
    samples=[]
    for env,row,path in zip(envs,rows,paths):
        checked_flows(env)
        assert env.mean_flow==float(row['flow'])
        pairs=gae([p[4] for p in path],[p[3] for p in path],BUDGET['lambda'])
        samples.extend((*p[:3],ad,y) for p,(ad,y) in zip(path,pairs))
    return samples


def gradient(m,k,rows,training):
    net=load(m,k-1)
    samples=replay(net,rows)
    s,a,old,adv,y,prob=unpack(net,samples)
    start=perf_counter()
    audit=simulate(net,rows,CFG['audit_random'])
    seconds=perf_counter()-start
    reference=target(rows,audit,prob,'mc')
    _,lp,v,entropy,pt,pn=net.decide(s,a)
    expected=next(r for r in read(m+'_updates') if int(r['update'])==k and int(r['epoch'])==1)
    assert abs(.5*(v.detach()-y).square().mean().item()-float(expected['value_loss']))<1e-6
    assert abs(entropy.detach().mean().item()-float(expected['entropy']))<1e-6
    def grad(x):
        return torch.cat([g.flatten() for g in torch.autograd.grad(x.mean(),list(net.node.parameters()),retain_graph=True)])
    def cos(x,y):
        return float(torch.nn.functional.cosine_similarity(x,y,dim=0))
    g_ref=grad((pn*reference).sum(1))
    g_old=grad((lp-old).exp()*adv)
    g_ent=grad(P['entropy_coef']*entropy)
    idx=torch.arange(len(a)),a[:,1]
    if m=='C':
        signal=adv
        g=g_old
    else:
        node=target(rows,training,prob,'gae' if m=='A' else 'mc')
        signal=node[idx]
        _,node_gain,*_=terms(lp,pt,pn,a,old,adv,prob,node)
        g=grad(node_gain)
    ref=reference[idx]
    valid=((prob>0).sum(1)>1)&(ref.abs()>1e-7)
    def same(x):
        return int(((x*ref>0)&valid).sum())
    return dict(method=m,update=k,joint=cos(g_old,g_ref),actual=cos(g,g_ref),
                with_entropy=cos(g+g_ent,g_ref),norm=float(g.norm()),ref_norm=float(g_ref.norm()),
                signal_n=int(valid.sum()),joint_hits=same(adv),actual_hits=same(signal),
                zero_signals=int((valid&(signal==0)).sum()),branches=len(audit),
                extra_steps=sum(STEPS-r['step'] for r in audit),seconds=seconds),audit


def measure(net,ids,streams):
    for stream in [0,*streams]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stream)
            group,_=collect(net,ids,greedy=stream==0)
        for r in group:
            yield dict(decision='sample' if stream else 'greedy',stream=stream,**r)


def aggregate(data):
    out=[]
    for m in CFG['methods']:
        for k in BUDGET['checkpoints']:
            for label in ('greedy','sample'):
                g=[r for r in data if r['method']==m and r['update']==k and r['decision']==label]
                p,match=priority_rate(g)
                out.append(dict(method=m,update=k,decision=label,flow=mean(r['flow'] for r in g),
                            priority=p,match=match,multi=sum(r['multi'] for r in g),hits=sum(r[p] for r in g)))
    return out


def assess(curves,gradients):
    req=CFG['gate']
    scores={(r['method'],r['update'],r['decision']):r for r in curves}
    results={}
    for m in ('A','B'):
        rows=[r for r in gradients if r['method']==m]
        assert len(rows)==4
        checks=dict(nonfixed=scores[m,16,'greedy']['match']<req['max_fixed_exclusive'],
                    positive=sum(r['actual']>0 for r in rows)>=req['min_positive_gradients'],
                    gradient_gain=mean(r['actual']-r['joint'] for r in rows)>0)
        for label in ('greedy','sample'):
            for k in req['checkpoints']:
                flow=scores[m,k,label]['flow']
                checks[f'{label}_{k}_init']=flow<scores[m,0,label]['flow']
                checks[f'{label}_{k}_C']=flow<scores['C',k,label]['flow']
        results[m]=dict(checks=checks,passed=all(checks.values()))
    return results


if __name__=='__main__':
    setup()
    check()
    assert not (OUT/'gate.json').exists()
    validations,grads,branches=[],[],[]
    for m in CFG['methods']:
        training=read(m+'_train')
        saved=read(m+'_branches') if m!='C' else []
        for k in CFG['audit_updates']:
            info,raw=gradient(m,k,[r for r in training if int(r['update'])==k],
                               [r for r in saved if int(r['update'])==k])
            grads.append(info)
            branches.extend(dict(method=m,update=k,**r) for r in raw)
            print(m,k,info['joint'],info['actual'],flush=True)
        for k in BUDGET['checkpoints']:
            validations.extend(dict(method=m,update=k,**r) for r in
                measure(load(m,k),IDS['validation'],CFG['validation_random']))
    curves=aggregate(validations)
    for key,data in [('validation',validations),('curves',curves),('audit_branches',branches),('gradients',grads)]:
        table(OUT/(key+'.csv'),data)
    gate=assess(curves,grads)
    dump(OUT/'gate.json',dict(commit=commit(),results=gate))
    print(gate)
