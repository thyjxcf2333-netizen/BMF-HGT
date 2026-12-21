"""On-policy state diagnostics, never use rotated actions to drive the simulator."""
from itertools import combinations
from statistics import mean
from collections import Counter
import torch
from src.env import Simulator
from src.env.audit import audit
from jso_p1_v0.train import legal,priority_stats,priority_rate
from .core import encode,scene,batch,K,SLOTS,IDS,OUT,table


def rotate(s,n,role):
    moved=dict(s)
    if role=='task':
        for key in ('tasks','loc','pair'):
            if key in s:
                moved[key]=s[key].clone()
                moved[key][:n]=s[key][:n].roll(1,0)
    else:
        # Columns stay aligned with their physical identities and eligibility.
        moved['loc']=s['loc'].roll(1,1)
        if 'pair' in s:
            moved['pair']=s['pair'].roll(1,1)
    return moved


def logits(net,s):
    t,p,_=net(s)
    if p.ndim==2:
        p=p[:,None,:].expand(-1,SLOTS,-1)
    return t.masked_fill(~s['task'],-torch.inf),p.masked_fill(~s['loc'],-torch.inf)


@torch.inference_mode()
def probe(net,mode,seed,split,saved):
    stats=[]
    steps=[]
    for case in IDS[split]:
        env=Simulator(scene(case))
        history=[]
        choices=[]
        counts=Counter()
        for k in range(SLOTS):
            obs=env.observe()
            s,options=encode(obs,mode)
            legal(s,options,obs)
            n=len(options)
            # Single-observation reference matches actual deployment.
            sb=batch([s])
            i,j=net.decide(sb,greedy=True)[0][0].tolist()
            t,p=logits(net,sb)
            a=options[i][j]
            history.append(a)
            assert i==int(t[0].argmax()) and j==int(p[0,i].argmax())
            multi=n>1
            mask=s['loc'][i]
            code=sum(1<<z for z in range(K) if mask[z])
            choices.append((code,j))
            many=code.bit_count()>1
            same_task=same_node=0
            if multi:
                tr,_=logits(net,batch([rotate(s,n,'task')]))
                same_task=int((int(tr[0].argmax())-1)%n==i)
                counts['tasks']+=1
                counts['task_hits']+=same_task
            if many:
                if mode in ('B','C'):
                    _,pr=logits(net,batch([rotate(s,n,'node')]))
                    loc=pr[0,i]
                else:
                    # Fixed heads index physical roles; display order cannot
                    # change their label. Do not count this as learned adaptivity.
                    loc=p[0,i].roll(1)
                same_node=int((int(loc.argmax())-1)%K==j)
                counts['node_hits']+=same_node
            for u,v in combinations(range(n),2):
                if int(s['loc'][u].sum())>1 and torch.equal(s['loc'][u],s['loc'][v]):
                    counts['same_support']+=1
                    counts['node_switch']+=int(p[0,u].argmax()!=p[0,v].argmax())
                    tv=(p[0,u].softmax(0)-p[0,v].softmax(0)).abs().sum().item()/2
                    counts['tv']+=tv
            _,r,_=env.step(a)
            steps.append(dict(case=case,step=k,task_count=n,task_slot=i,code=code,location=j,
                task_consistent=same_task if multi else '',node_consistent=same_node if many else '',
                reward=r))
        audit(env)
        assert [tuple(a) for a in history]==[tuple(a) for a in saved[case]],(mode,case)
        stats.append(dict(case=case,**priority_stats(choices),**{x:counts[x] for x in
           ('tasks','task_hits','node_hits','same_support','node_switch','tv')}))
    table(OUT/f'{seed}_{mode}_{split}_probe.csv',stats)
    table(OUT/f'{seed}_{mode}_{split}_steps.csv',steps)
    def total(key):
        return sum(x[key] for x in stats)
    key,rate=priority_rate(stats)
    return dict(mode=mode,seed=seed,split=split,task_n=total('tasks'),node_n=total('multi'),
        task_hits=total('task_hits'),node_hits=total('node_hits'),
        task_rate=total('task_hits')/total('tasks'),node_rate=total('node_hits')/total('multi'),
        priority=key,match=rate,shared_pairs=total('same_support'),switch=total('node_switch'),
        mean_tv=total('tv')/max(1,total('same_support')))
