"""Post hoc first-epoch score gradients. No optimizer or parameter change."""
import torch
from jso.ppo import setup
from jso.dag import L,P
from jso_p1_v0.train import scaled
from src.rl import gae
from .analysis import groups,avg,read,write
from .experiment import core,network,check,CFG,SEED,Simulator,checked_flows


def replay(k,net,archive,old):
    envs = [Simulator(core.scene(int(r['case']))) for r in archive]
    paths = [[] for e in envs]
    with torch.no_grad():
        for step in range(core.SLOTS):
            states,actions = zip(*(core.encode(e.observe(),'C') for e in envs))
            selected = []
            for r,options in zip(archive,actions):
                a = tuple(map(int,r['actions'].split('|')[step].split('.')))
                selected.append(next((i,j) for i,row in enumerate(options) for j,x in enumerate(row) if x==a))
            _,lp,v,*_ = net.decide(core.batch(states),torch.tensor(selected))
            for b,(i,m) in enumerate(selected):
                _,reward,_ = envs[b].step(actions[b][i][m])
                assert int(archive[b]['rewards'].split('|')[step])==reward
                paths[b].append((states[b],(i,m),float(lp[b]),float(v[b]),scaled(reward)))
    rows=[]
    for r,env,path in zip(archive,envs,paths):
        checked_flows(env)
        case=r['case']
        targets=gae([p[4] for p in path],[p[3] for p in path],core.base.CFG['lambda'])
        for step,(p,(a,v)) in enumerate(zip(path,targets)):
            key=(case,str(step))
            assert abs(a*50-float(old[key][0]['advantage']))<1e-4
            rows.append((*p[:3],a,v,key))
    return rows


def audit_gradient(k,history,old,branches):
    net=network(k)
    rows=replay(k,net,[r for r in history if int(r['update'])==k+1],old)
    assert len(rows)==512 and not L['normalize_advantage']
    params=list(net.node.parameters())
    def gradient(scalar):
        return torch.cat([v.flatten() for v in torch.autograd.grad(scalar,params,retain_graph=True)])
    states,actions,lp,adv,targets,keys=zip(*rows)
    act=torch.tensor(actions)
    _,new,v,ent,_,prob=net.decide(core.batch(states),act)
    ratio=(new-torch.tensor(lp)).exp()
    assert float((ratio.detach()-1).abs().max())<1e-5
    g=gradient((torch.tensor(adv)*ratio).mean())
    e=gradient(P['entropy_coef']*ent.mean())
    # At old=new the soft penalty has zero derivative. The critic has no node parameters.
    expected=next(r for r in core.read(f'{SEED}_C_updates.csv')
                  if int(r['update'])==k+1 and int(r['epoch'])==1)
    loss=float((.5*(v.detach()-torch.tensor(targets)).square()).mean())
    assert abs(loss-float(expected['value_loss']))<1e-6
    assert abs(float(ent.detach().mean())-float(expected['entropy']))<1e-6
    def contrast(field,streams):
        q=torch.zeros_like(prob)
        for i,key in enumerate(keys):
            if key not in branches:
                assert int(prob[i].count_nonzero())==1
                continue
            by_role=groups([r for r in branches[key] if int(r['stream']) in streams],'role')
            for (m,),rs in by_role.items():
                assert abs(float(prob[i,int(m)].detach())-float(rs[0]['prob']))<1e-5
                q[i,int(m)]=avg(rs,field)/50
        centered=q-(q*prob.detach()).sum(1,keepdim=True)
        return gradient((prob*centered).sum(1).mean())
    mc=contrast('mc',range(4))
    gae_grad=contrast('advantage',range(4))
    def cosine(x,y):
        return float(torch.nn.functional.cosine_similarity(x,y,dim=0))
    return dict(checkpoint=k,batch=k+1,value_loss=loss,score_norm=float(g.norm()),
                entropy_norm=float(e.norm()),mc_norm=float(mc.norm()),
                score_vs_mc=cosine(g,mc),score_entropy_vs_mc=cosine(g+e,mc),
                paired_gae_vs_mc=cosine(gae_grad,mc),
                split_mc=cosine(contrast('mc',[0,1]),contrast('mc',[2,3])))


if __name__=='__main__':
    setup()
    check()
    old=groups(read('historical'),'case','step')
    branches=groups(read('sampled'),'case','step')
    train=core.read(f'{SEED}_C_train.csv')
    write('gradients',[audit_gradient(k,train,old,branches) for k in CFG['training_snapshots']])
