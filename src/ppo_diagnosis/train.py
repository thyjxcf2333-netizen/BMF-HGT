"""Read-only probes around the original run_episode and optimize functions."""
from .common import *
from src.hgt_ppo.experiment import run_episode, optimize
from src.rl import gae
from math import fsum
import platform


def gradients(net,paths,mode,k):
    rows, graphs, actions = [], [], []
    for case,path in paths:
        rewards=[x[-1] for x in path]
        values=[x[-2] for x in path]
        td=[r+v1-v for r,v1,v in zip(rewards,values[1:]+[0],values)]
        lam=CFG['ppo']['gae']
        estimates=gae(rewards,values,lam)
        mc=gae(rewards,values,1.)
        for i,(g,a,logp,v,r) in enumerate(path):
            adv,target=estimates[i]
            actual=fsum(rewards[i:])
            assert abs(mc[i][1]-actual)<1e-10
            assert abs(adv-fsum(lam**j*d for j,d in enumerate(td[i:])))<1e-10
            rows.append(dict(mode=mode,update=k,case=case,step=i,legal=int(g.mask.sum()),
                             reward=r,v=v,td=td[i],adv=adv,target=target,mc=actual,old_p=float(torch.tensor(logp).exp())))
            graphs.append(g)
            actions.append(a)
    aa=torch.tensor([r['adv'] for r in rows])
    norm=(aa-aa.mean())/aa.std(unbiased=False).clamp_min(1e-8)
    for r,x in zip(rows,norm.tolist()):
        r['z']=x
    pi,value=net(graphs)
    logp=pi.log_prob(torch.tensor(actions))
    targets=torch.tensor([r['target'] for r in rows])
    actor=-(norm*logp).mean()
    critic=CFG['ppo']['value_coef']*(value-targets).square().mean()
    shared=[p for name,p in net.named_parameters() if not name.startswith(('actor.','critic.')) and p.requires_grad]
    def grad(loss,params):
        return torch.cat([p.flatten() for p in torch.autograd.grad(loss,params,retain_graph=True)])
    ag=grad(actor,list(net.actor.parameters()))
    cg=grad(critic,list(net.critic.parameters()))
    stats=dict(mode=mode,update=k,actor_head=float(ag.norm()),critic_head=float(cg.norm()),
               encoder_actor=0.,encoder_critic=0.,cosine='')
    if shared:
        a,b=grad(actor,shared),grad(critic,shared)
        stats.update(encoder_actor=float(a.norm()),encoder_critic=float(b.norm()),
                     cosine=float(torch.cosine_similarity(a,b,dim=0)))
    assert torch.isfinite(ag).all() and ag.norm()>0 and torch.isfinite(cg).all()
    return rows,stats


def train(mode):
    cfg=CFG['ppo']
    out=DATA/'train'
    torch.manual_seed(CFG['seed'])
    rng=Random(CFG['seed'])
    net=JointHGT(**CFG['model'])
    if mode=='frozen':
        for name,p in net.named_parameters():
            p.requires_grad_(name.startswith(('actor.','critic.')))
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=cfg['lr'])
    logs,detail,stats=[],[],[]
    def snapshot(k):
        torch.save(net.state_dict(),out/f'{mode}_{k}.pt')
    snapshot(0)
    for k in list(ROUNDS)[1:]:
        paths=[]
        for case in CFG['train_ids'][2*k-2:2*k]:
            log,path=run_episode(case,'full',net,train=True)
            assert replay(case,log['steps'],log['flows'])==log['mean_flow']
            logs.append(log)
            paths.append((case,path))
        rows,diag=gradients(net,paths,mode,k)
        info=optimize(net,opt,[p for c,p in paths],rng,cfg)
        snapshot(k)
        with torch.no_grad():
            all_samples=[item for _,path in paths for item in path]
            new,v=net([s[0] for s in all_samples])
            p=new.log_prob(torch.tensor([s[1] for s in all_samples])).exp()
            for row,prob,pred in zip(rows,p.tolist(),v.tolist()):
                row.update(new_p=prob,new_v=pred)
        detail.extend(rows)
        stats.append(dict(**diag,**info))
        print(mode,k,round(diag['actor_head'],5),round(info['value_mse'],6),flush=True)
    initial=torch.load(out/f'{mode}_0.pt',weights_only=True)
    if mode=='joint':
        expected=restore(HIST/'pilot/train/full.pt','full')
        assert all(torch.equal(x,expected.state_dict()[n]) for n,x in net.state_dict().items())
        assert json.loads(json.dumps(logs))==read(HIST/'pilot/train/full_train.json')
    else:
        for n,x in net.state_dict().items():
            if not n.startswith(('actor.','critic.')):
                assert torch.equal(x,initial[n])
    table(out/f'{mode}_steps.csv',detail)
    table(out/f'{mode}_gradient.csv',stats)
    save(out/f'{mode}_episodes.json',logs)


if __name__=='__main__':
    setup()
    out=DATA/'train'
    out.mkdir(exist_ok=False)
    for mode in MODES:
        train(mode)
    assert all(torch.equal(v,net_at('frozen',0).state_dict()[n]) for n,v in net_at('joint',0).state_dict().items())
    save(out/'metadata.json',dict(commit=git('rev-parse','HEAD'),config=CFG,validation=VALID,
        torch=str(torch.__version__),python=platform.python_version(),joint_exact=True,frozen_encoder_unchanged=True))
