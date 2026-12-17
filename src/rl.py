"""P3 staged PPO, Double DQN and snapshot Dyna on the P1 simulator."""
import argparse
from collections import defaultdict, deque
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch
from torch import nn
from torch.distributions import Categorical
import torch.nn.functional as F

from src.data.dataset import manifest
from src.env import Simulator, synthetic
from src.env.__main__ import ROOT
from src.env.audit import audit
from src.evaluate import evaluate
from src.graph import build, shortlist
from src.learning.batch import Batch
from src.learning.io import configure, prepare, save, log
from src.models import BMFHGT

BRANCHES = ("ppo_init","ppo_scratch","ddqn","ddqn_extra","dyna")


def schedule(info, c):
    buckets = defaultdict(list)
    for s in info["specs"]["train"]:
        buckets[s["n"]].append(s)
    sizes = sorted(buckets)
    order = [sizes[0],sizes[len(sizes)//2],sizes[-1],sizes[len(sizes)//2]]
    cursor = defaultdict(int)
    for r in range(c["rounds"]):
        n = order[r%4]
        specs = [buckets[n][(cursor[n]+i)%len(buckets[n])] for i in range(c["parallel"])]
        cursor[n] += c["parallel"]
        yield specs


def gae(rewards, values, lam):
    """One entire episode, undiscounted. The last transition never bootstraps."""
    adv, next_value = 0.,0.
    pairs = []
    for r,v in reversed(list(zip(rewards,values,strict=True))):
        adv = r + next_value - v + lam*adv
        pairs.append((adv,adv+v))
        next_value = v
    return pairs[::-1]


def double_target(reward, live, online_q, target_q):
    """Only nonterminal successors are packed; illegal actions already have -inf."""
    result = reward.clone()
    if live:
        selected = online_q.argmax(1,keepdim=True)
        result[live] += target_q.gather(1,selected).flatten()
    return result


def graph(obs,pool):
    return build(obs,shortlist(obs,pool))


def simulated(obs,a,pool,scale):
    # No true upcoming orders or durations: absorbing state ends the visible subset.
    shifted,reward,done = Simulator.predict(obs).step(a)
    return reward/scale,None if done else graph(shifted,pool)


@torch.no_grad()
def collect(specs, net, head, device, pool, scale, epsilon, dyna, rng, synth_rng):
    envs = [Simulator(synthetic(**s)) for s in specs]
    trajectories = [[] for e in envs]
    summary,extra = [],[]
    extra_time = 0.
    for _ in range(2*specs[0]["n"]):
        obs = [e.observe() for e in envs]
        gs = [graph(o,pool) for o in obs]
        pred = Batch(gs,device)(net,head)
        if head is None:
            pi = Categorical(logits=pred.policy)
            chosen = pi.sample()
            old = pi.log_prob(chosen).tolist()
            values = pred.value.tolist()
            indices = chosen.tolist()
        else:
            indices = pred.q.argmax(1).tolist()
            values = pred.q.amax(1).tolist()
            old = [0.]*len(gs)
        for i,(env,g) in enumerate(zip(envs,gs)):
            idx = rng.randrange(len(g.actions)) if head is not None and rng.random()<epsilon else indices[i]
            alt = None
            if dyna and len(g.actions)>1 and synth_rng.random()<.4:
                start = perf_counter()
                alt = (idx+1+synth_rng.randrange(len(g.actions)-1))%len(g.actions)
                extra.append((g,alt,*simulated(obs[i],g.actions[alt],pool,scale)))
                extra_time += perf_counter()-start
            _,r,_ = env.step(g.actions[idx])
            trajectories[i].append((g,idx,r/scale,old[i],values[i],alt))
    for spec,env,traj in zip(specs,envs,trajectories):
        audit(env)
        summary.append(dict(spec=spec,flow=env.mean_flow,
                            steps=[dict(id=i,selected=a,raw_reward=round(r*scale),
                                        logp=p if head is None else None,
                                        baseline=v,simulated=alt)
                                   for i,(_,a,r,p,v,alt) in enumerate(traj)]))
    return trajectories,summary,extra,extra_time


def transitions(trajectories):
    for traj in trajectories:
        for i,(g,a,r,*_) in enumerate(traj):
            yield g,a,r,traj[i+1][0] if i+1<len(traj) else None


def restore_replay(folder, upto, replay, imagined, pool, scale):
    """Rebuild from compact, auditable action histories rather than pickle graph objects."""
    for r in range(1,upto+1):
        episodes = json.loads((folder/f"train_{r}.json").read_text())
        trajectories,extra = [],[]
        for j,row in enumerate(episodes):
            env = Simulator(synthetic(**row["spec"]))
            traj = []
            for i,step in enumerate(row["steps"]):
                obs = env.observe()
                g = graph(obs,pool)
                idx,alt = step["selected"],step["simulated"]
                if alt is not None:
                    extra.append((i,j,(g,alt,*simulated(obs,g.actions[alt],pool,scale))))
                _,reward,_ = env.step(g.actions[idx])
                if reward!=step["raw_reward"]:
                    raise ValueError("replay diverged")
                traj.append((g,idx,reward/scale))
            trajectories.append(traj)
        replay.extend(transitions(trajectories))
        imagined.extend(row for _,_,row in sorted(extra))


def update(loss,opt,clip):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],clip,error_if_nonfinite=True)
    opt.step()


def ppo_update(trajs,net,opt,c,device,rng):
    samples = []
    for traj in trajs:
        targets = gae([s[2] for s in traj],[s[4] for s in traj],c["gae"])
        samples.extend((g,a,lp,adv,ret) for (g,a,_,lp,_,_),(adv,ret) in zip(traj,targets))
    diagnostics = []
    for _ in range(c["ppo_passes"]):
        rng.shuffle(samples)
        for start in range(0,len(samples),c["batch"]):
            rows = samples[start:start+c["batch"]]
            out = Batch([s[0] for s in rows],device)(net)
            act,old,adv,ret = torch.tensor([s[1:] for s in rows],device=device).T
            pi = Categorical(logits=out.policy)
            diff = pi.log_prob(act.long())-old
            ratio = diff.exp()
            norm = (adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
            clipped = ratio.clamp(1-c["ppo_clip"],1+c["ppo_clip"])
            policy = -torch.minimum(ratio*norm,clipped*norm).mean()
            value = F.smooth_l1_loss(out.value,ret)
            entropy = pi.entropy().mean()
            update(policy+.5*value-c["entropy"]*entropy,opt,c["clip"])
            diagnostics.append(torch.stack([policy,value,entropy,(ratio-1-diff).mean(),
                                             (ratio!=clipped).float().mean()]).detach())
    return dict(updates=len(diagnostics),**dict(zip(
        ("actor","critic","entropy","kl","clip_fraction"),torch.stack(diagnostics).mean(0).tolist())))


def q_update(replay,imagined,net,head,target,target_head,opt,c,device,rng,branch,updates):
    metrics = []
    count = c["updates"] + (c["dyna_extra"] if branch in ("ddqn_extra","dyna") else 0)
    synthetic_samples = 0
    for k in range(count):
        source = imagined if k>=c["updates"] and branch=="dyna" and imagined else replay
        rows = rng.sample(list(source),min(len(source),c["batch"]))
        synthetic_samples += len(rows) if source is imagined else 0
        actions = torch.tensor([r[1] for r in rows],device=device)
        rewards = torch.tensor([r[2] for r in rows],device=device)
        live = [j for j,s in enumerate(rows) if s[3] is not None]
        with torch.no_grad():
            if live:
                nxt = Batch([rows[i][3] for i in live],device)
                online = nxt(net,head).q
                frozen = nxt(target,target_head).q
                y = double_target(rewards,live,online,frozen)
                gap = (frozen.amax(1)-frozen.gather(1,online.argmax(1,keepdim=True)).flatten()).mean()
            else:
                y,gap = rewards,rewards.new_zeros(())
        q = Batch([s[0] for s in rows],device)(net,head).q.gather(1,actions[:,None]).flatten()
        loss = F.smooth_l1_loss(q,y)
        update(loss,opt,c["clip"])
        metrics.append(torch.stack([loss,q.mean(),y.mean(),gap]).detach())
        if (updates+k+1)%c["target_interval"]==0:
            target.load_state_dict(net.state_dict())
            target_head.load_state_dict(head.state_dict())
    return dict(updates=count,synthetic_samples=synthetic_samples,**dict(zip(
        ("td_loss","q_mean","target_mean","max_backup_gap"),torch.stack(metrics).mean(0).tolist())))


def train(root, cfg, seed, branch, device, resume=False):
    folder = root/f"{branch}_{seed}"
    c = cfg["rl"]
    # Scale every trajectory identically, without ever exposing its future size.
    scale = 20*c["unit"]
    init = root/f"l0_{seed}"/"best.pt" if branch=="ppo_init" else None
    extra = dict(algorithm=branch,rl_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                 evaluator_sha=sha256((ROOT/"src/evaluate.py").read_bytes()).hexdigest(),
                 init_hash=sha256(init.read_bytes()).hexdigest() if init else None)
    info = prepare(folder,root/"data",dict(**cfg,**extra),device,seed,resume)
    pool = info["config"]["pool"]
    torch.manual_seed(seed)
    rng, explore, synth = Random(seed),Random(seed+1),Random(seed+2)
    # eval() only disables dropout. Gradients stay enabled during optimizer updates.
    net = BMFHGT(**cfg["model"]).to(device).eval()
    head = None
    if init:
        ck = torch.load(init,map_location="cpu",weights_only=True)
        if ck["config"]!=cfg or ck["seed"]!=seed:
            raise ValueError("incompatible pretraining checkpoint")
        net.load_state_dict(ck["model"])
        net.policy.load_state_dict(net.benefit.state_dict())
        del ck
    params = list(net.parameters())
    if not branch.startswith("ppo"):
        head = nn.Linear(net.hidden,1).to(device)
        target,target_head = deepcopy(net).requires_grad_(False),deepcopy(head).requires_grad_(False)
        params += list(head.parameters())
    opt = torch.optim.AdamW(params,lr=c["ppo_lr" if head is None else "dqn_lr"])
    replay,imagined = deque(maxlen=c["replay"]),deque(maxlen=c["replay"])
    first,updates,total,model_total = 1,0,0,0
    best = float("inf")
    if resume and (folder/"last.pt").exists():
        ck = torch.load(folder/"last.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first,updates,total,model_total,best = (ck["round"]+1,ck["updates"],ck["total"],
                                                ck["model_total"],ck["best"])
        if head is not None:
            head.load_state_dict(ck["head"])
            target.load_state_dict(ck["target"])
            target_head.load_state_dict(ck["target_head"])
            restore_replay(folder,first-1,replay,imagined,pool,scale)
        for generator,state in zip((rng,explore,synth),ck["random"]):
            generator.setstate(state)
        torch.set_rng_state(ck["cpu_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(ck["gpu_rng"])
        del ck
    for r,specs in enumerate(schedule(info,c),1):
        if r<first:
            continue
        start = perf_counter()
        epsilon = max(c["epsilon_floor"],1-(r-1)/max(1,.75*c["rounds"]))
        trajs,episodes,extra_rows,extra_time = collect(
            specs,net,head,device,pool,scale,epsilon,branch=="dyna",explore,synth)
        end_collect = perf_counter()
        (folder/f"train_{r}.json").write_text(json.dumps(episodes,allow_nan=False)+"\n")
        total += sum(map(len,trajs))
        model_total += len(extra_rows)
        t0 = perf_counter()
        if head is None:
            stats = ppo_update(trajs,net,opt,c,device,rng)
        else:
            replay.extend(transitions(trajs))
            imagined.extend(extra_rows)
            stats = q_update(replay,imagined,net,head,target,target_head,opt,c,device,rng,branch,updates)
            stats["epsilon"] = epsilon
        updates += stats["updates"]
        row = dict(seed=seed,branch=branch,round=r,total=total,model_total=model_total,
                   training_flow=mean(e["flow"] for e in episodes),updates_total=updates,
                   collect_seconds=end_collect-start-extra_time,sim_seconds=extra_time,
                   update_seconds=perf_counter()-t0,**stats)
        if r in (1,c["rounds"]//2,c["rounds"]):
            val = evaluate(info,net,device,"policy" if head is None else "q",
                           folder/f"validation_{r}.jsonl",head)
            row["validation"] = val
            checkpoint = dict(model=net.state_dict(),head=head.state_dict() if head is not None else None,
                              seed=seed,branch=branch,round=r,validation=val,config=cfg)
            if val["flow"]<best:
                best = val["flow"]
                save(folder/"best.pt",checkpoint)
            save(folder/"last.pt",dict(**checkpoint,optimizer=opt.state_dict(),updates=updates,
                 total=total,model_total=model_total,best=best,
                 target=target.state_dict() if head is not None else None,
                 target_head=target_head.state_dict() if head is not None else None,
                 random=[g.getstate() for g in (rng,explore,synth)],cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state() if device.type=="cuda" else None))
        log(folder/"curve.jsonl",row)
    (folder/"SUCCESS").write_text("RL diagnostic completed\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"configs/p3.json")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--branches",choices=BRANCHES,nargs="+",default=BRANCHES)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    configure(device)
    cfg = json.loads(args.config.read_text())
    for seed in args.seeds:
        for branch in args.branches:
            if args.resume and (args.root/f"{branch}_{seed}"/"SUCCESS").exists():
                continue
            train(args.root,cfg,seed,branch,device,args.resume)


if __name__=="__main__":
    main()
