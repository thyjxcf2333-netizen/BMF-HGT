"""P2 correctness run only: fit a tiny fixed batch, then exercise P1 integration."""
import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from src.env import Simulator, rollout, shortest, synthetic
from src.env.__main__ import ROOT, git
from src.env.audit import audit
from src.graph import build, shortlist
from src.models import BMFHGT


def fixtures(config, device, path):
    """One informative decision per instance. Save all candidates, including failed ties."""
    c = config["smoke"]
    xs, ys = [], []
    with path.open("w") as f:
        for seed in range(c["first_seed"], c["first_seed"] + 4*c["states"]):
            env = Simulator(synthetic(c["orders"], c["stations"], seed))
            obs = env.observe()
            while not env.done:
                pool = shortlist(obs,config["pool"])
                costs = [rollout(obs,a)[0] for a in pool]
                keep = max(costs) > min(costs)
                f.write(json.dumps(dict(seed=seed,obs=asdict(obs),actions=pool,
                                        costs=costs,used=keep))+"\n")
                if keep:
                    xs.append(build(obs,pool).to(device))
                    raw = torch.tensor(costs,dtype=torch.float32,device=device)
                    ys.append((raw.mean()-raw)/c["time_unit"])
                    break
                obs,_,_ = env.step(shortest(obs))
            if len(xs) == c["states"]:
                return xs, ys
    raise RuntimeError("too few informative states")


def loss_terms(outputs, targets, config):
    tau = config["temperature"]
    terms = []
    for out, y in zip(outputs, targets):
        s = out.scores
        val = F.smooth_l1_loss(s-s.mean(),y)
        rank = -(torch.softmax(y/tau,0)*torch.log_softmax(s/tau,0)).sum()
        regret = y.max()-y[s.argmax()]
        terms.append(torch.stack([val+config["ranking_weight"]*rank,val,rank,regret]))
    return torch.stack(terms).mean(0)


def fit(model, config, device, out):
    c = config["smoke"]
    graphs, targets = fixtures(config,device,out/"labels.jsonl")
    optimizer = torch.optim.AdamW(model.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    with (out/"fit.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step","loss","huber","ranking_ce","score_regret"])
        for step in range(c["steps"]+1):
            model.eval()
            with torch.no_grad():
                values = loss_terms(model(graphs),targets,c)
                if not torch.isfinite(values).all():
                    raise FloatingPointError("nonfinite objective")
                writer.writerow([step,*values.tolist()])
                if step in (0,c["steps"]):
                    print("step",step,"loss, huber, ranking, regret",values.tolist(),flush=True)
            if step == c["steps"]:
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_terms(model(graphs),targets,c)[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),c["clip"],error_if_nonfinite=True)
            optimizer.step()
    checkpoint = out/"p2_smoke.pt"
    torch.save({"model":model.state_dict(),"config":config,"steps":c["steps"],
                "optimizer":optimizer.state_dict()},checkpoint)
    loaded = BMFHGT(**config["model"]).to(device).eval()
    loaded.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["model"])
    with torch.no_grad():
        for a,b in zip(model(graphs),loaded(graphs)):
            torch.testing.assert_close(a.scores,b.scores)
    return loaded


def tick(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()*1000


@torch.inference_mode()
def episode(model, config, device, n, w, seed, out):
    scenario = synthetic(n,w,seed)
    env = Simulator(scenario)
    obs = env.observe()
    rows = []
    with (out/f"decisions_{n}_{seed}.jsonl").open("w") as log:
        while not env.done:
            start = tick(device)
            pool = shortlist(obs,config["pool"])
            chosen, scores, ranked, costs = pool[0], [], [], []
            timing = dict(graph_ms=0,encode_ms=0,feedback_readout_ms=0,rank_ms=0,rollout_ms=0)
            generated = tick(device)
            if len(pool)>1:
                graph = build(obs,pool).to(device)
                built = tick(device)
                h, = model.encode([graph])
                encoded = tick(device)
                result = model.score(graph,h)
                scored = tick(device)
                if not torch.isfinite(result.scores).all():
                    raise FloatingPointError("nonfinite score on legal candidate")
                scores = result.scores.tolist()
                # Stable tie break by action ID, independent of candidate enumeration.
                ranked = sorted(range(len(pool)),key=lambda i:(-scores[i],pool[i]))[:config["top_k"]]
                sorted_at = tick(device)
                costs = [rollout(obs,pool[i])[0] for i in ranked]
                chosen = min((cost,pool[i]) for cost,i in zip(costs,ranked))[1]
                timing.update(graph_ms=built-generated,encode_ms=encoded-built,
                              feedback_readout_ms=scored-encoded,rank_ms=sorted_at-scored,
                              rollout_ms=tick(device)-sorted_at)
            elapsed = tick(device)-start
            row = dict(step=len(rows),time=obs.time,feasible=len(tuple(obs.actions())),
                       pool=pool,scores=scores,ranked=ranked,costs=costs,chosen=chosen,
                       generate_ms=generated-start,**timing,total_ms=elapsed)
            obs,reward,_ = env.step(chosen)
            row["reward"] = reward
            rows.append(row)
            log.write(json.dumps(row,allow_nan=False)+"\n")
    audit(env)
    if len(rows)!=2*n or sum(r["reward"] for r in rows)!=env.total_reward:
        raise AssertionError("episode accounting mismatch")
    with (out/f"tasks_{n}_{seed}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(asdict(obs.tasks[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in obs.tasks)
    result = dict(orders=n,stations=w,seed=seed,decisions=len(rows),
                  scored=sum(bool(r["scores"]) for r in rows),
                  rollouts=sum(len(r["costs"]) for r in rows),
                  tasks=len(obs.tasks),flow=env.mean_flow,reward=env.total_reward)
    for name in ("generate_ms",*timing,"total_ms"):
        result[name] = sum(r[name] for r in rows)
    return result


def run(config, out, device):
    if not 1 <= config["top_k"] <= config["pool"]:
        raise ValueError("invalid top-k budget")
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    model = BMFHGT(**config["model"]).to(device)
    files = sorted((ROOT/"src").rglob("*.py"))
    meta = dict(config=config,version="P1-synthetic-v1",commit=git("rev-parse","HEAD"),
                status=git("status","--porcelain"),started=datetime.now(timezone.utc).isoformat(),
                sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                python=platform.python_version(),torch=torch.__version__,device=str(device),
                threads=torch.get_num_threads(),parameters=sum(p.numel() for p in model.parameters()))
    (out/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(out,meta["parameters"],"parameters",flush=True)
    model = fit(model,config,device,out)
    with (out/"episodes.csv").open("w",newline="") as f:
        for index, spec in enumerate(config["episodes"]):
            row = episode(model,config,device,*spec,out)
            if index == 0:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
    (out/"SUCCESS").write_text("P2 integration checks passed. Diagnostic only.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/p2.json")
    parser.add_argument("--out",type=Path,default=ROOT/"runs"/datetime.now().strftime("p2_%Y%m%d_%H%M%S"))
    parser.add_argument("--device",default="cpu")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()),args.out,torch.device(args.device))
