"""Complete validation episodes only. Reserved test instances are never loaded."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from src.data.dataset import manifest
from src.env import Simulator, synthetic, rollout, shortest
from src.env.audit import audit
from src.graph import build, shortlist
from src.learning.batch import Batch
from src.learning.io import configure, log
from src.models import BMFHGT


@torch.no_grad()
def evaluate(info, model, device, kind, path, q_head=None, top_k=1):
    if model is not None:
        model.eval()
    groups = defaultdict(list)
    for spec in info["specs"]["validation"]:
        groups[spec["n"]].append(spec)
    results = []
    start = perf_counter()
    with path.open("w") as f:
        for n,specs in groups.items():
            envs = [Simulator(synthetic(**s)) for s in specs]
            observations = [e.observe() for e in envs]
            trajectories = [[] for _ in envs]
            for _ in range(2*n):
                pools = [shortlist(o,info["config"]["pool"]) for o in observations]
                if model is not None:
                    graphs = [build(o,p) for o,p in zip(observations,pools)]
                    pred = Batch(graphs,device)(model,q_head)
                    scores = getattr(pred,kind).tolist()
                else:
                    scores = [[-i for i in range(len(pool))] for pool in pools]
                for j,(env,o,pool) in enumerate(zip(envs,observations,pools)):
                    values = scores[j][:len(pool)]
                    ranked = sorted(range(len(pool)),key=lambda i:(-values[i],pool[i]))[:top_k]
                    costs = []
                    if len(ranked)>1:
                        costs = [rollout(o,pool[i],shortest)[0] for i in ranked]
                        idx = min(zip(costs,ranked),key=lambda t:(t[0],pool[t[1]]))[1]
                    else:
                        idx = ranked[0]
                    observations[j],reward,_ = env.step(pool[idx])
                    trajectories[j].append(dict(time=o.time,pool=pool,scores=values,selected=idx,
                                                 reward=reward,rank=ranked,costs=costs))
            for spec,env,steps in zip(specs,envs,trajectories):
                audit(env)
                row = dict(**spec,flow=env.mean_flow)
                results.append(row)
                f.write(json.dumps(dict(**row,steps=steps),allow_nan=False)+"\n")
    return dict(flow=mean(r["flow"] for r in results),instances=len(results),
                by_size={n:mean(r["flow"] for r in results if r["n"]==n) for n in groups},
                seconds=perf_counter()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    args = p.parse_args()
    info,_ = manifest(args.root/"data")
    device = torch.device(args.device)
    configure(device)
    out = args.root/"online"
    out.mkdir(exist_ok=True)
    for seed in [None,*args.seeds]:
        if seed is None:
            model = None
        else:
            folder = args.root/f"l0_{seed}"
            if not (folder/"SUCCESS").exists():
                raise RuntimeError(f"unfinished training: {seed}")
            ck = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
            model = BMFHGT(**ck["config"]["model"]).to(device)
            model.load_state_dict(ck["model"])
        for k in (1,2):
            name = f"l0_{seed}_k{k}" if seed else f"rule_k{k}"
            if (out/f"{name}.json").exists():
                continue
            stats = evaluate(info,model,device,"score",out/f"{name}.jsonl",top_k=k)
            log(out/"summary.jsonl",dict(name=name,**stats))
            (out/f"{name}.json").write_text(json.dumps(stats)+"\n")


if __name__ == "__main__":
    main()
