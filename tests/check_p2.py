"""Verify the saved P2 diagnostic with P1 replay and checkpoint re-scoring."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import torch

from src.env import Action, Simulator, synthetic
from src.env.audit import audit
from src.graph import build, shortlist
from src.models import BMFHGT


@torch.inference_mode()
def check(root, cuda):
    torch.set_num_threads(1)
    saved = torch.load(root/"p2_smoke.pt",map_location="cpu",weights_only=True)
    config = saved["config"]
    cpu = BMFHGT(**config["model"]).eval()
    cpu.load_state_dict(saved["model"])
    print(torch.__version__, "CUDA" if cuda else "CPU")
    if cuda:
        print(torch.cuda.get_device_name(0))
        gpu = BMFHGT(**config["model"]).eval().cuda()
        gpu.load_state_dict(saved["model"])
    with (root/"episodes.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results)==len(config["episodes"])
    for summary,(n,w,seed) in zip(results,config["episodes"]):
        env = Simulator(synthetic(n,w,seed))
        obs = env.observe()
        records = [json.loads(line) for line in (root/f"decisions_{n}_{seed}.jsonl").read_text().splitlines()]
        assert len(records)==2*n
        probes = [i for i,r in enumerate(records) if r["scores"]]
        selected = {probes[0],probes[len(probes)//2],probes[-1]} if probes else set()
        max_error = 0.
        for i,row in enumerate(records):
            pool = shortlist(obs,config["pool"])
            assert tuple(Action(*a) for a in row["pool"])==pool
            assert row["time"]==obs.time and len(tuple(obs.actions()))==row["feasible"]
            if len(pool)>1:
                top = sorted(range(len(pool)),key=lambda j:(-row["scores"][j],pool[j]))[:config["top_k"]]
                assert row["ranked"]==top
                chosen = min((v,pool[j]) for v,j in zip(row["costs"],top,strict=True))[1]
            else:
                chosen = pool[0]
            assert Action(*row["chosen"])==chosen
            if i in selected:
                g = build(obs,pool)
                y = cpu(g)
                torch.testing.assert_close(y.scores,torch.tensor(row["scores"]),atol=1e-5,rtol=1e-4)
                if cuda:
                    z = gpu(g.to("cuda"))
                    for name in ("scores","logits","state_value"):
                        a,b = getattr(y,name),getattr(z,name).cpu()
                        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)
                        max_error = max(max_error,(a-b).abs().max().item())
            obs,reward,_ = env.step(chosen)
            assert reward==row["reward"]
        audit(env)
        assert env.mean_flow==float(summary["flow"])
        with (root/f"tasks_{n}_{seed}.csv").open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in asdict(t).items()} for t in obs.tasks]
        print(n, "orders",len(records),"actions",len(obs.tasks),"tasks",len(selected),"rescored",
              f"max CPU/CUDA error {max_error:.3g}" if cuda else "", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cuda",action="store_true")
    args = parser.parse_args()
    check(args.directory,args.cuda)
