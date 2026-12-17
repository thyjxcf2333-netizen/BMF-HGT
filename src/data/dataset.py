from dataclasses import dataclass
from hashlib import sha256
import json
import torch

from src.env import Simulator, synthetic, Action
from src.graph import build, shortlist


@dataclass
class Sample:
    seed: int
    step: int
    graph: object
    costs: torch.Tensor


def manifest(root):
    index = json.loads((root/"index.json").read_text())
    raw = (root/"manifest.json").read_bytes()
    if sha256(raw).hexdigest() != index["manifest_sha"]:
        raise ValueError("data manifest mismatch")
    info = json.loads(raw)
    seeds = [r["seed"] for rows in info["specs"].values() for r in rows]
    if len(seeds) != len(set(seeds)):
        raise ValueError("split overlap")
    return info,index


def load_split(root, name, limit=None):
    if name not in ("train","validation"):
        raise ValueError("only development splits are accessible")
    info,index = manifest(root)
    samples = []
    for spec in info["specs"][name]:
        path = f"{name}/{spec['seed']}.json"
        raw = (root/path).read_bytes()
        if sha256(raw).hexdigest() != index["files"][path]:
            raise ValueError(f"instance checksum failed {path}")
        rec = json.loads(raw)
        env = Simulator(synthetic(**spec))
        obs = env.observe()
        for step in rec["steps"]:
            pool = tuple(Action(*a) for a in step["pool"])
            if obs.time != step["time"] or pool != shortlist(obs,info["config"]["pool"]):
                raise ValueError("trajectory no longer matches graph code")
            if len(pool)>1:
                if len(step["costs"])!=len(pool):
                    raise ValueError("incomplete labels")
                samples.append(Sample(spec["seed"],step["id"],build(obs,pool),
                                      torch.tensor(step["costs"],dtype=torch.float32)))
            obs,_,_ = env.step(pool[step["selected"]])
        if env.mean_flow != rec["flow"]:
            raise ValueError("replay mismatch")
        if limit and len(samples)>=limit:
            return samples[:limit]
    return samples
