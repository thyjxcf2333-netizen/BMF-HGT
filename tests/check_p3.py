"""Replay P3 validation episodes on CPU and compare sampled scores to training logs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from src.env import Simulator, synthetic
from src.env.audit import audit
from src.graph import build, shortlist
from src.learning.batch import Batch
from src.models import BMFHGT
from src.rl import BRANCHES


def replay(path, specs, limit, counts, model=None, head=None, field="score"):
    graphs, expected = [], []
    seen = set()
    for line in path.read_text().splitlines():
        episode = json.loads(line)
        seed = episode["seed"]
        assert seed not in seen
        seen.add(seed)
        env = Simulator(synthetic(**specs[seed]))
        obs = env.observe()
        steps = episode["steps"]
        multi = [i for i,s in enumerate(steps) if len(s["pool"])>1]
        probes = {multi[0],multi[len(multi)//2],multi[-1]} if multi else set()
        for i,step in enumerate(steps):
            pool = shortlist(obs,limit)
            assert step["pool"]==[list(a) for a in pool] and obs.time==step["time"]
            if model is not None and i in probes:
                graphs.append(build(obs,pool))
                expected.append(torch.tensor(step["scores"],dtype=torch.float32))
            obs,reward,_ = env.step(pool[step["selected"]])
            assert reward==step["reward"]
        audit(env)
        assert env.done and env.mean_flow==episode["flow"]
        counts.update(episodes=1,decisions=len(steps))
    assert seen==set(specs)
    errors = []
    for i in range(0,len(graphs),16):
        y = Batch(graphs[i:i+16],"cpu")(model,head)
        actual = getattr(y,field)[y.mask]
        saved = torch.cat(expected[i:i+16])
        torch.testing.assert_close(actual,saved,atol=1e-5,rtol=1e-4)
        errors.append((actual-saved).abs().max().item())
    counts.update(probes=len(graphs))
    return max(errors,default=0.)


@torch.inference_mode()
def check(root, seeds):
    torch.set_num_threads(1)
    info = json.loads((root/"data/manifest.json").read_text())
    specs = {s["seed"]:s for s in info["specs"]["validation"]}
    limit = info["config"]["pool"]
    cfg = json.loads(next(root.glob("l0_*/run.json")).read_text())["config"]
    counts = Counter()
    errors = []
    for k in (1,2):
        replay(root/"online"/f"rule_k{k}.jsonl",specs,limit,counts)
    for seed in seeds or cfg["seeds"]:
        for branch in ("l0",*BRANCHES):
            folder = root/f"{branch}_{seed}"
            assert (folder/"SUCCESS").exists()
            meta = json.loads((folder/"run.json").read_text())
            assert meta["index_sha"]==sha256((root/"data/index.json").read_bytes()).hexdigest()
            for key in cfg:
                assert cfg[key]==meta["config"][key]
            if branch=="ppo_init":
                assert sha256((root/f"l0_{seed}/best.pt").read_bytes()).hexdigest()==meta["config"]["init_hash"]
            model = BMFHGT(**cfg["model"]).eval()
            field = "score" if branch=="l0" else "policy" if branch.startswith("ppo") else "q"
            head = torch.nn.Linear(model.hidden,1).eval() if field=="q" else None
            # Use L0's selected epoch and the final fixed-budget RL checkpoint for replay.
            for filename in (("last","best") if branch=="l0" else ("best","last")):
                ck = torch.load(folder/f"{filename}.pt",map_location="cpu",weights_only=True)
                assert ck["seed"]==seed and ck["config"]==cfg and ck.get("branch","l0")==branch
                model.load_state_dict(ck["model"])
                if head is not None:
                    head.load_state_dict(ck["head"])
                if filename=="last":
                    assert "optimizer" in ck
                    if branch=="l0":
                        assert ck["epoch"]==cfg["supervised"]["epochs"]
                    else:
                        assert ck["round"]==cfg["rl"]["rounds"]
                del ck
                counts.update(checkpoints=1)
            paths = ([root/"online"/f"l0_{seed}_k{k}.jsonl" for k in (1,2)] if branch=="l0"
                     else [folder/f"validation_{cfg['rl']['rounds']}.jsonl"])
            for path in paths:
                errors.append(replay(path,specs,limit,counts,model,head,field))
        print(seed,dict(counts),"max score error",max(errors),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+")
    args = parser.parse_args()
    check(args.root,args.seeds)
