"""Instance-separated P3 data. Only train and validation trajectories are generated."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from src.env import Simulator, synthetic, shortest, rollout
from src.env.audit import audit
from src.env.__main__ import ROOT, git
from src.graph import shortlist


def split_specs(config):
    if set(config["splits"]) != {"train", "validation", "test"}:
        raise ValueError("expected train, validation and reserved test")
    specs = {}
    seeds = set()
    for name, (start, count) in config["splits"].items():
        rows = []
        for _ in range(count):
            for n,w in config["scales"]:
                for load in config["loads"]:
                    seed = start + len(rows)
                    if seed in seeds:
                        raise ValueError("overlapping production instance seeds")
                    seeds.add(seed)
                    rows.append(dict(n=n, stations=w, load=load, seed=seed))
        specs[name] = rows
    return specs


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(path)


def collect(job):
    path, spec, config = job
    if path.exists():
        return
    rng = Random(f"mix/{spec['seed']}")
    env = Simulator(synthetic(**spec))
    obs = env.observe()
    steps = []
    label_seconds = 0.
    while not env.done:
        pool = shortlist(obs,config["pool"])
        t = perf_counter()
        costs = [rollout(obs,a,shortest)[0] for a in pool] if len(pool)>1 else []
        label_seconds += perf_counter()-t
        method = rng.choices(("rule","lookahead","explore"),config["behavior"])[0]
        idx = 0
        if costs and method == "lookahead":
            idx = min(range(min(2,len(pool))), key=lambda i:(costs[i],pool[i]))
        elif method == "explore":
            idx = rng.randrange(len(pool))
        steps.append(dict(id=len(steps), time=obs.time, pool=pool, costs=costs,
                          method=method, selected=idx, feasible=len(tuple(obs.actions()))))
        obs,_,_ = env.step(pool[idx])
    audit(env)
    write_json(path,dict(spec=spec,steps=steps,flow=env.mean_flow,label_seconds=label_seconds))


def generate(config, out, workers):
    start = perf_counter()
    specs = split_specs(config)
    out.mkdir(exist_ok=True,parents=True)
    manifest = out/"manifest.json"
    sources = [Path(__file__),ROOT/"src/graph/build.py",*sorted((ROOT/"src/env").glob("*.py"))]
    source = {p.name:sha256(p.read_bytes()).hexdigest() for p in sources}
    info = dict(config=config,specs=specs,source=source)
    if manifest.exists():
        if json.loads(manifest.read_text()) != info:
            raise ValueError("different generator/configuration, use a new data directory")
    else:
        write_json(manifest,info)
    jobs = []
    for name in ("train","validation"):
        (out/name).mkdir(exist_ok=True)
        jobs += [(out/name/f"{row['seed']}.json",row,config) for row in specs[name]]
    if workers < 1:
        raise ValueError("workers must be positive")
    with ProcessPoolExecutor(workers) as executor:
        for i,_ in enumerate(executor.map(collect,jobs),1):
            if i%50==0:
                print(i,len(jobs),round(perf_counter()-start,1),flush=True)
    counts = {}
    files = {}
    for path,spec,_ in jobs:
        raw = path.read_bytes()
        obj = json.loads(raw)
        if spec != obj["spec"] or len(obj["steps"]) != 2*spec["n"]:
            raise ValueError(f"incomplete instance {path}")
        files[str(path.relative_to(out))] = sha256(raw).hexdigest()
        count = counts.setdefault(path.parent.name,dict(instances=0,decisions=0,states=0,
                                                       rollouts=0,label_worker_seconds=0.))
        count["instances"] += 1
        count["decisions"] += len(obj["steps"])
        count["states"] += sum(bool(s["costs"]) for s in obj["steps"])
        count["rollouts"] += sum(len(s["costs"]) for s in obj["steps"])
        count["label_worker_seconds"] += obj["label_seconds"]
    print(counts)
    write_json(out/"index.json",dict(counts=counts,files=files,workers=workers,
                                     manifest_sha=sha256(manifest.read_bytes()).hexdigest(),
                                     commit=git("rev-parse","HEAD"),seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/p3_data.json")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    generate(json.loads(args.config.read_text()),args.out,args.workers)
