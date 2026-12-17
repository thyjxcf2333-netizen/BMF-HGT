"""Audit P3 labels, validate complete episode metrics, export comparisons by seed and instance."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import mean, stdev

BRANCHES = ("ppo_init","ppo_scratch","ddqn","ddqn_extra","dyna")


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def save(out, name, rows):
    if rows:
        with (out/name).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def ordered(records, key):
    # Resuming a run can repeat unfinished rounds. Last complete record wins.
    indexed = {row[key]:row for row in records}
    return [indexed[i] for i in range(1,max(indexed)+1)]


def verify_episode(row, raw="reward"):
    steps = row["steps"]
    n = row["n"] if "n" in row else row["spec"]["n"]
    if len(steps)!=2*n or not isclose(-sum(t[raw] for t in steps)/n,row["flow"]):
        raise ValueError("reward, decisions or flow mismatch")
    for t in steps:
        if "pool" in t:
            if len(t["pool"])!=len(t["scores"]) or not all(map(isfinite,t["scores"])):
                raise ValueError("incomplete or non-finite output")
            pool,rank,costs = t["pool"],t["rank"],t["costs"]
            expected = sorted(range(len(pool)),key=lambda i:(-t["scores"][i],pool[i]))[:len(rank)]
            if not rank or rank!=expected or (len(rank)>1 and len(costs)!=len(rank)):
                raise ValueError("invalid candidate ranking")
            choice = min(zip(costs,rank),key=lambda x:(x[0],pool[x[1]]))[1] if costs else rank[0]
            if choice!=t["selected"]:
                raise ValueError("invalid choice")


def divergence(root, out, seeds):
    """Compare decisions only while the two policies still share a state."""
    rules = {r["seed"]:r for r in lines(root/"online"/"rule_k2.jsonl")}
    rows = []
    for seed in seeds:
        for ep in lines(root/"online"/f"l0_{seed}_k2.jsonl"):
            rule = rules[ep["seed"]]
            gain = rule["flow"]-ep["flow"]
            first, predicted = 0, 0.
            for i,(a,b) in enumerate(zip(rule["steps"],ep["steps"],strict=True),1):
                if a["time"]!=b["time"] or a["pool"]!=b["pool"]:
                    raise ValueError("state mismatch before decisions diverge")
                if a["selected"]!=b["selected"]:
                    first = i
                    predicted = min(a["costs"])-min(b["costs"])
                    break
            if not first and gain:
                raise ValueError("flow differs under identical actions")
            rows.append(dict(seed=seed,instance=ep["seed"],first_difference=first,
                             predicted_gain=predicted,episode_gain=gain))
    save(out,"first_difference.csv",rows)


def audit_data(root, out):
    data = root/"data"
    info = json.loads((data/"manifest.json").read_text())
    index = json.loads((data/"index.json").read_text())
    if sha256((data/"manifest.json").read_bytes()).hexdigest()!=index["manifest_sha"]:
        raise ValueError("wrong data split")
    ids = [s["seed"] for group in info["specs"].values() for s in group]
    if len(set(ids))!=len(ids) or (data/"test").exists():
        raise ValueError("split overlap or reserved split touched")
    storage = {}
    report = []
    for split in ("train","validation"):
        states = {}
        counts = Counter()
        for spec in info["specs"][split]:
            key = f"{split}/{spec['seed']}.json"
            blob = (data/key).read_bytes()
            if sha256(blob).hexdigest()!=index["files"][key]:
                raise ValueError(key)
            for t in json.loads(blob)["steps"]:
                counts["decisions"]+=1
                counts[t["method"]]+=1
                counts["capped"]+=t["feasible"]>len(t["pool"])
                if t["costs"]:
                    counts["candidates"]+=len(t["pool"])
                    counts["over_two"]+=len(t["pool"])>2
                    counts["rule_can_improve"]+=min(t["costs"][:2])>min(t["costs"])
                    states[spec["seed"],t["id"]]=t
        storage[split] = states
        report.append(dict(split=split,instances=len(info["specs"][split]),states=len(states),
                           **{k:counts[k] for k in ("decisions","candidates","over_two",
                           "rule_can_improve","capped","rule","lookahead","explore")}))
    save(out,"data.csv",report)
    return info,storage["validation"]


def verify_ranking(folder, sample, epoch):
    rows = lines(folder/f"validation_{epoch}.jsonl")
    if {(r["seed"],r["step"]) for r in rows} != set(sample) or len(rows)!=len(sample):
        raise ValueError("inconsistent validation states")
    gaps,base = [],[]
    for row in rows:
        record = sample[row["seed"],row["step"]]
        costs = record["costs"]
        if row["actions"]!=record["pool"]:
            raise ValueError("candidate identity mismatch")
        best = min(costs)
        ranks = sorted(range(len(costs)),key=lambda i:-row["scores"][i])
        gaps.append(min(costs[i] for i in ranks[:2])-best)
        base.append(min(costs[:2])-best)
    return mean(gaps),mean(base)


def interval(delta):
    rng = Random(301)
    boots = sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(5000))
    return boots[125],boots[4874]


def comparisons(out, values):
    rows, pairs = [],[]
    for name, by_seed in values.items():
        reference = "rule_k2" if name.endswith("k2") else "rule_k1"
        baseline = values[reference][0]
        seeds = sorted(by_seed)
        mean_by_case = {i:mean(by_seed[s][i] for s in seeds) for i in baseline}
        delta = [baseline[i]-mean_by_case[i] for i in baseline]
        for i in baseline:
            pairs.append(dict(method=name,instance=i,flow=mean_by_case[i],
                              reference=reference,reference_flow=baseline[i],gain=baseline[i]-mean_by_case[i]))
        low, high = interval(delta)
        rows.append(dict(method=name,seeds=len(seeds),instances=len(baseline),
                         mean_flow=mean(mean_by_case.values()),
                         seed_sd=stdev(mean(v.values()) for v in by_seed.values()) if len(seeds)>1 else "",
                         reference=reference,gain_pct=100*mean(delta)/mean(baseline.values()),
                         wins=sum(x>1e-8 for x in delta),ties=sum(abs(x)<=1e-8 for x in delta),
                         losses=sum(x< -1e-8 for x in delta),
                         gain_low=low,gain_high=high))
    save(out,"summary.csv",rows)
    save(out,"paired.csv",pairs)
    for r in rows:
        print(r["method"],r["seeds"],round(r["mean_flow"],4),round(r["gain_pct"],3))
    controls = []
    for name,ref in (("ppo_init","ppo_scratch"),("dyna","ddqn"),("dyna","ddqn_extra")):
        shared = sorted(set(values[name]) & set(values[ref]))
        if shared:
            delta = [mean(values[ref][s][i]-values[name][s][i] for s in shared)
                     for i in values["rule_k1"][0]]
            low,high = interval(delta)
            controls.append(dict(method=name,reference=ref,seeds=len(shared),gain=mean(delta),
                                 gain_low=low,gain_high=high))
    save(out,"rl_controls.csv",controls)


def run(root, out, partial):
    out.mkdir(parents=True,exist_ok=True)
    info, sample = audit_data(root,out)
    cases = {s["seed"] for s in info["specs"]["validation"]}
    train_ids = {s["seed"] for s in info["specs"]["train"]}
    values = defaultdict(dict)
    fits, budget, per_seed, progress, hashes = [],[],[],[],[]
    def record(path, name, seed):
        episodes = lines(path)
        if len(episodes)!=len(cases) or {r["seed"] for r in episodes} != cases:
            raise ValueError(path)
        for episode in episodes:
            verify_episode(episode)
        flow = {r["seed"]:r["flow"] for r in episodes}
        values[name][seed] = flow
        per_seed.append(dict(method=name,seed=seed,mean_flow=mean(flow.values()),**{
            f"flow_{n}":mean(r["flow"] for r in episodes if r["n"]==n)
            for n in sorted({r["n"] for r in episodes})}))
        return mean(flow.values())
    for k in (1,2):
        record(root/"online"/f"rule_k{k}.jsonl",f"rule_k{k}",0)
    cfg = json.loads(next(root.glob("l0_*/run.json")).read_text())["config"]
    data_sha = sha256((root/"data/index.json").read_bytes()).hexdigest()

    def verify_config(folder, seed, branch):
        run = json.loads((folder/"run.json").read_text())
        saved = run["config"]
        if (run["seed"]!=seed or run["index_sha"]!=data_sha
                or saved.get("algorithm","l0")!=branch
                or any(saved[k]!=v for k,v in cfg.items())):
            raise ValueError(f"configuration, seed or data mismatch: {folder}")

    schedule = {}
    for seed in cfg["seeds"]:
        l0 = root/f"l0_{seed}"
        verify_config(l0,seed,"l0")
        curve = ordered(lines(l0/"curve.jsonl"),"epoch")
        if not (l0/"SUCCESS").exists() or len(curve)!=cfg["supervised"]["epochs"]:
            raise ValueError(f"incomplete L0 training: {seed}")
        best = min(curve,key=lambda r:r["validation"]["regret2"])
        actual,base = verify_ranking(l0,sample,best["epoch"])
        if abs(actual-best["validation"]["regret2"])>1e-5:
            raise ValueError("logged validation regret mismatch")
        fits.append(dict(seed=seed,epoch=best["epoch"],regret2=actual,rule2=base,
                         recall2=best["validation"]["recall2"],seconds=sum(r["training_seconds"] for r in curve)))
        for k in (1,2):
            record(root/"online"/f"l0_{seed}_k{k}.jsonl",f"l0_k{k}",seed)
        for branch in BRANCHES:
            folder = root/f"{branch}_{seed}"
            if partial and not (folder/"SUCCESS").exists():
                continue
            if not (folder/"SUCCESS").exists():
                raise ValueError(f"missing {folder}")
            verify_config(folder,seed,branch)
            curve = ordered(lines(folder/"curve.jsonl"),"round")
            if len(curve)!=cfg["rl"]["rounds"]:
                raise ValueError("incomplete RL training")
            total = imagined = 0
            for r in curve:
                records = json.loads((folder/f"train_{r['round']}.json").read_text())
                specs = [ep["spec"] for ep in records]
                if len(specs)!=cfg["rl"]["parallel"] or specs!=schedule.setdefault(r["round"],specs):
                    raise ValueError("mismatched training instances")
                for ep in records:
                    if ep["spec"]["seed"] not in train_ids:
                        raise ValueError("split leakage")
                    verify_episode(ep,"raw_reward")
                    total += len(ep["steps"])
                    imagined += sum(step["simulated"] is not None for step in ep["steps"])
                if (total,imagined)!=(r["total"],r["model_total"]):
                    raise ValueError("wrong interaction count")
                if "validation" in r:
                    progress.append(dict(method=branch,seed=seed,round=r["round"],
                                         interactions=total,flow=r["validation"]["flow"]))
            last = curve[-1]
            flow = record(folder/f"validation_{last['round']}.jsonl",branch,seed)
            if not isclose(flow,last["validation"]["flow"]):
                raise ValueError("logged RL flow mismatch")
            budget.append(dict(method=branch,seed=seed,interactions=total,simulated=imagined,
                               updates=last["updates_total"],simulated_samples=sum(r.get("synthetic_samples",0) for r in curve),
                               collection_s=sum(r["collect_seconds"] for r in curve),
                               model_s=sum(r["sim_seconds"] for r in curve),
                               training_s=sum(r["update_seconds"] for r in curve),
                               validation_s=sum(r.get("validation",{}).get("seconds",0) for r in curve),
                               entropy=last.get("entropy",""),kl=last.get("kl",""),
                               q=last.get("q_mean",""),max_backup_gap=last.get("max_backup_gap","")))
    divergence(root,out,cfg["seeds"])
    save(out,"ranking.csv",fits)
    save(out,"rl_budget.csv",budget)
    save(out,"by_seed.csv",per_seed)
    save(out,"rl_progress.csv",progress)
    comparisons(out,values)
    for row in per_seed:
        if row["method"] in ("rule_k1","rule_k2","l0_k2"):
            continue
        name = "l0" if row["method"]=="l0_k1" else row["method"]
        for kind in ("best.pt","last.pt"):
            checkpoint = root/f"{name}_{row['seed']}"/kind
            hashes.append(f"{sha256(checkpoint.read_bytes()).hexdigest()}  {checkpoint.relative_to(root)}")
    (out/"checkpoints.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--partial",action="store_true")
    args = parser.parse_args()
    run(args.root,args.root/("interim" if args.partial else "report"),args.partial)
