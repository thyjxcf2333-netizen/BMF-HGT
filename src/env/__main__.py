"""Run P1 validation scenarios with identical exogenous inputs for every policy."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from . import Simulator, Trace, shortest, synthetic
from .audit import audit


def local_first(obs):
    return min(obs.actions(), key=lambda a: (a.node >= len(obs.plant.local), a))


POLICIES = {"local_first": local_first, "shortest": shortest}
ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_episode(scenario, policy, trace, decisions):
    env = Simulator(scenario)
    obs = env.observe()
    count = reward = 0
    while not env.done:
        action = policy(obs)
        now = obs.time
        obs, delta, done = env.step(action)
        decisions.writerow([count, now, *action, obs.time, delta, done])
        reward += delta
        count += 1
    audit(env)
    if reward != env.total_reward or count != 2*len(obs.orders):
        raise AssertionError("synthetic episode failed accounting")
    orders = {o.id:o for o in obs.orders}
    for row in obs.tasks:
        o = orders[row.order]
        trace.writerow([o.arrival, o.station, *asdict(row).values()])
    compute = [r for r in obs.tasks if r.kind == "C"]
    machines = [r for r in obs.tasks if r.kind == "M"]
    return dict(tasks=len(obs.tasks), decisions=count, mean_flow=env.mean_flow,
                reward=reward, last_completion=env.time,
                mean_response=mean(r.done-r.ready for r in compute),
                mean_machine_wait=mean(r.start-r.ready for r in machines),
                mean_cpu_queue=mean(r.start-r.uploaded for r in compute),
                offloaded=sum(r.resource >= len(env.plant.local) for r in compute))


def run(config, out):
    out.mkdir(parents=True, exist_ok=False)
    meta = {"scenario_version":"P1-synthetic-v1","config":config,
            "started_utc":datetime.now(timezone.utc).isoformat(),
            "python":platform.python_version(), "os":platform.platform(),
            "git_commit":git("rev-parse","HEAD"), "status":git("status","--porcelain"),
            "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(Path(__file__).parent.glob("*.py"))}}
    (out/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
    writer = None
    with (out/"summary.csv").open("w",newline="") as summary:
        for n,w in config["scales"]:
            for load in config["loads"]:
                for seed in config["seeds"]:
                    scenario = synthetic(n,w,seed,load=load,**config["parameters"])
                    folder = out/f"n{n}_w{w}_load{load}_s{seed}"
                    folder.mkdir()
                    raw = json.dumps(asdict(scenario),sort_keys=True).encode()
                    (folder/"private_scenario.json").write_bytes(raw)
                    for name in config["policies"]:
                        row = dict(orders=n,stations=w,load=load,seed=seed,policy=name,
                                   scenario_sha256=hashlib.sha256(raw).hexdigest())
                        with (folder/f"{name}_tasks.csv").open("w",newline="") as f, \
                             (folder/f"{name}_actions.csv").open("w",newline="") as g:
                            trace, decisions = csv.writer(f), csv.writer(g)
                            trace.writerow(["arrival","station",*[x.name for x in fields(Trace)]])
                            decisions.writerow(["step","time","order","task","node","next_time","reward","done"])
                            row.update(run_episode(scenario,POLICIES[name],trace,decisions))
                        if writer is None:
                            writer = csv.DictWriter(summary,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        summary.flush()
                print(f"{n} orders, load {load} passed",flush=True)
    (out/"SUCCESS").write_text("All trajectory checks passed.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/p1.json")
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/datetime.now().strftime("p1_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    print(args.out)
    run(json.loads(args.config.read_text()),args.out)
