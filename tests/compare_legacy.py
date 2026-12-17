"""Independent Numba trajectory check. Run with the historical environment."""
import csv
from pathlib import Path
import sys

from src.env import Simulator, legacy
from src.env.audit import audit


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(next(root.glob("BMF*/BMF*V2.1/legacy"))))
    from probe4351 import config, args, simulate
    out = csv.writer(sys.stdout)
    out.writerow(["orders","stations","load_id","seed","actions","matched_tasks"])
    for n,w in ((10,4),(30,8),(60,16),(120,32)):
        for load in range(3):
            seed = 42+n+load
            ref = config(n,w,load,seed)
            start,end,res,_,actions,_ = simulate(*args(ref))
            env = Simulator(legacy(ref))
            for j,p,z,_,time,_ in actions:
                if time != env.time:
                    raise AssertionError((time, env.time))
                env.step((j,p,z))
            audit(env)
            for r in env.observe().tasks:
                idx = r.order,r.task
                if (r.start,r.done,r.resource) != (start[idx],end[idx],res[idx]):
                    raise AssertionError((idx,r))
            out.writerow([n,w,load,seed,len(actions),len(env.observe().tasks)])


if __name__ == "__main__":
    main()
