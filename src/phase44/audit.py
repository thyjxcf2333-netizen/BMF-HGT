"""Unmodified P1 large-order replay. No model, no private data in the policy."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter
from src.env import Simulator, synthetic, shortest
from src.env.audit import audit
from src.env.__main__ import git

def replay(path):
    scene = synthetic(1001,12,441001,load=36)
    sim = Simulator(scene)
    obs = sim.observe()
    start = perf_counter()
    actions = []
    while not sim.done:
        a = shortest(obs)
        assert obs.action_mask([a,(-1,0,0)]) == (True,False)
        obs,rew,_ = sim.step(a)
        actions.append([*a,obs.time,rew])
    audit(sim)
    assert len(actions)==2002 and sum(x[-1] for x in actions)==sim.total_reward
    assert len(sim.flow_times)==1001
    raw = json.dumps([actions,[asdict(t) for t in obs.tasks]],separators=(',',':')).encode()
    path.write_bytes(raw)
    return dict(flow=sim.mean_flow,arrivals=len({o.arrival for o in scene.orders}),
                decisions=len(actions),tasks=len(obs.tasks),duration_s=perf_counter()-start,
                waiting_cpu=sum(t.kind=='C' and t.start>t.uploaded for t in obs.tasks),
                waiting_machine=sum(t.kind=='M' and t.start>t.ready for t in obs.tasks),
                waiting_agv=sum(t.kind=='L' and t.start>t.ready for t in obs.tasks),
                sha256=sha256(raw).hexdigest())

if __name__=='__main__':
    out=Path('runs/phase44/441')
    out.mkdir(exist_ok=True,parents=True)
    results=[replay(out/f'trace_{i}.json') for i in (1,2)]
    assert results[0]['sha256']==results[1]['sha256']
    raw=json.dumps(dict(base=git('rev-parse','HEAD'),python=platform.python_version(),
                        script_sha=sha256(Path(__file__).read_bytes()).hexdigest(),results=results),indent=2)
    (out/'audit.json').write_text(raw+'\n')
    print(raw)
