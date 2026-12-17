"""Checks on completed episodes. Never provide this module with policy responsibilities."""
from collections import defaultdict


def audit(env):
    if not env.done:
        raise AssertionError("unfinished simulation")
    obs = env.observe()
    rows = {(r.order, r.task):r for r in obs.tasks}
    flows = env.flow_times
    intervals = defaultdict(list)
    if len(rows) != sum(len(o.tasks) for o in obs.orders):
        raise AssertionError("missing tasks")
    for o in obs.orders:
        for i,t in enumerate(o.tasks):
            r = rows[o.id,i]
            release = max([o.arrival]+[rows[o.id,p].done for p in t.parents])
            up,_,down = obs.plant.timing(t, r.resource)
            if not (r.ready == release <= r.assigned and
                    r.assigned+up == r.uploaded <= r.start < r.end and r.end+down == r.done):
                raise AssertionError(f"invalid timing {r}")
            if t.kind == "C" and r.resource not in obs.plant.nodes(o,t):
                raise AssertionError(f"illegal placement {r}")
            if t.kind == "M" and r.resource != o.station:
                raise AssertionError(f"invalid station {r}")
            if t.kind == "L" and not 0 <= r.resource < obs.plant.agvs:
                raise AssertionError(f"invalid AGV {r}")
            intervals[t.kind,r.resource].append((r.start,r.end))
        finish = max(rows[o.id,p].done for p in range(len(o.tasks)))
        if flows[o.id] != finish-o.arrival:
            raise AssertionError("incorrect order completion")
    for key, spans in intervals.items():
        spans.sort()
        if any(a[1] > b[0] for a,b in zip(spans,spans[1:])):
            raise AssertionError(f"overlap on {key}")
    if env.total_reward != -sum(flows.values()):
        raise AssertionError("reward integral differs from total flow")
