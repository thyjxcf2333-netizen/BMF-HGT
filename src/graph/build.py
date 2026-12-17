from collections import defaultdict
from dataclasses import dataclass, fields, replace
from numbers import Integral

import torch
from torch import Tensor

from src.env import Action, Observation

KINDS = {"C": 0, "M": 1, "L": 2}
NODE_DIM, EDGE_DIM, ACTION_DIM = 16, 8, 10
# 9 precedence types, 3 compatibility types, 3 occupancy types, then their inverses.
DIRECTIONS = 15
RELATIONS = DIRECTIONS * 2


@dataclass(frozen=True)
class Graph:
    x: Tensor
    types: Tensor
    edges: Tensor             # [2, E], source then target
    rel: Tensor
    attributes: Tensor
    actions: tuple[Action, ...]
    endpoints: Tensor         # [A, 2], task then CPU
    features: Tensor
    mask: Tensor

    def to(self, device):
        return replace(self, **{f.name: getattr(self, f.name).to(device)
                                for f in fields(self) if f.name != "actions"})


def shortlist(obs, limit=8):
    """Deterministic starting pool; keep P1's shortest nominal action."""
    if limit < 1:
        raise ValueError("candidate limit must be positive")
    orders = {o.id: o for o in obs.orders}

    def key(a):
        task = orders[a.order].tasks[a.task]
        return sum(obs.plant.timing(task, a.node)), a

    return tuple(sorted(obs.actions(), key=key)[:limit])


def _resources(obs, tasks):
    """Nominal remaining busy time and pending CPU uploads, all relative to now."""
    busy, pending, demand = {}, defaultdict(list), defaultdict(int)
    for r in obs.tasks:
        if r.assigned is None or r.end is not None:
            continue
        key = (r.kind, r.resource)
        up, work, _ = obs.plant.timing(tasks[r.order, r.task], r.resource)
        if r.start is not None:
            busy[key] = max(1, r.start + work - obs.time)
        elif r.kind == "C":
            pending[key].append((r.assigned + up - obs.time, r.order, r.task, work))
    for queue in pending.values():
        queue.sort()
    for r in obs.tasks:
        if r.ready is not None and r.assigned is None:
            demand[r.kind] += 1
    return busy, pending, demand


def build(obs: Observation, actions=None):
    """No simulator, arrival generator, private duration table or training label is read."""
    plant, now = obs.plant, obs.time
    orders = {o.id: o for o in obs.orders}
    tasks = {(o.id, i): t for o in obs.orders for i,t in enumerate(o.tasks)}
    records = {(r.order, r.task): r for r in obs.tasks}
    busy, pending, demand = _resources(obs, tasks)
    cpus = plant.local + plant.edge
    resources = {"C": len(cpus), "M": len(plant.local), "L": plant.agvs}
    resource_id, task_id = {}, {}
    x, types, links, attrs, relations = [], [], [], [], []

    def edge(src, dst, relation, features):
        links.append((src, dst))
        relations.append(relation)
        attrs.append(features)

    for kind, count in resources.items():
        for k in range(count):
            key = kind,k
            resource_id[key] = len(x)
            types.append(3 + KINDS[kind])
            cpu = cpus[k] if kind == "C" else None
            remote = cpu is not None and k >= len(plant.local)
            queue = pending[key]
            x.append([cpu.speed/10 if cpu else 1, cpu.setup/10 if cpu else 0,
                      cpu.up_rate/20 if remote else 0, cpu.down_rate/20 if remote else 0,
                      cpu.latency/10 if remote else 0, remote, key in busy,
                      busy.get(key, 0)/10, len(queue)/10, sum(v[3] for v in queue)/10,
                      sum(v[0] > 0 for v in queue)/10, demand[kind]/10, 0, 0, 0, 0])

    def compatible(o,t):
        if t.kind == "C":
            return tuple(plant.nodes(o,t))
        return (o.station,) if t.kind == "M" else range(plant.agvs)

    def delay(j, i, k, up):
        clock = busy.get(("C",k), 0)
        for eta, order, stage, service in pending["C",k]:
            if (eta,order,stage) >= (up,j,i):
                break
            clock = max(clock,eta) + service
        return max(0,clock-up)

    children = defaultdict(list)
    finish, tail, nominal, blocked = {}, {}, {}, {}
    for o in obs.orders:
        j = o.id
        for i,t in enumerate(o.tasks):
            key = j,i
            r = records[key]
            for p in t.parents:
                children[j,p].append(i)
            parents = [finish[j,p] for p in t.parents]
            release = max(parents, default=0)
            nodes = compatible(o,t)
            kind = KINDS[t.kind]
            blocked[key] = min(busy.get((t.kind,k), 0) for k in nodes)
            nominal[key] = min(sum(plant.timing(t,k)) for k in nodes)
            if r.done is not None:
                finish[key] = 0
            elif r.assigned is not None:
                up, work, down = plant.timing(t,r.resource)
                if r.end is not None:
                    finish[key] = max(0,r.end+down-now)
                elif r.start is not None:
                    finish[key] = busy[t.kind,r.resource]+down
                else:
                    eta = r.assigned+up-now
                    finish[key] = eta+delay(j,i,r.resource,eta)+work+down
            else:
                finish[key] = max(release,blocked[key])+nominal[key]
            task_id[key] = len(x)
            types.append(kind)
            x.append([t.work/10, i/max(1,len(o.tasks)-1), (now-o.arrival)/30,
                      r.ready is not None, r.assigned is not None, r.uploaded is not None,
                      r.start is not None, r.end is not None, r.done is not None,
                      (now-r.ready)/10 if r.ready is not None else 0, finish[key]/10,
                      release/10, sum(records[j,p].done is not None for p in t.parents)
                      / max(1,len(t.parents)), t.upload/20, t.download/20, t.local_only])
            for p in t.parents:
                src = j,p
                edge(task_id[src], task_id[key], KINDS[tasks[src].kind]*3+kind,
                     [0,0,0,blocked[key]/10,(release-finish[src])/10,
                      records[src].done is not None,release/10,0])
            for k in nodes:
                up, work, down = plant.timing(t,k)
                occupied = r.resource == k and r.start is not None and r.end is None
                z = [up/10,work/10,down/10,busy.get((t.kind,k),0)/10,
                     (release-busy.get((t.kind,k),0))/10, occupied,
                     len(pending[t.kind,k])/10, r.resource == k]
                edge(task_id[key], resource_id[t.kind,k], 9+kind, z)
                if occupied:
                    edge(task_id[key], resource_id[t.kind,k], 12+kind, z)
        for i in reversed(range(len(o.tasks))):
            tail[j,i] = max((nominal[j,c]+tail[j,c] for c in children[j,i]), default=0)

    legal = set(obs.actions())
    actions = tuple(sorted(legal) if actions is None else (Action(*a) for a in actions))
    if any(isinstance(v,bool) or not isinstance(v,Integral) for a in actions for v in a):
        raise ValueError("actions must contain integer IDs")
    if len(set(actions)) != len(actions):
        raise ValueError("duplicate candidate")
    endpoints, features, mask = [], [], []
    for a in actions:
        mask.append(a in legal)
        if a not in legal:
            endpoints.append((0,0))
            features.append([0]*ACTION_DIM)
            continue
        j,i,k = a
        task = tasks[j,i]
        up,work,down = plant.timing(task,k)
        wait = delay(j,i,k,up)
        cost = up+work+down+wait
        local = orders[j].station
        base = sum(plant.timing(task,local)) + busy.get(("C",local),0)
        # Local launch gain vs. the nominal local execution, holding other
        # prerequisites fixed. Take the largest immediate successor gain.
        barriers = [max([blocked[j,c]] + [finish[j,p] for p in tasks[j,c].parents if p != i])
                    for c in children[j,i]]
        gain = max((min(max(0,base-cost),max(0,base-b)) for b in barriers), default=0)
        endpoints.append((task_id[j,i],resource_id["C",k]))
        features.append([up/10,work/10,down/10,wait/10,gain/10,tail[j,i]/10,
                         (base-cost)/10,(now-orders[j].arrival)/30,
                         k >= len(plant.local),len(pending["C",k])/10])

    edges = torch.tensor(links,dtype=torch.long).reshape(-1,2).T
    rel = torch.tensor(relations,dtype=torch.long)
    z = torch.tensor(attrs,dtype=torch.float32).reshape(-1,EDGE_DIM)
    return Graph(torch.tensor(x,dtype=torch.float32), torch.tensor(types,dtype=torch.long),
                 torch.cat([edges,edges.flip(0)],1), torch.cat([rel,rel+DIRECTIONS]),
                 torch.cat([z,z]), actions,
                 torch.tensor(endpoints,dtype=torch.long).reshape(-1,2),
                 torch.tensor(features,dtype=torch.float32).reshape(-1,ACTION_DIM),
                 torch.tensor(mask,dtype=torch.bool))
