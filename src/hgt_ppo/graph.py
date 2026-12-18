"""Five observable P1 node types. Edge IDs use the P2 attention layout, not its learned weights."""
from collections import defaultdict
from enum import IntEnum
from itertools import combinations

import torch

from src.env import Action, Observation
from src.graph.build import ACTION_DIM, DIRECTIONS, EDGE_DIM, NODE_DIM, Graph


class Node(IntEnum):
    ORDER, TASK, CPU, MACHINE, AGV = range(5)


class Rel(IntEnum):
    CONTAINS, PRECEDES, MATCH, PLACED, COMPETES = range(5)
    AT_STATION, MACHINED, TO_MACHINE, FROM_MACHINE = range(5, 9)
    AGV_POOL, DISPATCHED, TO_TRANSPORT, FROM_TRANSPORT = range(9, 13)
    LEGAL = 13


VARIANTS = ('full', 'no_m', 'no_l')
EDGE_CUTS = {
    'cut_m': (Rel.AT_STATION, Rel.MACHINED, Rel.TO_MACHINE, Rel.FROM_MACHINE),
    'cut_l': (Rel.AGV_POOL, Rel.DISPATCHED, Rel.TO_TRANSPORT, Rel.FROM_TRANSPORT),
}
SUPPORTED = VARIANTS + tuple(EDGE_CUTS)


def build(obs: Observation, variant='full'):
    """Rebuild at each decision. Never consult a Scenario or a private event queue."""
    plant, now = obs.plant, obs.time
    if variant not in SUPPORTED or plant.mode != 'formal':
        raise ValueError('expected a P1 formal observation and known variant')
    trace = {(r.order, r.task): r for r in obs.tasks}
    cpus = plant.local + plant.edge
    legal = set(obs.actions())
    if not legal:
        raise ValueError('not a decision epoch')
    x, types, links, relations, attrs = [], [], [], [], []

    def add(kind, *features):
        types.append(int(kind))
        x.append([*features] + [0.] * (NODE_DIM - len(features)))
        return len(x) - 1

    # Removing both directions here leaves every node, its observations and
    # the critic's pooling denominator unchanged in the relation-only trial.
    removed = EDGE_CUTS.get(variant, ())

    def connect(i, j, relation, *features):
        if relation in removed:
            return
        links.extend(((i, j), (j, i)))
        relations.extend((int(relation), relation + DIRECTIONS))
        attrs.extend([[*features] + [0.] * (EDGE_DIM - len(features))] * 2)

    # Unstarted uploads are pending work, never a substitute for the P1 mask.
    busy, pending, backlog = {}, defaultdict(int), defaultdict(int)
    waiting = defaultdict(int)
    for order in obs.orders:
        for p, task in enumerate(order.tasks):
            r = trace[order.id, p]
            if r.start is not None and r.end is None:
                busy[r.kind, r.resource] = (now - r.start) / 10
            if r.kind == 'C' and r.assigned is not None and r.start is None:
                pending[r.resource] += 1
                backlog[r.resource] += plant.timing(task, r.resource)[1]
            if r.ready is not None and r.assigned is None:
                if r.kind == 'M':
                    waiting['M', order.station] += 1
                elif r.kind == 'L':
                    waiting['L', None] += 1

    cpu_ids = []
    for k, cpu in enumerate(cpus):
        remote = k >= len(plant.local)
        cpu_ids.append(add(Node.CPU, cpu.speed/10, cpu.setup/10, remote,
                           cpu.up_rate/20 if remote else 0, cpu.down_rate/20 if remote else 0,
                           cpu.latency/10 if remote else 0, ('C', k) in busy,
                           busy.get(('C', k), 0), pending[k]/5, backlog[k]/20))
    machines = [] if variant == 'no_m' else [
        add(Node.MACHINE, ('M', k) in busy, busy.get(('M', k), 0), waiting['M', k]/5)
        for k in range(len(plant.local))]
    agvs = [] if variant == 'no_l' else [
        add(Node.AGV, ('L', k) in busy, busy.get(('L', k), 0), waiting['L', None]/5)
        for k in range(plant.agvs)]

    actions, ends, inputs, competitors = [], [], [], defaultdict(list)
    for order in obs.orders:
        j = order.id
        age = (now - order.arrival)/50
        compute = [p for p, task in enumerate(order.tasks) if task.kind == 'C']
        remaining = sum(trace[j, p].done is None for p in compute)
        oid = add(Node.ORDER, age, len(compute)/5, remaining/5)
        ids = {}
        for p in compute:
            task, r = order.tasks[p], trace[j, p]
            wait = (now - r.ready)/20 if r.ready is not None and r.assigned is None else 0
            idx = ids[p] = add(Node.TASK, task.work/20, task.upload/10, task.download/10,
                               task.local_only, r.ready is not None, r.assigned is not None,
                               r.uploaded is not None, r.start is not None, r.end is not None,
                               r.done is not None, wait, age)
            connect(oid, idx, Rel.CONTAINS)
            allowed = set(plant.nodes(order, task))
            for k, cpu in enumerate(cpu_ids):
                a = Action(j, p, k)
                features = [0.] * ACTION_DIM
                if k in allowed:
                    up, duration, down = plant.timing(task, k)
                    cost = (up/10, duration/10, down/10, (up+duration+down)/10)
                    connect(idx, cpu, Rel.MATCH, *cost)
                    if r.resource == k and r.done is None:
                        connect(idx, cpu, Rel.PLACED, r.start is not None, r.end is not None)
                    if a in legal:
                        connect(idx, cpu, Rel.LEGAL, *cost)
                        competitors[k].append(idx)
                    features = [*cost, k == order.station, pending[k]/5, backlog[k]/20,
                                wait, age, remaining/5]
                actions.append(a)
                ends.append((idx, cpu))
                inputs.append(features)

        # Nearest compute predecessors through zero or more M/L operations.
        frontier = []
        for p, task in enumerate(order.tasks):
            before = set().union(*(frontier[q] for q in task.parents))
            if task.kind == 'C':
                for q in sorted(before):
                    connect(ids[q], ids[p], Rel.PRECEDES)
                frontier.append({p})
                continue
            frontier.append(before)
            r = trace[j, p]
            if task.kind == 'M' and machines:
                targets = [machines[order.station]]
                relation = Rel.AT_STATION if r.resource is None else Rel.MACHINED
                incoming, outgoing = Rel.TO_MACHINE, Rel.FROM_MACHINE
            elif task.kind == 'L' and agvs:
                # Each unassigned operation has eligibility edges, never a guessed AGV.
                targets = agvs if r.resource is None else [agvs[r.resource]]
                relation = Rel.AGV_POOL if r.resource is None else Rel.DISPATCHED
                incoming, outgoing = Rel.TO_TRANSPORT, Rel.FROM_TRANSPORT
            else:
                continue
            state = (task.work/10, r.ready is not None, r.assigned is not None,
                     r.start is not None and r.end is None, r.done is not None)
            for dst in targets:
                connect(oid, dst, relation, *state)
                for q in task.parents:
                    if q in ids:
                        connect(ids[q], dst, incoming, *state)
                for q in compute:
                    if p in order.tasks[q].parents:
                        connect(dst, ids[q], outgoing, *state)

    shared = defaultdict(int)
    for group in competitors.values():
        for pair in combinations(group, 2):
            shared[pair] += 1
    for (i, j), count in shared.items():
        # Competition is symmetric. Do not encode order ID via edge orientation.
        connect(i, j, Rel.COMPETES, count/len(cpus))
        relations[-1] = int(Rel.COMPETES)

    return Graph(torch.tensor(x, dtype=torch.float32), torch.tensor(types),
                 torch.tensor(links).T.contiguous(), torch.tensor(relations),
                 torch.tensor(attrs, dtype=torch.float32), tuple(actions),
                 torch.tensor(ends), torch.tensor(inputs, dtype=torch.float32),
                 torch.tensor([a in legal for a in actions]))
