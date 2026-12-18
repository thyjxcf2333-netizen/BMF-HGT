"""Only change the arrival clock and the number of C4 edge replicas."""
from collections import Counter
from dataclasses import replace
from random import Random
from src.env.__main__ import ROOT
from src.phase44.common import scene

OUT = ROOT / 'runs/hc01'
REPORT = ROOT / 'reports/concurrency'


def generate(n, seed, edges, initial, interval, pause):
    base = scene(n, 'C4', 'A', seed)
    plant = replace(base.plant, edge=base.plant.edge * (edges // 2))
    assert len(plant.edge) == edges
    rng = Random(f'concurrency/{seed}/arrival')
    positions = list(range(n))
    rng.shuffle(positions)
    orders = []
    for order, slot in zip(base.orders, positions):
        if slot < initial:
            time = int((slot + rng.random()) * 0.36)
        else:
            time = int(pause + (slot - initial + rng.random()) * interval)
        tasks = tuple(replace(task, edges=tuple(range(task.edges[0], edges, 2)))
                      if task.edges else task for task in order.tasks)
        orders.append(replace(order, arrival=time, tasks=tasks))
    return replace(base, plant=plant, orders=tuple(orders))


def concurrency(sc, flows):
    events = Counter()
    for order in sc.orders:
        events[order.arrival] += 1
        events[order.arrival + flows[order.id]] -= 1
    active = 0
    timeline = []
    for time in sorted(events):
        active += events[time]
        timeline.append((time, active))
    ticks = Counter()
    for (time, count), (end, _) in zip(timeline, timeline[1:]):
        ticks[count] += end - time
    assert active == 0 and sum(k*v for k,v in ticks.items()) == sum(flows.values())
    duration = sum(ticks.values())
    return dict(peak=max(ticks), time_mean=sum(flows.values())/duration,
                in_band=sum(v for k,v in ticks.items() if 40<=k<=60)/duration), timeline
