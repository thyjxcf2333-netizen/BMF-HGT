"""Dynamic FCFS and HEFT for the P1 legal joint action set."""
from collections import defaultdict
from statistics import mean


def ranks(order, plant):
    children = defaultdict(list)
    for i, task in enumerate(order.tasks):
        for parent in task.parents:
            children[parent].append(i)
    result = {}
    for i in reversed(range(len(order.tasks))):
        task = order.tasks[i]
        if task.kind == 'C':
            duration = mean(sum(plant.timing(task, node)) for node in plant.nodes(order, task))
        else:
            duration = task.work
        result[i] = duration + max((result[j] for j in children[i]), default=0)
    return result


class Dispatch:
    def __init__(self, method):
        assert method in ('fcfs', 'heft')
        self.heft = method == 'heft'
        self.ranks = {}

    def __call__(self, obs):
        orders = {o.id:o for o in obs.orders}
        actions = list(obs.actions())
        ready = {}
        pending = defaultdict(list)
        for trace in obs.tasks:
            if trace.kind != 'C':
                continue
            if trace.assigned is None and trace.ready is not None:
                ready[trace.order, trace.task] = trace.ready
            elif trace.assigned is not None and trace.start is None:
                job = orders[trace.order].tasks[trace.task]
                up, work, _ = obs.plant.timing(job, trace.resource)
                pending[trace.resource].append((trace.assigned+up, trace.order, trace.task, work))

        def priority(key):
            j, i = key
            if self.heft and j not in self.ranks:
                self.ranks[j] = ranks(orders[j], obs.plant)
            rank = self.ranks[j][i] if self.heft else 0
            return -rank, ready[key], orders[j].arrival, j, i

        choice = min({a[:2] for a in actions}, key=priority)
        j, i = choice

        def finish(a):
            up, work, down = obs.plant.timing(orders[j].tasks[i], a.node)
            clock = obs.time
            for arrival, other, stage, length in sorted(pending[a.node]):
                if (arrival, other, stage) >= (obs.time+up, j, i):
                    break
                clock = max(arrival, clock) + length
            return max(clock, obs.time+up) + work + down, a.node
        return min((a for a in actions if a[:2] == choice), key=finish)
