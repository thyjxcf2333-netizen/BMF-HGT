"""Non-preemptive event simulation and observable-only planning."""
from dataclasses import dataclass, replace
from heapq import heappush, heappop
from numbers import Integral
from typing import NamedTuple

from .model import Order, Plant, Scenario


class Action(NamedTuple):
    order: int
    task: int
    node: int


@dataclass(frozen=True)
class Trace:
    order: int
    task: int
    kind: str
    ready: int | None = None
    assigned: int | None = None
    resource: int | None = None
    uploaded: int | None = None
    start: int | None = None
    end: int | None = None
    done: int | None = None


@dataclass(frozen=True)
class Observation:
    time: int
    plant: Plant
    orders: tuple[Order, ...]
    tasks: tuple[Trace, ...]

    def action_mask(self, candidates):
        legal = set(self.actions())
        return tuple(a in legal for a in candidates)

    def actions(self):
        busy = {r.resource for r in self.tasks if r.kind == "C" and r.start is not None and r.end is None}
        orders = {o.id: o for o in self.orders}
        for r in self.tasks:
            if r.kind == "C" and r.ready is not None and r.assigned is None:
                order = orders[r.order]
                for node in self.plant.nodes(order, order.tasks[r.task]):
                    if node not in busy:
                        yield Action(r.order, r.task, node)


def shortest(obs):
    """Prefer shortest predicted response, break ties by action ID."""
    orders = {o.id: o for o in obs.orders}
    def key(a):
        task = orders[a.order].tasks[a.task]
        return sum(obs.plant.timing(task, a.node)), a
    return min(obs.actions(), key=key)


class Simulator:
    def __init__(self, scenario: Scenario):
        self._initialize(scenario)
        for o in scenario.orders:
            heappush(self._events, (o.arrival, "arrival", o.id, -1))
        self._advance()

    def _initialize(self, scenario):
        self.plant = scenario.plant
        self.time = 0
        self._future = {o.id:o for o in scenario.orders}
        self._orders = {}
        self._records = {}
        self._active = set()
        self._scale = {o.id:row for o,row in zip(scenario.orders, scenario.scale)}
        self._events = []
        self._busy = set()
        self._agv_free = [0]*self.plant.agvs
        self._completed = {}
        self.total_reward = 0
        self._last_reward = 0

    def observe(self):
        return Observation(self.time, self.plant,
                           tuple(self._orders[j] for j in sorted(self._orders)),
                           tuple(self._records[k] for k in sorted(self._records)))

    def feasible_actions(self, snapshot=None):
        return tuple((snapshot or self.observe()).actions())

    @property
    def done(self):
        return not self._future and not self._active

    @property
    def flow_times(self):
        return {j:t-self._orders[j].arrival for j,t in self._completed.items()}

    @property
    def mean_flow(self):
        if not self.done:
            raise RuntimeError("unfinished episode")
        return sum(self.flow_times.values())/len(self._orders)

    def _timing(self, r):
        return self.plant.timing(self._orders[r.order].tasks[r.task], r.resource)

    def _duration(self, r):
        nominal = self._timing(r)[1]
        scale = self._scale[r.order][r.task] if r.order in self._scale else 1000
        return max(1, (nominal*scale + 500)//1000)

    def _start(self, r):
        key = (r.order, r.task)
        if (r.kind, r.resource) in self._busy:
            raise RuntimeError("resource collision")
        self._busy.add((r.kind, r.resource))
        self._records[key] = replace(r, start=self.time)
        heappush(self._events, (self.time+self._duration(r), "end", *key))

    def _event(self, event, j, p):
        if event == "arrival":
            order = self._orders[j] = self._future.pop(j)
            self._active.add(j)
            for i,t in enumerate(order.tasks):
                self._records[j,i] = Trace(j, i, t.kind)
            return
        r = self._records[j,p]
        if event == "uploaded":
            self._records[j,p] = replace(r, uploaded=self.time)
            return
        if event == "end":
            self._busy.remove((r.kind, r.resource))
            if r.kind == "L":
                self._agv_free[r.resource] = self.time
            r = self._records[j,p] = replace(r, end=self.time)
            down = self._timing(r)[2]
            if down:
                heappush(self._events, (self.time+down, "done", j, p))
                return
        self._records[j,p] = replace(r, done=self.time)

    def _dispatch(self):
        """After all simultaneous events, release jobs then apply fixed resource queues."""
        queue = []
        for j in tuple(self._active):
            tasks = self._orders[j].tasks
            if all(self._records[j,i].done is not None for i in range(len(tasks))):
                self._active.remove(j)
                self._completed[j] = self.time
                continue
            for p,t in enumerate(tasks):
                r = self._records[j,p]
                if r.ready is None and all(self._records[j,i].done is not None for i in t.parents):
                    r = self._records[j,p] = replace(r, ready=self.time)
                if r.ready is None or r.start is not None:
                    continue
                if r.kind == "C":
                    if r.uploaded is not None:
                        queue.append((r.uploaded, j, p))
                else:
                    priority = self._records[j,0].done if self.plant.mode == "legacy" else r.ready
                    queue.append((priority, j, p))
        for _,j,p in sorted(queue):
            r = self._records[j,p]
            if r.kind == "C":
                node = r.resource
            elif r.kind == "M":
                node = self._orders[j].station
            else:
                free = (i for i in range(len(self._agv_free)) if ("L",i) not in self._busy)
                node = min(free, key=lambda i:(self._agv_free[i],i), default=None)
            if node is None or (r.kind,node) in self._busy:
                continue
            if r.kind != "C":
                r = replace(r, assigned=self.time, resource=node, uploaded=self.time)
            self._start(r)

    def _can_act(self):
        for j in self._active:
            o = self._orders[j]
            for i,t in enumerate(o.tasks):
                r = self._records[j,i]
                if (t.kind == "C" and r.ready is not None and r.assigned is None
                        and any(("C",k) not in self._busy for k in self.plant.nodes(o,t))):
                    return True
        return False

    def _advance(self):
        while not self.done and not self._can_act():
            if not self._events:
                raise RuntimeError("deadlock: no eligible action or future event")
            now = self._events[0][0]
            self.total_reward -= (now-self.time)*len(self._active)
            self.time = now
            while self._events and self._events[0][0] == now:
                _, event, j, p = heappop(self._events)
                self._event(event, j, p)
            self._dispatch()

    def step(self, action):
        if self.done:
            raise RuntimeError("episode already complete")
        raw = Action(*action)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in raw):
            raise ValueError("expected integer action IDs")
        a = Action(*map(int, raw))
        if a not in self.feasible_actions():
            raise ValueError(f"infeasible action {a}")
        j,p,node = a
        r = replace(self._records[j,p], assigned=self.time, resource=node)
        up = self._timing(r)[0]
        if up:
            self._records[j,p] = r
            heappush(self._events, (self.time+up, "uploaded", j, p))
        else:
            self._start(replace(r, uploaded=self.time))
        self._advance()
        reward = self.total_reward-self._last_reward
        self._last_reward = self.total_reward
        return self.observe(), reward, self.done

    @classmethod
    def predict(cls, obs: Observation, scale=()):
        """Rebuild a planning branch without access to any episode-private data.

        By default use nominal durations. Caller-provided scenario multipliers
        must be predictions for visible orders, shared across candidate actions.
        """
        scenario = Scenario(obs.plant, obs.orders, scale)
        sim = cls.__new__(cls)
        sim._initialize(scenario)
        sim.time = obs.time
        sim._orders = sim._future
        sim._future = {}
        sim._records = {(r.order,r.task):r for r in obs.tasks}
        for o in obs.orders:
            ends = [sim._records[o.id,p].done for p in range(len(o.tasks))]
            if None in ends:
                sim._active.add(o.id)
            else:
                sim._completed[o.id] = max(ends)
        sim.total_reward = -sum(sim._completed.get(o.id,obs.time)-o.arrival for o in obs.orders)
        sim._last_reward = sim.total_reward
        for r in obs.tasks:
            if r.kind == "L" and r.end is not None:
                sim._agv_free[r.resource] = max(sim._agv_free[r.resource], r.end)
            if r.assigned is None or r.done is not None:
                continue
            up,_,down = sim._timing(r)
            if r.uploaded is None:
                at, event = r.assigned+up, "uploaded"
            elif r.start is None:
                continue  # already queued behind a running task
            elif r.end is None:
                sim._busy.add((r.kind,r.resource))
                at, event = max(obs.time+1, r.start+sim._duration(r)), "end"
            else:
                at, event = r.end+down, "done"
            heappush(sim._events, (at, event, r.order, r.task))
        return sim


def rollout(snapshot, action, policy=shortest, scale=()):
    branch = Simulator.predict(snapshot, scale)
    obs, _, done = branch.step(action)
    while not done:
        obs, _, done = branch.step(policy(obs))
    return branch.mean_flow, obs.tasks
