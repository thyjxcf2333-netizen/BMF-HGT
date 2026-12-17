"""P1 synthetic inputs. All times, amounts and processing rates are integer ticks/units."""
from dataclasses import dataclass
from random import Random


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {value!r}")


def ceildiv(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class CPU:
    speed: int = 1
    setup: int = 0
    up_rate: int = 1
    down_rate: int = 1
    latency: int = 0  # each direction, remote only

    def __post_init__(self):
        for v in (self.speed, self.up_rate, self.down_rate):
            integer(v, 1)
        for v in (self.setup, self.latency):
            integer(v)


@dataclass(frozen=True)
class Task:
    kind: str  # C compute, M manufacturing, L logistics
    work: int
    parents: tuple[int, ...] = ()
    upload: int = 0
    download: int = 0
    local_only: bool = False
    edges: tuple[int, ...] | None = None  # edge indices starting at 0

    def __post_init__(self):
        if self.kind not in ("C", "M", "L") or type(self.local_only) is not bool:
            raise ValueError("invalid task kind or safety flag")
        integer(self.work, 1)
        integer(self.upload)
        integer(self.download)
        for seq in (self.parents, self.edges):
            if seq is not None:
                if not isinstance(seq, tuple) or len(set(seq)) != len(seq):
                    raise ValueError("indices must be unique and immutable")
                for v in seq:
                    integer(v)
        if self.kind != "C" and (self.upload or self.download or self.local_only or self.edges is not None):
            raise ValueError("only compute tasks accept transfer or placement parameters")


@dataclass(frozen=True)
class Order:
    id: int
    arrival: int
    station: int
    tasks: tuple[Task, ...]

    def __post_init__(self):
        for v in (self.id, self.arrival, self.station):
            integer(v)
        if not self.tasks or not isinstance(self.tasks, tuple):
            raise ValueError("expected nonempty tuple of tasks")
        for i, t in enumerate(self.tasks):
            if any(p >= i for p in t.parents):
                raise ValueError("DAG tasks must be in topological order")


@dataclass(frozen=True)
class Plant:
    local: tuple[CPU, ...]  # one local CPU and one machine per station
    edge: tuple[CPU, ...]
    agvs: int
    mode: str = "formal"

    def __post_init__(self):
        if not self.local or self.mode not in ("formal", "legacy"):
            raise ValueError("invalid plant or mode")
        for seq in (self.local, self.edge):
            if not isinstance(seq, tuple) or not all(isinstance(c, CPU) for c in seq):
                raise ValueError("expected tuple of CPUs")
        integer(self.agvs, 1)

    def nodes(self, order, task):
        yield order.station
        if not task.local_only:
            for i in range(len(self.edge)):
                if task.edges is None or i in task.edges:
                    yield len(self.local) + i

    def timing(self, task, node):
        """Observable nominal (upload, occupied processing, download)."""
        if task.kind != "C":
            return 0, task.work, 0
        remote = node >= len(self.local)
        cpu = self.edge[node-len(self.local)] if remote else self.local[node]
        process = cpu.setup + ceildiv(task.work, cpu.speed)
        if not remote:
            return 0, process, 0
        up = cpu.latency + ceildiv(task.upload, cpu.up_rate)
        down = cpu.latency + ceildiv(task.download, cpu.down_rate)
        if self.mode == "legacy":
            return 0, process + up + down, 0
        return up, process, down


@dataclass(frozen=True)
class Scenario:
    """Private episode input. scale is a service-time multiplier in thousandths."""
    plant: Plant
    orders: tuple[Order, ...]
    scale: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        if not isinstance(self.orders, tuple) or not self.orders or len({o.id for o in self.orders}) != len(self.orders):
            raise ValueError("expected unique order IDs")
        if not isinstance(self.scale, tuple) or (self.scale and len(self.scale) != len(self.orders)):
            raise ValueError("invalid noise table")
        for i, o in enumerate(self.orders):
            if o.station >= len(self.plant.local):
                raise ValueError("missing station")
            if self.plant.mode == "legacy" and (
                tuple(t.kind for t in o.tasks) != ("C", "M", "L", "C", "M")
                or tuple(t.parents for t in o.tasks) != ((), (0,), (0,), (1, 2), (3,))
            ):
                raise ValueError("legacy requires the five-stage route")
            for t in o.tasks:
                if t.edges and max(t.edges) >= len(self.plant.edge):
                    raise ValueError("missing edge")
            if self.scale:
                row = self.scale[i]
                if not isinstance(row, tuple) or len(row) != len(o.tasks):
                    raise ValueError("invalid noise row")
                for v in row:
                    integer(v, 1)


def route(c1, m1, travel, c2, m2, upload=0, download=0):
    return (Task("C", c1, (), upload, download), Task("M", m1, (0,)),
            Task("L", travel, (0,)), Task("C", c2, (1, 2), upload, download),
            Task("M", m2, (3,)))


def synthetic(n, stations, seed, *, load=100, jitter=150, edges=None, agvs=None,
              local_speed=3, edge_speed=8, up_rate=10, down_rate=20,
              latency=0, upload=18, download=3):
    """load=100 means one expected arrival per tick. Jitter is in thousandths."""
    for v in (n, stations, load, local_speed, edge_speed, up_rate, down_rate):
        integer(v, 1)
    for v in (seed, jitter, latency, upload, download):
        integer(v)
    if jitter >= 1000:
        raise ValueError("jitter must be below 1000")
    edges = max(1, stations//4) if edges is None else edges
    agvs = max(1, stations//4) if agvs is None else agvs
    integer(edges)
    rng, arrivals, noise = (Random(f"{seed}/{k}") for k in ("work", "arrival", "duration"))
    plant = Plant(tuple(CPU(local_speed+i%2) for i in range(stations)),
                  tuple(CPU(edge_speed+i%3, 0, up_rate, down_rate, latency) for i in range(edges)), agvs)
    orders, scale = [], []
    for j in range(n):
        tasks = route(rng.randint(15, 40), rng.randint(3, 10), rng.randint(2, 9),
                      rng.randint(15, 40), rng.randint(3, 10), upload, download)
        arrival = int(arrivals.random()*n*100/load)
        orders.append(Order(j, arrival, j % stations, tasks))
        scale.append(tuple(noise.randint(1000-jitter, 1000+jitter) for _ in tasks))
    return Scenario(plant, tuple(orders), tuple(scale))


def legacy(reference):
    """Translate probe4343.Env (optionally with probe4345 arrivals) into shared engine inputs."""
    plant = Plant(tuple(CPU(1, int(v)-1) for v in reference.local),
                  tuple(CPU(1, int(v)-1) for v in reference.edge), int(reference.agv), "legacy")
    orders = []
    for j, row in enumerate(reference.d):
        a,b,c,d,e = map(int, row)
        orders.append(Order(j, int(reference.arr[j]), int(reference.station[j]),
                            route(1+a//3, b, c, 1+d//3, e, upload=1)))
    return Scenario(plant, tuple(orders))
