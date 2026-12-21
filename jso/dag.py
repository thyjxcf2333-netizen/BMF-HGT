"""Independent SI-unit MEC inputs. All task ids are global topological indices."""
from dataclasses import dataclass, asdict
from pathlib import Path
from random import Random
from math import sqrt
import json

ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

P, C, L = (read(ROOT/'configs'/f'{k}.json') for k in ('paper','pilot','lock'))


@dataclass(frozen=True)
class Task:
    ue: int
    cycles: int
    bits: int
    parents: tuple = ()  # (global predecessor index, bits)
    local: bool = False
    result: int = 0


@dataclass(frozen=True)
class Instance:
    users: int
    servers: int
    tasks: tuple
    seed: int = -1

    def __post_init__(self):
        if min(self.users,self.servers)<1 or {t.ue for t in self.tasks} != set(range(self.users)):
            raise ValueError('empty user or invalid dimensions')
        for i,t in enumerate(self.tasks):
            if t.cycles<=0 or min(t.bits,t.result)<0 or len(dict(t.parents))!=len(t.parents):
                raise ValueError('invalid work or duplicate dependency')
            for j,b in t.parents:
                if not (0<=j<i and self.tasks[j].ue==t.ue and b>=0):
                    raise ValueError('expected topological, intra-UE dependencies')

    def encode(self):
        return json.dumps(asdict(self),sort_keys=True,separators=(',',':'))

    @classmethod
    def decode(cls,s):
        d=json.loads(s)
        tasks=d.pop('tasks')
        for t in tasks:
            t['parents']=tuple(map(tuple,t['parents']))
        return cls(**d,tasks=tuple(Task(**t) for t in tasks))


def generate(seed,n,users=1,servers=1):
    if n<1:
        raise ValueError(n)
    jobs=[]
    for u in range(users):
        graph,work,forced=(Random(f'jso/{seed}/{u}/{name}') for name in ('graph','work','local'))
        layers=[[0]]
        start=1
        while start<n-1:
            noise=graph.uniform(-1,1)*(1-L['regularity'])
            w=min(n-1-start,max(1,round(L['fat']*sqrt(n)*(1+noise))))
            layers.append(list(range(start,start+w)))
            start+=w
        if n>1:
            layers.append([n-1])
        pred=[set() for _ in range(n)]
        for prev,cur in zip(layers,layers[1:]):
            for j in prev:
                pred[graph.choice(cur)].add(j)
            for i in cur:
                if not pred[i]:
                    pred[i].add(graph.choice(prev))
                pred[i].update(j for j in prev if graph.random()<L['density'])
        mandatory=set(forced.sample(range(n),int(n*L['forced_fraction']+.5)))
        offset=len(jobs)
        lo,hi=P['dependency_size_kb_range']
        for i in range(n):
            deps=tuple((offset+j,L['kb_bits']*min(hi,max(lo,round(work.randint(lo,hi)*L['ccr']))))
                       for j in sorted(pred[i]))
            bits=work.randint(*P['task_size_kb_range'])*L['kb_bits']
            jobs.append(Task(u,work.randint(*P['task_cycles_range']),bits,deps,i in mandatory,bits))
    return Instance(users,servers,tuple(jobs),seed)
