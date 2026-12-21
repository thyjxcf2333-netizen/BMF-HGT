"""Paper equations 1-21. No P1 dependency. Durations in seconds, energies in J."""
from dataclasses import dataclass
from math import isclose
from statistics import mean
from .dag import P,L


def transfer(src,dst,bits):
    if src==dst:
        return 0.,0.
    if src==0:
        t=bits/P['uplink_bps']
        return t,P['tx_w']*t
    if dst==0:
        t=bits/P['downlink_bps']
        return t,P['rx_w']*t
    return bits/P['wired_bps'],0.


@dataclass(frozen=True)
class Event:
    task:int
    node:int
    core:int
    decision:float
    upload_start:float
    arrival:float
    est:float
    start:float
    finish:float
    download:float
    compute_j:float
    upload_j:float
    dependency_j:float
    download_j:float
    reward:float


class MEC:
    def __init__(self,instance,ready=L['ready']):
        if ready not in ('completed','scheduled'):
            raise ValueError(ready)
        self.ready_mode=ready
        self.reset(instance)

    def reset(self,instance):
        self.ins=instance
        self.jobs=instance.tasks
        self.U,self.M=instance.users,instance.servers
        self.children=[[] for _ in self.jobs]
        self.depth=[]
        for i,t in enumerate(self.jobs):
            self.depth.append(max((self.depth[j]+1 for j,_ in t.parents),default=0))
            for j,b in t.parents:
                self.children[j].append((i,b))
        self._clear()
        # The reference schedule runs the same engine, including its time advance.
        self.den=None
        while not self.done:
            self._place(self.ready()[0],0)
        self.den=tuple(zip(self.latency,self.energy))
        self._clear()
        return self.observe()

    def _clear(self):
        self.now=0.
        self.events=[]
        self.at=[None]*len(self.jobs)
        self.local=[0.]*self.U
        self.cores=[[0.]*P['edge_cores'] for _ in range(self.M)]
        self.up=[[0.]*self.M for _ in range(self.U)]
        self.energy=[0.]*self.U
        self.span=[0.]*self.U
        self.latency=[0.]*self.U

    @property
    def done(self):
        return len(self.events)==len(self.jobs)

    def status(self,i):
        event=self.at[i]
        if event:
            return 3 if event.finish<=self.now else 2
        for j,_ in self.jobs[i].parents:
            if self.at[j] is None or (self.ready_mode=='completed' and self.at[j].finish>self.now):
                return 0
        return 1

    def ready(self):
        return [i for i in range(len(self.jobs)) if self.status(i)==1]

    def nodes(self,i):
        return range(1 if self.jobs[i].local else self.M+1)

    def observe(self):
        return dict(time=self.now,status=tuple(map(self.status,range(len(self.jobs)))),
                    location=tuple(e.node if e else -1 for e in self.at),
                    ue_eat=tuple(self.local),es_eat=tuple(map(min,self.cores)),
                    uplink=tuple(map(tuple,self.up)),tasks=self.jobs,depth=tuple(self.depth))

    def preview(self,i,node):
        t=self.jobs[i]
        u=t.ue
        if node:
            cores=self.cores[node-1]
            core=cores.index(min(cores))
            eat=cores[core]
            upload=max(self.now,self.up[u][node-1])
            dt,ul_j=transfer(0,node,t.bits)
            arrival=upload+dt
            comp=t.cycles/P['edge_core_cycles_per_s']
            comp_j=0.
        else:
            core=0
            eat=self.local[u]
            upload=arrival=ul_j=0.
            comp=t.cycles/P['local_cycles_per_s']
            comp_j=P['kappa']*P['local_cycles_per_s']**P['zeta']*comp
        est=dep_j=0.
        for j,b in t.parents:
            parent=self.at[j]
            delay,energy=transfer(parent.node,node,b)
            est=max(est,parent.finish+delay)
            dep_j+=energy
        start=max(self.now,est,eat,arrival)
        finish=start+comp
        dl,dl_j=transfer(node,0,t.result) if not self.children[i] else (0.,0.)
        reward=0.
        if self.den:
            td,ed=self.den[u]
            reward=-(P['latency_weight']*max(0.,finish-self.span[u])/td+
                     P['energy_weight']*(comp_j+ul_j+dep_j+dl_j)/ed)/self.U
        return Event(i,node,core,self.now,upload,arrival,est,start,finish,dl,
                     comp_j,ul_j,dep_j,dl_j,reward)

    def _place(self,i,node):
        e=self.preview(i,node)
        self.at[i]=e
        self.events.append(e)
        u=self.jobs[i].ue
        if node:
            self.cores[node-1][e.core]=e.finish
            self.up[u][node-1]=e.arrival
        else:
            self.local[u]=e.finish
        self.energy[u]+=e.compute_j+e.upload_j+e.dependency_j+e.download_j
        self.span[u]=max(self.span[u],e.finish)
        if not self.children[i]:
            self.latency[u]=max(self.latency[u],e.finish+e.download)
        if self.done:
            self.now=max(self.latency)
        elif self.ready_mode=='completed':
            while not self.ready():
                self.now=min(ev.finish for ev in self.events if ev.finish>self.now)
        return e

    def info(self):
        cost=[P['latency_weight']*self.latency[u]/t+P['energy_weight']*self.energy[u]/en
              for u,(t,en) in enumerate(self.den)]
        return dict(latency_s=tuple(self.latency),energy_j=tuple(self.energy),
                    costs=cost,objective=mean(cost),events=tuple(self.events))

    def step(self,task_id,location_id):
        if task_id not in self.ready() or location_id not in self.nodes(task_id):
            raise ValueError('illegal task or node')
        e=self._place(task_id,location_id)
        return self.observe(),e.reward,self.done,self.info()

    def audit(self):
        assert self.done and len({e.task for e in self.events})==len(self.jobs)
        end={}
        link={}
        seen=set()
        for e in self.events:
            t=self.jobs[e.task]
            assert e.node in self.nodes(e.task) and e.start>=e.decision
            key=(e.node,e.core if e.node else t.ue)
            assert e.start>=end.get(key,0) and e.start>=e.arrival
            end[key]=e.finish
            if e.node:
                k=t.ue,e.node
                assert e.upload_start>=max(e.decision,link.get(k,0))
                link[k]=e.arrival
                assert 0<=e.core<P['edge_cores']
            for j,b in t.parents:
                assert j in seen
                p=self.at[j]
                assert e.start>=p.finish+transfer(p.node,e.node,b)[0]
                if self.ready_mode=='completed':
                    assert e.decision>=p.finish
            seen.add(e.task)
        gap=sum(e.reward for e in self.events)+self.info()['objective']
        expected=mean(P['latency_weight']*(lat-span)/d[0]
                      for lat,span,d in zip(self.latency,self.span,self.den))
        assert isclose(gap,expected,abs_tol=1e-10)
        return gap
