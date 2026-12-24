"""These functions take only the public observation. No access to batch size or load."""
from time import perf_counter_ns as ns
from joint_study.core import probe
from eft_study.base import EFT


def condition(obs,window,dense,quiet):
    t=[o.arrival for o in obs.orders]
    start=min(t)
    count=sum(x<start+window for x in t)
    gap=obs.time-max(t)
    return count>=dense and gap>=quiet,count,gap


def decide(obs,method,rule):
    gate_ns=0
    trigger=method=='J'
    if method=='S':
        stamp=ns()
        trigger=condition(obs,*rule)[0]
        gate_ns=ns()-stamp
    if trigger:
        a,s,v,p,branches,steps=probe(obs)
        return a,p['J'],gate_ns,trigger,branches,steps
    a=EFT(obs)
    return a,a,gate_ns,trigger,0,0
