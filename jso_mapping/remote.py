"""Deterministic all-remote and forced-local diagnostics on the unchanged MEC engine."""
from dataclasses import replace
from random import Random
from statistics import mean
from collections import defaultdict
from math import isclose
from jso.baselines import rule,play
from jso.env import MEC
from jso.dag import Instance,L
from jso_audit.crosscheck import convert
from pathlib import Path
from .common import graphs, TABLE, OUT, P, save, read
from .mapping import POWER, bounds

# Change only specified fields. Modes using scheduled are calendar diagnostics.
MODES={
    'ready':{}, 'prefetch':dict(early=True),
    'ready_serial_dl':dict(serial=True),'prefetch_serial_dl':dict(early=True,serial=True),
    'input_expect':dict(alt_in=True),'return_size':dict(alt_out=True),
    'prefetch_return_size':dict(early=True,alt_out=True),
    'entry_local':dict(force='entry'),'exit_local':dict(force='exit'),
    'pilot_local':dict(force='pilot'),'prefetch_pilot':dict(force='pilot',early=True),
    'pilot_shared_ul':dict(force='pilot',shared=True),
}


def build(graph,i,force='',alt_in=False,alt_out=False,**kwargs):
    ins=convert(graph)
    n=len(ins.tasks)
    if force=='pilot':
        # Same 10% sampling rule as pilot; separate deterministic external ids.
        seed=900000+1000*n+i
        loc=set(Random(f'jso/{seed}/0/local').sample(range(n),int(n*L['forced_fraction']+.5)))
    elif force in ('entry','exit'):
        loc={j for j,adj in enumerate(graph[1 if force=='entry' else 2]) if not adj}
    else:
        loc=set()
    return Instance(1,1,tuple(replace(t,local=j in loc,bits=t.result if alt_in else t.bits,
                                      result=t.bits if alt_out else t.result)
                              for j,t in enumerate(ins.tasks)))


class SharedInput(MEC):
    """Sensitivity only: reserve UE->ES parent messages just before own input."""
    def preview(self,i,node):
        if not node:
            return super().preview(i,node)
        old=self.up[0][0]
        duration=sum(b for j,b in self.jobs[i].parents if self.at[j].node==0)/P['uplink_bps']
        try:
            self.up[0][0]=max(old,self.now)+duration
            return super().preview(i,node)
        finally:
            self.up[0][0]=old


def measure(ins,early=False,serial=False,shared=False,**kwargs):
    assert not shared or not early
    s=(SharedInput if shared else MEC)(ins,'scheduled' if early else 'completed')
    play(s,rule(s,'Remote'))
    # Optional single downlink for exit results, FCFS by actual finish time.
    end=0.
    for e in sorted(s.events,key=lambda e:(e.finish,e.task)):
        if not s.children[e.task]:
            end=max(end,e.finish)+e.download if serial else max(end,e.finish+e.download)
    if not serial:
        assert isclose(s.latency[0],end)
    comp,up,dep,dl=[sum(getattr(e,f) for e in s.events) for f in
                    ('compute_j','upload_j','dependency_j','download_j')]
    assert isclose(comp+up+dep+dl,s.energy[0])
    return s,dict(ms=end*1000,energy_j=s.energy[0],local_j=comp,upload_j=up,
                  dependency_j=dep,return_j=dl,forced=sum(t.local for t in ins.tasks),
                  cost=.5*(end/s.den[0][0]+s.energy[0]/s.den[0][1]))


def trace(s,n,i,mode):
    rows=[]
    for e in s.events:
        deps=s.jobs[e.task].parents
        source=max((s.at[j].finish for j,b in deps),default=0.)
        rows.append(dict(n=n,index=i,mode=mode,task=e.task+1,node=e.node,core=e.core,
            parents='|'.join(str(j+1) for j,b in deps),parent_done_ms=source*1000,
            decision_ms=1000*e.decision,ul_start_ms=1000*e.upload_start,ul_end_ms=1000*e.arrival,
            dep_ready_ms=e.est*1000,start_ms=e.start*1000,finish_ms=e.finish*1000,
            exit_ms=(e.finish+e.download)*1000 if not s.children[e.task] else '',
            dependency_j=e.dependency_j,return_j=e.download_j))
    return rows


def run():
    results=[]
    traces=[]
    aggregate=defaultdict(list)
    comps={int(r['n']):r for r in read(OUT/'necessary.csv')}
    prev={(int(r['n']),int(r['index'])):r for r in
          read(Path(__file__).resolve().parents[1]/'jso_audit/results/equivalent_cases.csv')}
    for n,i,raw,g in graphs():
        limit=bounds(g)
        for label,opts in MODES.items():
            ins=build(g,i,**opts)
            s,x=measure(ins,**opts)
            if label in ('ready','prefetch','ready_serial_dl','prefetch_serial_dl'):
                assert isclose(x['energy_j'],limit['remote_j']) and x['dependency_j']==0
                if label.startswith('ready'):
                    assert x['ms']+1e-7>=limit['ready_floor_ms']
            if label in ('ready','prefetch'):
                expected=prev[n,i]['early' if label=='prefetch' else 'next_ready']
                assert abs(x['ms']-float(expected))<1e-7
            # Sensitivity to figure-derived power, never applied to the engine.
            w=float(comps[n]['power_w'])
            x['energy_at_fig_power_j']=x['energy_j']+x['local_j']*(w/POWER-1)
            results.append(dict(n=n,index=i,mode=label,**x))
            aggregate[n,label].append(x)
            if n==10 and i in (2,9) and not opts.get('serial'):
                traces.extend(trace(s,n,i,label))
    summary=[]
    for (n,label),group in aggregate.items():
        means={k:mean(r[k] for r in group) for k in group[0]}
        stats=comps[n]
        summary.append(dict(n=n,mode=label,**means,
           diff_ms=means['ms']-float(TABLE[n]['Remote']),
           diff_j=means['energy_j']-float(stats['fig4_remote_j']),
           diff_fig_power_j=means['energy_at_fig_power_j']-float(stats['fig4_remote_j']),
           diff_cost=means['cost']-float(stats['fig5_cost'])))
    save('cases.csv',results)
    save('traces_ms.csv',traces)
    save('means.csv',summary)
    scores=[]
    for mode in MODES:
        group=[r for r in summary if r['mode']==mode]
        scores.append(dict(mode=mode,matched=sum(abs(r['diff_ms'])<.005 for r in group),
            **{k:mean(abs(r['diff_'+k]) for r in group) for k in ('ms','j','fig_power_j','cost')}))
        print(mode,*(round(v,5) for v in list(scores[-1].values())[1:]))
    save('mae.csv',scores)


if __name__=='__main__':
    run()
