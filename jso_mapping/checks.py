"""Test a common bit conversion without fitting a model. Re-read Local controls."""
from statistics import mean
from jso_audit.figures import extract
from .common import read, OUT, save

if __name__=='__main__':
    controls=[]
    for t,e in ((6,7),(9,10)):
        for k in (6,10):
            ts,es=extract(t,k),extract(e,k)
            for x,(ms,j) in enumerate(zip(ts,es,strict=True),1):
                controls.append(dict(time_fig=t,energy_fig=e,dpi=72*k,x=x*4 if t==6 else x,
                                  time_ms=ms,energy_j=j,apparent_w=j*1000/ms))
    save('power_controls.csv',controls)
    print('Power controls',min(r['apparent_w'] for r in controls),max(r['apparent_w'] for r in controls))
    scale=[]
    for r in read(OUT/'necessary.csv'):
        v={k:float(x) for k,x in r.items()}
        # Even using the entire application interval for uploads, a single
        # multiplier for both payload sizes would have to satisfy both tests.
        largest=v['table_ms']/v['ul_ms']
        required=v['fig4_remote_j']/v['remote_j']
        conservative=(v['fig4_remote_j']-.02)/v['remote_j']
        scale.append(dict(n=r['n'],max_from_time=largest,needed_for_energy=required,
                     needed_minus_002J=conservative,gap=required-largest,
                     cost_delta=v['cost_ratio_of_means']-v['fig5_cost']))
        assert conservative>largest
    save('shared_scale.csv',scale)
    for k in ('max_from_time','needed_for_energy','needed_minus_002J','cost_delta'):
        print(k,min(r[k] for r in scale),max(r[k] for r in scale))
