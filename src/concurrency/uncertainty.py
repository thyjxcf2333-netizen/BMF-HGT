"""Paired resampling of the core metric only. No model or policy selection."""
from random import Random
from statistics import mean
from .aggregate import read, table, REPORT


def bootstrap():
    rows=read('paired_flow')
    output=[]
    for group in ('fixed','expanded'):
        for m in ('fcfs','heft','ppo','top2'):
            sample={int(r['seed']):float(r['difference']) for r in rows
                    if r['group']==group and r['case']=='high' and r['reference']==m}
            assert len(sample)==20
            data=[sample[s] for s in sorted(sample)]
            rng=Random(520900)
            draws=sorted(sum(rng.choices(data,k=20))/20 for _ in range(20000))
            output.append(dict(group=group,reference=m,bmf_minus_reference=mean(data),
                               lower=draws[499],upper=draws[19499]))
    table(REPORT/'flow_interval.csv',output)


if __name__=='__main__':
    bootstrap()
