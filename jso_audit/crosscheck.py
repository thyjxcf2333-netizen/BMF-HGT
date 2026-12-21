"""Independent solution using the existing, unchanged JSO timeline as a cross-check."""
from fractions import Fraction
from statistics import mean
from zipfile import ZipFile
from math import isclose
from jso.dag import Task,Instance
from jso.env import MEC
from jso.baselines import play,rule
from .shared import REF,PIN,OUT,read,TABLE,save
from .reference import parse,K


def convert(graph):
    # Equivalent SI inputs to realize the hypothesized numerical scale.
    # These are NOT known physical units of the source data.
    pairs,pred,succ=graph
    tasks=[]
    for i,(size,result) in enumerate(pairs):
        dep=tuple((j,pairs[j][1]*8000/K) for j in sorted(set(pred[i])))
        tasks.append(Task(0,size*1e6/K,size*8000/K,dep,False,result*8000/K))
    return Instance(1,1,tuple(tasks))


def run():
    early={(int(r['n']),int(r['index'])):float(r['exit']) for r in read(OUT/'remote_cases.csv')
           if (r['order'],r['cores'],r['release'])==('id','4','early')}
    cases=[]
    summary=[]
    with ZipFile(REF) as z:
        for n,table in TABLE.items():
            total=Fraction()
            for i in range(100):
                path=f'RLTaskOffloading-{PIN}/rltaskoffloading/offloading_data/offload_random{n}_test/random.{n}.{i}.gv'
                data=z.read(path)
                # Second parser: split attributes literally, sum as integer fractions.
                values=[int(line.partition(b'size="')[2].split(b'"')[0]) for line in data.splitlines()
                        if b'[size="' in line and b'->' not in line]
                assert len(values)==n
                numeric=Fraction(sum(values)*5,6*K)
                total+=numeric
                graph=parse(data,n)
                duplicate_edges=sum(len(row)-len(set(row)) for row in graph[1])
                ins=convert(graph)
                metrics={}
                for name,method,mode in [('local','Local','completed'),('early','Remote','scheduled'),
                                         ('next_ready','Remote','completed')]:
                    env=MEC(ins,mode)
                    play(env,rule(env,method))
                    metrics[name]=env.latency[0]*1e3
                assert isclose(metrics['local'],float(numeric),abs_tol=1e-8)
                assert isclose(metrics['early'],early[n,i],abs_tol=1e-8)
                cases.append(dict(n=n,index=i,duplicate_edges=duplicate_edges,**metrics))
            assert round(total/100,2)==Fraction(table['Local'])
            summary.append(dict(n=n,table_local=table['Local'],table_remote=table['Remote'],
                **{k:mean(row[k] for row in cases[-100:]) for k in metrics}))
    save('equivalent_cases.csv',cases)
    save('equivalent.csv',summary)
    print('700 graphs verified with rational arithmetic and unchanged JSO event engine')


if __name__=='__main__':
    run()
