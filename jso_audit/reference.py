"""Parse public GV files as data, never import or execute external code."""
from decimal import Decimal as D
from statistics import mean
from zipfile import ZipFile
import re
from .shared import PIN,REF,TABLE,P,digest,save

K=1024**2
NODE=re.compile(rb'^\s*(\d+)\s+\[size="(\d+)",[^\n]*expect_size="(\d+)"',re.M)
EDGE=re.compile(rb'(\d+) -> (\d+) \[size\s*="(\d+)"\]')


def parse(data,n):
    ns={int(i)-1:(int(a),int(b)) for i,a,b in NODE.findall(data)}
    assert set(ns)==set(range(n))
    pred=[[] for _ in range(n)]
    succ=[[] for _ in range(n)]
    edges=EDGE.findall(data)
    assert data.count(b'->')==len(edges)
    for a,b,_ in edges:
        j,i=int(a)-1,int(b)-1
        assert 0<=j<i<n
        pred[i].append(j)
        succ[j].append(i)
    return [ns[i] for i in range(n)],pred,succ


def timing(graph,order,release,cores):
    """All-ES plan on the reference-number scale. Same ES => no dependency transfer."""
    pairs,pred,succ=graph
    n=len(pairs)
    ul=[x*8/(K*12) for x,y in pairs]
    dl=[y*8/(K*12) for x,y in pairs]
    work=[x/(K*3) for x,y in pairs]
    weights=[min(x/(K*1.2),ul[i]+work[i]+dl[i]) for i,(x,y) in enumerate(pairs)]
    rank=[0.]*n
    for i in reversed(range(n)):
        rank[i]=weights[i]+max((rank[j] for j in succ[i]),default=0.)
    ids=list(range(n))
    if order=='rank':
        ids.sort(key=lambda i:(rank[i],i),reverse=True)
    upload_free=0.
    available=[0.]*cores
    ft={}
    for i in ids:
        ready=max((ft[j] for j in pred[i]),default=0.)
        # 'ready' holds the queue in the specified order; no reordering around waits.
        start=0. if release=='parallel' else upload_free
        if release in ('ready','ready_parallel'):
            start=max(ready,0. if release=='ready_parallel' else start)
        upload_free=start+ul[i]
        c=available.index(min(available))
        available[c]=ft[i]=max(available[c],ready,upload_free)+work[i]
        assert ft[i]>=ready and ft[i]>=upload_free
    exits=[i for i in ids if not succ[i]]
    return dict(ft=max(ft.values()),exit=max(ft[i]+dl[i] for i in exits),
                all_returns=max(ft[i]+dl[i] for i in ids),last=ft[ids[-1]]+dl[ids[-1]],
                upload_total=sum(ul),mean_ft=mean(ft.values()))


def run():
    assert digest(REF)=='ae6e9ccc6ec0f55cf2b5853f1462e62e99c5c513721821557eec7b42ac575d7a'
    inputs,local,remote,summary=[],[],[],[]
    with ZipFile(REF) as z:
        for n,r in TABLE.items():
            base=f'RLTaskOffloading-{PIN}/rltaskoffloading/offloading_data/offload_random{n}'
            def raw(i,test):
                return z.read(base+('_test' if test else '')+f'/random.{n}.{i}.gv')
            observed=D(r['Local'])
            graphs=[]
            for i in range(100):
                data=raw(i,True)
                g=parse(data,n)
                pairs,pred,succ=g
                size=sum(x for x,y in pairs)
                inputs.append(dict(n=n,index=i,total_size=size,total_expect=sum(y for x,y in pairs),
                    entries=pred.count([]),exits=succ.count([]),edges=sum(map(len,pred)),
                    exact_same_training_file=int(data==raw(i,False)),
                    min_size=min(x for x,y in pairs),max_size=max(x for x,y in pairs),
                    local_numeric=size/(1.2*K)))
                graphs.append(g)
            values=inputs[-100:]
            total=sum(x['total_size'] for x in values)
            reconstructed=D(total)/(D(100)*D('1.2')*K)
            assert abs(float(reconstructed)-mean(v['local_numeric'] for v in values))<1e-10
            # Negative control excludes any training files with test indices.
            unseen=sum(sum(int(x) for _,x,_ in NODE.findall(raw(i,False)))
                       for i in range(100,1000))/900
            lower=n*P['task_cycles_range'][0]*1000/P['local_cycles_per_s']
            local.append(dict(n=n,table_ms=float(observed),local_floor_ms=lower,
                inferred_cycles_per_task=float(observed)*1.2e6/n,
                mean_sum_size=total/100,mean_size=total/100/n,
                mean_distinct_train_index_size=unseen/n,
                test_equals_train=sum(v['exact_same_training_file'] for v in values),
                reconstruct=float(reconstructed),error=float(reconstructed-observed),
                match_2dp=int(reconstructed.quantize(D('.01'))==observed),
                size_as_SI_cycles_ms=total/100/1.2e6,
                other_900=unseen/(1.2*K),expect_field=mean(v['total_expect'] for v in values)/(1.2*K),
                mean_task_numeric=float(reconstructed)/n,
                avg_upload_all=total/100*8/(K*12),
                multi_exit_count=sum(v['exits']>1 for v in values)))
            for order in ('id','rank'):
                for release in ('early','ready','parallel','ready_parallel'):
                    for cores in (1,4):
                        group=[timing(g,order,release,cores) for g in graphs]
                        label=dict(n=n,order=order,release=release,cores=cores)
                        remote.extend(dict(**label,index=i,**v) for i,v in enumerate(group))
                        stats={k:mean(x[k] for x in group) for k in group[0]}
                        summary.append(dict(**label,table=float(r['Remote']),**stats,
                                            delta=stats['exit']-float(r['Remote'])))
    save('ref_inputs.csv',inputs)
    save('local.csv',local)
    save('remote_cases.csv',remote)
    save('remote.csv',summary)
    print('Local matches',sum(x['match_2dp'] for x in local),'/',len(local))
    print('Same files by index',sum(x['test_equals_train'] for x in local))
    for r in summary[:16]:
        b=[x for x in summary if all(x[k]==r[k] for k in ('order','release','cores'))]
        print(r['order'],r['release'],r['cores'],*(round(mean(abs(x[k]-x['table']) for x in b),4)
              for k in ('ft','exit','all_returns','last')))


if __name__=='__main__':
    run()
