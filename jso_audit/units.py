"""Check whether a numerical reconstruction also respects Table 2 domains."""
from zipfile import ZipFile
from .shared import REF,PIN,P,TABLE,save
from .reference import K,EDGE,parse


def run():
    rows=[]
    with ZipFile(REF) as z:
        for n in TABLE:
            sizes,dep,results=[],[],[]
            unequal=0
            for i in range(100):
                path=f'RLTaskOffloading-{PIN}/rltaskoffloading/offloading_data/offload_random{n}_test/random.{n}.{i}.gv'
                data=z.read(path)
                pairs,_,_=parse(data,n)
                sizes.extend(x for x,_ in pairs)
                results.extend(y for _,y in pairs)
                for a,b,x in EDGE.findall(data):
                    dep.append(int(x))
                    unequal+=int(int(x)!=pairs[int(a)-1][1])
            for field,values,factor,domain in (
                ('raw_cycles',sizes,1,'task_cycles_range'),
                ('equivalent_cycles',sizes,1e6/K,'task_cycles_range'),
                ('equivalent_input_kB',sizes,1/K,'task_size_kb_range'),
                ('equivalent_edge_kB',dep,1/K,'dependency_size_kb_range'),
                ('equivalent_result_kB',results,1/K,None)):
                low,high=P[domain] if domain else (None,None)
                rows.append(dict(n=n,field=field,count=len(values),minimum=min(values)*factor,
                    maximum=max(values)*factor,low=low,high=high,
                    below=sum(x*factor<low for x in values) if domain else None,
                    above=sum(x*factor>high for x in values) if domain else None,
                    edge_differs_from_parent_result=unequal if values is dep else None))
    save('domains.csv',rows)
    for field in dict.fromkeys(r['field'] for r in rows):
        group=[r for r in rows if r['field']==field]
        print(field,'min/max',min(r['minimum'] for r in group),max(r['maximum'] for r in group),
              'total, below, above, edge mismatch',*(sum(r[k] or 0 for r in group)
              for k in ('count','below','above','edge_differs_from_parent_result')))


if __name__=='__main__':
    run()
