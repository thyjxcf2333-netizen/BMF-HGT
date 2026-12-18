"""Post-hoc sensitivity. Reverse the hybrid order and recover realized queue waits."""
from multiprocessing import get_context
from .common import *
from .forks import finish

OUT=DATA/'reverse'


@torch.inference_mode()
def reverse(case):
    data=read(DATA/'validation'/f'{case}.json')
    logs={r['k']:r for r in data['logs'] if r['mode']=='joint' and not r['sampled']}
    original,final=logs[0],logs[8]
    net=net_at('joint',8)
    env=Active(scene(case))
    prev=final['mean_flow']
    rows=[]
    for t,s in enumerate(original['steps']):
        x=env.observe()
        acts,p,_=policy(net,x)
        new=acts[pick(p)]
        old=Action(*s[1:4])
        if old!=new:
            branch=finish(env,old,net,original['steps'][:t],case)
            rows.append(dict(step=t,old=old,new=new,delta=prev-branch['flow'],after=branch))
            prev=branch['flow']
        env.step(old)
    assert prev==original['mean_flow']
    assert sum(r['delta'] for r in rows)==final['mean_flow']-prev
    save(OUT/f'{case}.json',rows)
    return case,len(rows)


def traces(sc,steps):
    env=Active(sc)
    for s in steps:
        assert env.step(s[1:4])[1]==s[4]
    env.check()
    return {(t.order,t.task):t for t in env.observe().tasks},env.flow_times


def switches(case):
    data=read(DATA/'validation'/f'{case}.json')
    logs={r['k']:r for r in data['logs'] if r['mode']=='joint' and not r['sampled']}
    sc=scene(case)
    rows=[]
    for direction,base,tail,changes in [
        ('forward',8,0,read(DATA/'forks'/f'val_{case}.json')['changes']),
        ('reverse',0,8,read(OUT/f'{case}.json'))]:
        last=traces(sc,logs[tail]['steps'])
        for c in changes:
            t=c['step']
            cur=traces(sc,logs[base]['steps'][:t]+c['after']['suffix'])
            (before,f0),(after,f1)=(last,cur) if base==8 else (cur,last)
            last=cur
            a,b=c['old'],c['new']
            key=tuple(b[:2])
            j,i=key
            job=sc.orders[j].tasks[i]
            sign=lambda z:'edge' if z[2]>=len(sc.plant.local) else 'local'
            row=dict(case=case,order=direction,step=t,same=int(a[:2]==b[:2]),
                     route=sign(a)+'_'+sign(b),old_cpu=a[2],new_cpu=b[2],delta=c['delta'],
                     nominal='',pending='',queue='',completion='',own_flow='',others='')
            assert sum(f1[o]-f0[o] for o in f1)/len(f1)==c['delta']
            if row['same']:
                x,y=before[key],after[key]
                assert x.assigned==y.assigned
                row.update(nominal=sum(sc.plant.timing(job,b[2]))-sum(sc.plant.timing(job,a[2])),
                           pending=sum(s[3]==b[2] and before[s[1],s[2]].start>x.assigned
                                       for s in logs[base]['steps'][:t]),
                           queue=(y.start-y.uploaded)-(x.start-x.uploaded),
                           completion=y.done-x.done,own_flow=f1[j]-f0[j],
                           others=sum(f1[o]-f0[o] for o in f1 if o!=j))
            rows.append(row)
    return rows


if __name__=='__main__':
    setup()
    OUT.mkdir(exist_ok=False)
    save(OUT/'metadata.json',dict(commit=git('rev-parse','HEAD')))
    with get_context('fork').Pool(10) as pool:
        for value in pool.imap_unordered(reverse,VALID):
            print(*value,flush=True)
        table(DATA/'switches.csv',[r for records in pool.map(switches,VALID) for r in records])
