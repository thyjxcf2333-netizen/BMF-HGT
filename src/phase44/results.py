"""Join sealed first/second rounds with phase 448. Never pool stress and main rows."""
from collections import Counter
from statistics import mean
from .common import *
from .aggregate import group,check,REPORT,read

def verify(rows,stage,sub):
    weights={}
    totals=Counter()
    for row in rows:
        name='_'.join(row[k] for k in ('n','c','mode','seed','method'))
        rec=json.loads((BASE/str(stage)/sub/(name+'.json')).read_text())
        assert all(str(v)==row[k] for k,v in rec['row'].items())
        steps=rec['actions']
        assert len(steps)==int(row['steps'])
        assert -sum(t[4] for t in steps)==sum(rec['flow_times'].values())
        assert len(rec['flow_times'])==int(row['n'])
        assert float(row['flow'])==sum(rec['flow_times'].values())/int(row['n'])
        if stage==448:
            assert abs(float(row['ms'])-sum(t[5] for t in steps)*1000/len(steps))<1e-7
            if rec['model']:
                method=row['method']
                kind=method if method in ('gnn','rel','hgt','ppo','ddqn') else 'bmf'
                if kind not in weights:
                    path=BASE/str({'ppo':445,'ddqn':446}.get(kind,444))/kind/'last.pt'
                    weights[kind]=sha256(path.read_bytes()).hexdigest()
                assert rec['model']==weights[kind]
            if 'iterations' in rec['parts']:
                assert rec['parts']['iterations']==rec['parts']['trees']*8
        totals.update(steps=len(steps),episodes=1)
    print(stage,sub,dict(totals),flush=True)

def fetch(stage,sub):
    rows=read(BASE/str(stage)/f'{sub}.csv')
    verify(rows,stage,sub)
    return rows

def contrast(rows,pairs):
    out=[]
    for a,b in pairs:
        ref={(r['mode'],r['n'],r['c'],r['seed']):float(r['flow']) for r in rows if r['method']==b}
        candidate={(r['mode'],r['n'],r['c'],r['seed']):float(r['flow']) for r in rows if r['method']==a}
        assert set(ref)==set(candidate)
        for m in CFG['modes']:
            for c in CFG['levels']:
                keys=[k for k in ref if k[0]==m and k[2]==c]
                if not keys:
                    continue
                avg=mean(ref[k] for k in keys)
                gain=mean(ref[k]-candidate[k] for k in keys)
                out.append(dict(mode=m,c=c,method=a,reference=b,instances=len(keys),
                                flow=avg-gain,reference_flow=avg,flow_saved=gain,percent=100*gain/avg))
    return out

def compare_actions():
    changes=[]
    for p in sorted((BASE/'448/large').glob('*_bmf.json')):
        a,b=[json.loads(p.with_name(p.name.replace('_bmf.json','_'+k+'.json')).read_text())
             for k in ('bmf','bmf2')]
        row={k:a['row'][k] for k in ('n','c','mode','seed','steps')}
        count=Counter()
        for x,y in zip(a['actions'],b['actions'],strict=True):
            count['order_or_time']+=x[:3]!=y[:3]
            count['node']+=x[3]!=y[3]
            count['reward']+=x[4]!=y[4]
            count['same_type_swap']+=x[3]!=y[3] and min(x[3],y[3])>=8 and x[3]%2==y[3]%2
        changes.append(dict(**row,**count,identical_flows=a['flow_times']==b['flow_times']))
    table(BASE/'448/decision_changes.csv',changes)

def main():
    rows=fetch(442,'first')+fetch(442,'focus')+fetch(448,'large')
    check(rows)
    assert len(rows)==1800
    first=[r for r in rows if int(r['seed']) in CFG['seeds']]
    assert len(first)==1600
    thousand=[r for r in rows if int(r['n'])==1000]
    table(REPORT/'all_cells.csv',group(rows,('n','mode','c','method')))
    table(REPORT/'first_by_scale.csv',group(first,('n','mode','method')))
    table(REPORT/'first_by_complexity.csv',group(first,('c','mode','method')))
    table(REPORT/'first.csv',group(first,('mode','method')))
    table(REPORT/'paired1000.csv',contrast(thousand,[
        ('hgt','gnn'),('bmf','hgt'),('bmf','gnn'),('bmf','short'),('ppo','bmf'),
        ('ddqn','short'),('bmf2','top2'),('roll5','top2'),('bmf','top2')]))
    stress=fetch(442,'stress')+fetch(448,'stress')
    check(stress)
    assert len(stress)==64
    table(REPORT/'stress_all.csv',group(stress,('mode','c','method')))
    extra=fetch(448,'mechanism')
    extra+=[r for r in thousand if r['mode']=='A' and r['c'] in ('C3','C4')]
    check(extra)
    assert len(extra)==240
    table(REPORT/'search1000.csv',group(extra,('c','method')))
    table(REPORT/'search1000_delta.csv',contrast(extra,[('prior3','roll3'),('prior3','top2'),('prior3','roll5')]))
    compare_actions()
    print('All scenario fingerprints, rewards, model hashes, timing totals and episode counts verified.')

if __name__=='__main__':
    main()
