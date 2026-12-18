"""Replay stored interventions, check independent inputs and decompose value error."""
from multiprocessing import get_context
import sys
from .results import *


def verify(i):
    # Independent raw P1 replays, including the common prefix of each fork.
    counts=defaultdict(int)
    def check(case,steps,flows,flow,category):
        assert replay(case,steps,flows)==flow
        counts[category]+=1
        counts['steps']+=len(steps)
    case=VALID[i]
    d=read(DATA/'validation'/f'{case}.json')
    for m,r in d['baselines'].items():
        if m in ('ppo','bmf2'):
            path=ROOT/'runs/phase44'/('445/ppo/last.pt' if m=='ppo' else '444/bmf/last.pt')
            assert r['hash']==digest(path)
    for v in d['logs']+list(d['baselines'].values()):
        assert v['case']==case
        check(case,v['steps'],v['flows'],v['mean_flow'],'validation')
    models={v['k']:v for v in d['logs'] if v['mode']=='joint' and not v['sampled']}
    assert len(models)==9
    for k,rows in [(8,read(DATA/'forks'/f'val_{case}.json')['changes']),
                   (0,read(DATA/'reverse'/f'{case}.json'))]:
        prev=models[8-k]['mean_flow']
        for r in rows:
            suffix=r['after']
            prefix=models[k]['steps'][:r['step']]
            assert suffix['suffix'][0][1:4]==r['new' if k==8 else 'old']
            check(case,prefix+suffix['suffix'],suffix['flows'],suffix['flow'],'switch')
            assert (suffix['flow']-prev)*(1 if k==8 else -1)==r['delta']
            prev=suffix['flow']
        assert prev==models[k]['mean_flow']
        if k==8:
            alt=rows[0]['old_then_final']
            prefix=models[8]['steps'][:rows[0]['step']]
            check(case,prefix+alt['suffix'],alt['flows'],alt['flow'],'first_cross')
    for mode in ('frozen','joint'):
        log=read(DATA/'train'/f'{mode}_episodes.json')[i]
        case=CFG['train_ids'][i]
        assert log['case']==case and log['scenario']==signature(scene(case))
        check(case,log['steps'],log['flows'],log['mean_flow'],'train')
    for r in read(DATA/'forks'/f'train_{case}.json'):
        for draw in r['outcomes']:
            for a,branch in zip(r['opts'],draw,strict=True):
                assert branch['suffix'][0][1:4]==a
                check(case,log['steps'][:r['step']]+branch['suffix'],branch['flows'],branch['flow'],'action')
    return dict(counts)


def residuals():
    rows=[]
    for sample in [0,1]:
        group=[l for c in VALID for l in read(DATA/'validation'/f'{c}.json')['logs']
               if l['sampled']==sample and l['mode']=='joint' and l['k']==8]
        def matrix(key):
            return np.array([[r[key]*UNIT for r in g['diagnostics']] for g in group])
        target=matrix('mc')
        # Every validation scene has exactly 64 decisions. Center within the
        # same step to remove the shared episode trend; diagnostics only.
        center=lambda x:x-x.mean(0)
        for key in ['v','masked_v','cut_v']:
            pred=matrix(key)
            rows.append(dict(sampled=sample,model=key,
                raw_corr=corr(pred.flatten(),target.flatten()),
                within_step_corr=corr(center(pred).flatten(),center(target).flatten()),
                within_step_rmse=np.sqrt(np.mean(center(pred-target)**2)),
                step_only_loo_rmse=np.sqrt(np.mean((center(target)*len(group)/(len(group)-1))**2))))
    table(DATA/'residuals.csv',rows)


def credits():
    rows=records('action_credit.csv')
    get=lambda k:np.array([float(x[k]) for x in rows])
    gain=get('gain')
    nz=abs(gain)>1e-9
    stable=(abs(get('draw0'))>1e-9)&(abs(get('draw1'))>1e-9)&(get('draw0')*get('draw1')>0)
    output=[]
    for k in ['adv','z','mc','dp']:
        a=get(k)
        output.append(dict(field=k,corr=corr(a,gain),matches=int(sum(a[nz]*gain[nz]>0)),
                      nonzero=int(sum(nz)),stable_matches=int(sum(a[stable]*gain[stable]>0)),
                      stable=int(sum(stable))))
    table(DATA/'credit_check.csv',output)
    return dict(n=len(rows),zero=int(sum(~nz)),replicate_correlation=corr(get('draw0'),get('draw1')),
                average_policy_gain=mean(get('policy_gain')),policy_wins=int(sum(get('policy_gain')>1e-9)),
                policy_losses=int(sum(get('policy_gain')< -1e-9)))


if __name__=='__main__':
    setup()
    with get_context('fork').Pool(8) as workers:
        records_by_case=workers.map(verify,range(len(VALID)))
    residuals()
    report=dict(replay={key:sum(r[key] for r in records_by_case) for key in records_by_case[0]},
                counterfactual=credits())
    print(json.dumps(report,indent=2))
    save(DATA/'audit.json',report)
