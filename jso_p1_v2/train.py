"""Only training states enter the counterfactual estimator."""
import math
import platform
import resource
from time import perf_counter
import torch
from jso_p1_v1.train import collect
from .common import (CFG,SEED,OUT,STEPS,IDS,BUDGET,core,check,commit,table,dump,sha)
from .paired import simulate
from .loss import update


def cpu():
    usage=[resource.getrusage(who) for who in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return sum(r.ru_utime+r.ru_stime for r in usage)


def fit(method):
    tr=core.make_agent('C',SEED)
    train,updates,costs,branches=[],[],[],[]
    hashes={}
    models=OUT/'models'
    models.mkdir(exist_ok=True)
    sha_code=commit()
    for k in range(17):
        if k:
            count=BUDGET['episodes_per_update']
            tic,proc=perf_counter(),cpu()
            rows,samples=collect(tr.old,IDS['train'][(k-1)*count:k*count],train=True)
            t1=perf_counter()
            data=[] if method=='C' else simulate(tr.old,rows,CFG['train_random'])
            t2=perf_counter()
            logs=tr.update(samples) if method=='C' else update(tr,rows,samples,data,{'A':'gae','B':'mc'}[method])
            t3=perf_counter()
            assert len(samples)==512 and len(logs)==4 and all(math.isfinite(x) for r in logs for x in r.values())
            assert all(r['grad_norm']>0 for r in logs)
            costs.append(dict(method=method,update=k,main_steps=len(samples),branches=len(data),
                        extra_steps=sum(STEPS-r['step'] for r in data),rollout_s=t1-tic,
                        paired_s=t2-t1 if data else 0,update_s=t3-t2,wall_s=t3-tic,cpu_s=cpu()-proc))
            train.extend(dict(update=k,**r) for r in rows)
            updates.extend(dict(update=k,**r) for r in logs)
            branches.extend(dict(update=k,**r) for r in data)
            print(method,k,len(data),round(t3-tic,3),flush=True)
        if k in BUDGET['checkpoints']:
            if k==0 or method=='C':
                with torch.random.fork_rng(devices=[]):
                    baseline=core.restore('C',SEED,k)
                    assert all(torch.equal(a,b) for a,b in zip(baseline.parameters(),tr.policy.parameters(),strict=True))
            path=models/f'{method}_{k}.pt'
            assert not path.exists()
            torch.save(dict(model=tr.policy.state_dict(),config=CFG,method=method,update=k,commit=sha_code),path)
            hashes[k]=sha(path.read_bytes())
    for key,rows in [('train',train),('updates',updates),('cost',costs),('branches',branches)]:
        if rows:
            path=OUT/f'{method}_{key}.csv'
            table(path,rows)
            if method=='C' and key in ('train','updates'):
                assert path.read_bytes()==(core.OUT/f'{SEED}_C_{key}.csv').read_bytes()
    dump(OUT/f'{method}_freeze.json',dict(commit=sha_code,weights=hashes,torch=str(torch.__version__),
         python=platform.python_version(),parameters=sum(p.numel() for p in tr.policy.parameters())))


if __name__=='__main__':
    check()
    assert 'OK' in (OUT/'checks.log').read_text()
    for method in CFG['methods']:
        fit(method)
