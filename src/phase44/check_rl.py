"""Reconstruct held-out and training episodes to audit masks, rewards and checkpoints."""
from math import isfinite,isclose
from .network import *
from .common import *

def check(method):
    stage=445 if method=='ppo' else 446
    root=BASE/str(stage)/method
    cfg=LEARN['rl']
    curve=json.loads((root/'curve.json').read_text())
    assert len(curve)==cfg['rounds']+1
    replayed=total=0
    for p in sorted(root.glob('*_*.json')):
        record=json.loads(p.read_text())
        train=p.name.startswith('train_')
        assert train==(record['seed']!=LEARN['validation'])
        for level,actions in zip(CFG['levels'],record['trajectories'],strict=True):
            env=Active(scene(cfg['n'],level,'A',record['seed']))
            for t,j,k,v,r,lp,y in actions:
                obs=env.observe()
                assert t==obs.time and (j,k,v) in pool(obs)
                assert lp<=1e-5 and isfinite(lp) and isfinite(y)
                assert env.step((j,k,v))[1]==r
                total+=int(train)
                replayed+=1
            env.check()
            assert env.mean_flow==record['flows'][level]
    ck=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
    assert total==ck['steps']==curve[-1]['interactions']
    assert ck['updates']==curve[-1]['total_updates']
    if method=='ppo':
        assert ck['initial_sha']==sha256((BASE/'444/bmf/last.pt').read_bytes()).hexdigest()
        assert all(isfinite(r['kl']) for r in curve[1:])
    else:
        assert ck['target'] and ck['target_head']
        assert curve[-1]['replay']==min(total,cfg['replay'])
        assert all(isfinite(r['q_mean']) for r in curve[1:])
    print(method,total,replayed,ck['updates'])
    for r in curve:
        if 'validation' in r:
            print(r['round'],r['validation'])

if __name__=='__main__':
    check(sys.argv[1])
