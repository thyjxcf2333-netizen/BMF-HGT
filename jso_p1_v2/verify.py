"""Audit archived credit and freeze manifests independently of the trainer."""
from collections import defaultdict
import json
from jso.ppo import setup
from .common import CFG,OUT,IDS,STEPS,BUDGET,core,read,load,check
from .validate import assess


def verify():
    setup()
    check()
    assert len(read('test'))==224 and len(read('sampling'))==480
    assert len(read('validation'))==1200
    for m in CFG['methods']:
        for k in BUDGET['checkpoints']:
            assert sum(p.numel() for p in load(m,k).parameters())==229715
        train=read(m+'_train')
        assert [int(r['case']) for r in train]==IDS['train']
        assert len(read(m+'_updates'))==64
        history={int(r['case']):list(map(int,r['rewards'].split('|'))) for r in train}
        for source in ['audit']+(['training'] if m!='C' else []):
            data=([r for r in read('audit_branches') if r['method']==m] if source=='audit'
                  else read(m+'_branches'))
            groups=defaultdict(list)
            for row in data:
                case,k,stream,role=map(int,(row['case'],row['step'],row['stream'],row['role']))
                assert len(history[case])==STEPS
                total=sum(history[case][:k])/(core.N*BUDGET['ticks'])+float(row['mc'])
                assert abs(total*BUDGET['ticks']+float(row['flow']))<1e-8
                groups[case,k,role].append(stream)
            assert all(sorted(v)==list(range(CFG['streams'])) for v in groups.values())
            assert len(groups)==len(data)//CFG['streams']
            print(m,source,len(data),'branch returns OK')
    curves=[dict(r,update=int(r['update']),match=float(r['match']),flow=float(r['flow'])) for r in read('curves')]
    grads=[dict(r,actual=float(r['actual']),joint=float(r['joint'])) for r in read('gradients')]
    assert assess(curves,grads)==json.loads((OUT/'gate.json').read_text())['results']
    print('15 checkpoints and archived gate OK')


if __name__=='__main__':
    verify()
