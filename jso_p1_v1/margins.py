"""Post-gate diagnosis only. Compare C checkpoints on the same validation states."""
from statistics import mean
import torch
from jso.ppo import setup
from src.env import Simulator
from src.env.audit import audit
from .core import IDS, SEED, OUT, SLOTS, base, batch, check, encode, read, restore, scene, table
from .probe import logits


@torch.inference_mode()
def run():
    setup()
    check()
    checkpoints = base.CFG['checkpoints']
    models = {k: restore('C', SEED, k) for k in checkpoints}
    saved = [r for r in read(f'{SEED}_C_validation.csv')
             if r['mode'] == 'greedy' and int(r['update']) == 16]
    rows = []
    assert [int(r['case']) for r in saved] == IDS['validation']
    for r in saved:
        env = Simulator(scene(int(r['case'])))
        for step, key in enumerate(r['actions'].split('|')):
            state, options = encode(env.observe(), 'C')
            sb = batch([state])
            t, p = logits(models[16], sb)
            i = int(t[0].argmax())
            a = options[i][int(p[0, i].argmax())]
            assert tuple(a) == tuple(map(int, key.split('.')))
            n = int(state['loc'][i].sum())
            if n > 1:
                for k, net in models.items():
                    _, raw = logits(net, sb)
                    prob = raw[0, i].softmax(0)
                    first, second = prob.topk(2).values.tolist()
                    rows.append(dict(case=r['case'], step=step, update=k, choices=n,
                                     selected=int(prob.argmax()), margin=first-second,
                                     tv_uniform=float((prob-state['loc'][i].float()/n).abs().sum()/2),
                                     **{f'p{j}': float(v) for j, v in enumerate(prob)}))
            env.step(a)
        audit(env)
        assert step + 1 == SLOTS and env.mean_flow == float(r['flow'])
    table(OUT/'margins.csv', rows)
    for k in checkpoints:
        d = [x for x in rows if x['update'] == k]
        print(k, len(d), mean(x['margin'] for x in d), mean(x['tv_uniform'] for x in d))


if __name__ == '__main__':
    run()
