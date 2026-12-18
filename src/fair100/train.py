"""Matched from-scratch PPO. No checkpoint loader in this training path."""
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch
from torch.distributions import Categorical

from src.concurrency.scenario import generate, concurrency
from src.env.__main__ import ROOT, git
from src.graph import build
from src.hgt_ppo.graph import build as five, VARIANTS
from src.hgt_ppo.model import JointHGT
from src.learning.batch import Batch
from src.models import BMFHGT
from src.phase44.common import Active, memory, signature, save, table
from src.rl import gae

CFG = json.loads((ROOT/'configs/fair100.json').read_text())
PPO = CFG['ppo']
METHODS = ('ppo', *VARIANTS)
CASES = tuple(CFG['cases'])


def scenario(case, key):
    return generate(CFG['orders'], key, CFG['edges'], *CFG['cases'][case])


def model(method):
    if method == 'ppo':
        return BMFHGT(**CFG['model'], propagation=2, dropout=0.)
    if method in VARIANTS:
        return JointHGT(**CFG['model'])
    raise ValueError(method)


def graph(obs, method):
    legal = tuple(obs.actions())
    if method == 'ppo':
        g = build(obs, legal)
    else:
        g = five(obs, method)
        # Drop masked slots before storage. The joint distribution is unchanged.
        ids = g.mask.nonzero().flatten()
        g = replace(g, actions=tuple(g.actions[i] for i in ids.tolist()),
                    endpoints=g.endpoints[ids], features=g.features[ids], mask=g.mask[ids])
    if not legal or g.actions != legal or not g.mask.all():
        raise ValueError('P1 support or action order changed')
    return g


def predict(net, graphs):
    if isinstance(net, JointHGT):
        return net(graphs)
    y = Batch(graphs, 'cpu')(net)
    return Categorical(logits=y.policy), y.value


def chunks(samples, old):
    """Limit BMF activation memory. Do not split Adam updates or drop any actions."""
    if not old:
        yield samples
        return
    block, edges = [], 0
    for row in sorted(samples, key=lambda s: len(s[0].actions)):
        g = row[0]
        if block and (edges + len(g.rel))*len(g.actions) > 50000:
            yield block
            block, edges = [], 0
        block.append(row)
        edges += len(g.rel)
    if block:
        yield block


def optimize(net, optimizer, paths, rng):
    samples = []
    for path in paths:
        targets = gae([s[4] for s in path], [s[3] for s in path], PPO['gae'])
        samples.extend((g, i, lp, adv, ret)
                       for (g, i, lp, _, _), (adv, ret) in zip(path, targets, strict=True))
    advantages = torch.tensor([s[3] for s in samples])
    norm = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-8)
    samples = [(g, i, lp, a, ret) for (g, i, lp, _, ret), a in zip(samples, norm.tolist())]
    batch, clip = PPO['batch'], PPO['clip']
    stats = []
    for _ in range(PPO['passes']):
        rng.shuffle(samples)
        for start in range(0, len(samples), batch):
            rows = samples[start:start+batch]
            optimizer.zero_grad(set_to_none=True)
            for part in chunks(rows, isinstance(net, BMFHGT)):
                graphs, idx, old, adv, ret = zip(*part)
                pi, value = predict(net, graphs)
                ratio = (pi.log_prob(torch.tensor(idx)) - torch.tensor(old)).exp()
                clipped = ratio.clamp(1-clip, 1+clip)
                a = torch.tensor(adv)
                actor = -torch.minimum(ratio*a, clipped*a).sum()
                critic = (value-torch.tensor(ret)).square().sum()
                loss = (actor + PPO['value_coef']*critic)/len(rows)
                loss.backward()
                stats.append((actor.item(), critic.item(), (clipped != ratio).sum().item()))
            torch.nn.utils.clip_grad_norm_(net.parameters(), PPO['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
    return dict(zip(('policy_loss','value_mse','clip_rate'),
                    (sum(x)/(len(samples)*PPO['passes']) for x in zip(*stats))))


@torch.no_grad()
def collect(net, method, case, key):
    sc = scenario(case, key)
    env = Active(sc)
    path, steps = [], []
    while not env.done:
        obs = env.observe()
        g = graph(obs, method)
        pi, v = predict(net, [g])
        idx = pi.sample()
        a = g.actions[idx.item()]
        _, reward, _ = env.step(a)
        steps.append([obs.time, *a, reward, len(g.actions)])
        path.append((g, idx.item(), pi.log_prob(idx).item(), v.item(),
                     reward/len(sc.orders)/PPO['ticks_per_unit']))
    env.check()
    if len(steps) != 400 or sum(x[4] for x in steps) != -sum(env.flow_times.values()):
        raise ValueError('invalid trajectory')
    info, _ = concurrency(sc, env.flow_times)
    return path, dict(case=case, key=key, method=method, steps=steps, flows=env.flow_times,
                      signature=signature(sc), flow=env.mean_flow, **info)


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train(job):
    folder, method = job
    configure()
    out = folder/'train'/method
    out.mkdir(parents=True, exist_ok=False)
    seed = CFG['seed']
    rng = Random(seed)
    torch.manual_seed(seed)
    net = model(method)
    optimizer = torch.optim.Adam(net.parameters(), lr=PPO['lr'])
    torch.manual_seed(seed)  # Decouple sampling from model parameter count.
    meta = dict(config=CFG, method=method, commit=git('rev-parse','HEAD'),
                parameters=sum(p.numel() for p in net.parameters()), torch=str(torch.__version__))
    save(out/'metadata.json', meta)

    def snapshot(n):
        torch.save(dict(model=net.state_dict(), steps=n, **meta), out/f'step_{n}.pt')

    snapshot(0)
    curve, count, elapsed, cpu = [], 0, 0., 0.
    for key in CFG['train']:
        start, proc = perf_counter(), process_time()
        paths, records = zip(*(collect(net, method, case, key) for case in CASES))
        stats = optimize(net, optimizer, paths, rng)
        count += sum(map(len, paths))
        del paths
        elapsed += perf_counter()-start
        cpu += process_time()-proc
        for log in records:
            save(out/f"{key}_{log['case']}.json", log)
        row = dict(method=method, key=key, steps=count, train_s=elapsed, cpu_s=cpu,
                   peak_mib=memory(), **{r['case']:r['flow'] for r in records}, **stats)
        curve.append(row)
        table(out/'curve.csv', curve)
        if count in CFG['milestones']:
            snapshot(count)
        print(method, count, round(elapsed,2), round(row['standard'],3), round(row['high'],3), flush=True)
    if count != CFG['milestones'][-1]:
        raise ValueError('incomplete budget')
    return curve[-1]


if __name__ == '__main__':
    import sys
    from multiprocessing import get_context
    folder = Path(sys.argv[1])
    (folder/'train').mkdir(parents=True, exist_ok=False)
    all_keys = CFG['train'] + CFG['validation'] + CFG['test']
    if len(all_keys) != len(set(all_keys)):
        raise ValueError('overlap')
    with get_context('fork').Pool(len(METHODS), maxtasksperchild=1) as pool:
        table(folder/'train/summary.csv', pool.map(train, [(folder,m) for m in METHODS]))
