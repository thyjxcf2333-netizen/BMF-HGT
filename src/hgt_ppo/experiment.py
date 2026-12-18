"""Single-seed CPU pilot. Train, evaluate frozen policies, or independently replay the logs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from src.concurrency.dispatch import Dispatch
from src.concurrency.scenario import generate
from src.env import Action, Simulator
from src.env.audit import audit
from src.env.__main__ import ROOT, git
from src.phase44.common import Active, save, signature, table
from src.phase44.evaluate import Decide
from src.rl import gae, update
from .graph import SUPPORTED, VARIANTS, build
from .model import JointHGT

CFG = json.loads((ROOT/'configs/hgt_ppo.json').read_text())
BASELINES = ('fcfs', 'heft', 'ppo', 'bmf2')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run_episode(case, method, policy, train=False):
    sc = generate(seed=case, **CFG['scene'])
    env = Active(sc)
    steps, trajectory = [], []
    while not env.done:
        obs = env.observe()
        legal = set(obs.actions())
        if method in SUPPORTED or method == 'initial':
            g = build(obs, 'full' if method == 'initial' else method)
            if {a for a, ok in zip(g.actions, g.mask.tolist()) if ok} != legal:
                raise AssertionError('mask mismatch')
            with torch.no_grad():
                pi, value = policy([g])
                i = pi.sample() if train else pi.logits.argmax(1)
                logp = pi.log_prob(i).item()
                action = g.actions[i.item()]
        else:
            with torch.inference_mode():
                action = policy(obs)
        if action not in legal:
            raise AssertionError('illegal action')
        _, reward, _ = env.step(action)
        steps.append([obs.time, *action, reward, len(legal)])
        if train:
            scaled = reward / len(sc.orders) / CFG['ppo']['ticks_per_unit']
            trajectory.append((g, i.item(), logp, value.item(), scaled))
    env.check()
    if sum(s[4] for s in steps) != -sum(env.flow_times.values()):
        raise AssertionError('reward mismatch')
    return dict(case=case, method=method, scenario=signature(sc), mean_flow=env.mean_flow,
                steps=steps, flows=env.flow_times), trajectory


def optimize(net, optimizer, paths, rng, cfg):
    samples = []
    for path in paths:
        targets = gae([row[4] for row in path], [row[3] for row in path], cfg['gae'])
        samples.extend((g, i, lp, adv, ret)
                       for (g, i, lp, _, _), (adv, ret) in zip(path, targets, strict=True))
    advantage = torch.tensor([s[3] for s in samples])
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    indices = list(range(len(samples)))
    stats = []
    for _ in range(cfg['passes']):
        rng.shuffle(indices)
        for start in range(0, len(indices), cfg['batch']):
            ids = indices[start:start+cfg['batch']]
            graphs, actions, old, _, returns = zip(*(samples[i] for i in ids))
            pi, v = net(graphs)
            ratio = (pi.log_prob(torch.tensor(actions)) - torch.tensor(old)).exp()
            clipped = ratio.clamp(1-cfg['clip'], 1+cfg['clip'])
            actor = -torch.minimum(ratio*advantage[ids], clipped*advantage[ids]).mean()
            critic = (v-torch.tensor(returns)).square().mean()
            update(actor + cfg['value_coef']*critic, optimizer, cfg['grad_clip'])
            stats.append((actor.item(), critic.item(), (ratio != clipped).float().mean().item()))
    return dict(zip(('policy_loss', 'value_mse', 'clip_fraction'), map(mean, zip(*stats))))


def train(out, variants=VARIANTS):
    if set(CFG['train_ids']) & set(CFG['test_ids']):
        raise ValueError('overlapping instances')
    out.mkdir(parents=True, exist_ok=False)
    save(out/'metadata.json', dict(config=CFG, variants=variants, commit=git('rev-parse', 'HEAD'),
                                   torch=str(torch.__version__)))
    curve = []
    for variant in variants:
        rng = Random(CFG['seed'])
        torch.manual_seed(CFG['seed'])
        net = JointHGT(**CFG['model'])
        cfg = CFG['ppo']
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
        logs, paths = [], []
        for case in CFG['train_ids']:
            log, path = run_episode(case, variant, net, train=True)
            logs.append(log)
            paths.append(path)
            if len(paths) == cfg['episodes_per_update'] or case == CFG['train_ids'][-1]:
                stats = optimize(net, optimizer, paths, rng, cfg)
                curve.append(dict(method=variant, episodes=len(logs),
                                  mean_flow=mean(x['mean_flow'] for x in logs[-len(paths):]), **stats))
                print(curve[-1], flush=True)
                paths.clear()
        save(out/f'{variant}_train.json', logs)
        torch.save(dict(variant=variant, config=CFG, model=net.state_dict()), out/f'{variant}.pt')
    table(out/'training.csv', curve)


def restore(path, method):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['config'] != CFG or ck['variant'] != method:
        raise ValueError('incompatible checkpoint')
    net = JointHGT(**CFG['model'])
    net.load_state_dict(ck['model'])
    return net.eval()


def evaluate(out, weights, *, variants=VARIANTS, cases=None, archived=None):
    cases = CFG['test_ids'] if cases is None else cases
    if set(cases) & set(CFG['train_ids']) or len(set(cases)) != len(cases):
        raise ValueError('overlapping evaluation IDs')
    out.mkdir(parents=True, exist_ok=False)
    hashes, rows, results = {}, [], []
    for method in BASELINES + variants:
        if method in SUPPORTED:
            source = archived if archived and method in VARIANTS else weights
            path = source/f'{method}.pt'
            policy = restore(path, method)
            hashes[method] = digest(path)
        elif method == 'initial':
            torch.manual_seed(CFG['seed'])
            policy = JointHGT(**CFG['model']).eval()
        elif method in ('ppo', 'bmf2'):
            policy = Decide(method)
            hashes[method] = policy.hash
        logs = []
        for case in cases:
            if method in ('fcfs', 'heft'):
                policy = Dispatch(method)
            log, _ = run_episode(case, method, policy)
            logs.append(log)
            rows.append(dict(method=method, case=case, mean_flow=log['mean_flow'],
                             decisions=len(log['steps']), scenario=log['scenario']))
        save(out/f'{method}.json', logs)
        results.append([x['mean_flow'] for x in logs])
        print(method, mean(results[-1]), flush=True)
    save(out/'metadata.json', dict(config={**CFG, 'test_ids': cases}, variants=variants, commit=git('rev-parse', 'HEAD'),
                                   torch=str(torch.__version__), weights=hashes))
    table(out/'cases.csv', rows)
    ref = results[len(BASELINES) + variants.index('full')]
    summary = []
    for method, flows in zip(BASELINES + variants, results, strict=True):
        delta = [x-y for x, y in zip(ref, flows)]
        summary.append(dict(method=method, mean_flow=mean(flows), full_minus_method=mean(delta),
                            reduction_pct=-100*mean(delta)/mean(flows),
                            full_wins=sum(d < 0 for d in delta), ties=delta.count(0),
                            full_losses=sum(d > 0 for d in delta)))
    table(out/'summary.csv', summary)


def replay(folder, train, *, variants=VARIANTS, cases=None):
    """Use unprojected P1, without running the network or trusting saved aggregates."""
    suffix = '_train' if train else ''
    methods = variants if train else BASELINES + variants
    cases = CFG['train_ids' if train else 'test_ids'] if cases is None else cases
    counts = {}
    for method in methods:
        logs = json.loads((folder/f'{method}{suffix}.json').read_text())
        if [x['case'] for x in logs] != cases:
            raise ValueError('incomplete logs')
        total = multi = joint = 0
        for log in logs:
            sc = generate(seed=log['case'], **CFG['scene'])
            if log['scenario'] != signature(sc) or log['method'] != method:
                raise ValueError('scenario or method mismatch')
            env = Simulator(sc)
            for t, j, p, k, r, n in log['steps']:
                legal = env.feasible_actions()
                a = Action(j, p, k)
                if t != env.time or n != len(legal) or a not in legal or env.step(a)[1] != r:
                    raise ValueError('action, mask count, time or reward mismatch')
                total += 1
                multi += n > 1
                joint += len({b[:2] for b in legal}) > 1 and len({b.node for b in legal}) > 1
            audit(env)
            flows = {int(k): v for k, v in log['flows'].items()}
            if env.flow_times != flows or env.mean_flow != log['mean_flow']:
                raise ValueError('flow mismatch')
        counts[method] = dict(episodes=len(logs), actions=total, multiple_pairs=multi,
                              multiple_tasks_and_cpus=joint)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'eval', 'replay'])
    parser.add_argument('folder', type=Path, help='experiment root, with train/ and eval/ subfolders')
    parser.add_argument('--weights', type=Path, help='optional existing checkpoint folder for eval')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == 'train':
        train(args.folder/'train')
    elif args.mode == 'eval':
        evaluate(args.folder/'eval', args.weights or args.folder/'train')
    else:
        for name in ('train', 'eval'):
            if (args.folder/name).is_dir():
                print(name, json.dumps(replay(args.folder/name, name == 'train')))


if __name__ == '__main__':
    main()
