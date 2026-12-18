"""Post-run checks only. No tuning, additional training or outcome-based selection."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import torch

from src.concurrency.scenario import generate
from src.env import Action
from src.graph.build import DIRECTIONS
from src.phase44.common import Active
from .experiment import BASELINES, CFG, digest, restore
from .graph import Node, Rel, VARIANTS, build


def sensitivity(folder):
    flows = {}
    for method in BASELINES + VARIANTS:
        rows = json.loads((folder/'eval'/f'{method}.json').read_text())
        if [row['case'] for row in rows] != CFG['test_ids']:
            raise ValueError('case order mismatch')
        flows[method] = [row['mean_flow'] for row in rows]
    pairs = {}
    for method, values in flows.items():
        diff = [a-b for a, b in zip(flows['full'], values, strict=True)]
        omit = [mean(diff[:i]+diff[i+1:]) for i in range(len(diff))]
        pairs[method] = dict(full_minus_method=diff, omit_one_range=[min(omit), max(omit)])
    return pairs


@torch.inference_mode()
def verify(folder):
    hashes = json.loads((folder/'eval/metadata.json').read_text())['weights']
    counts = {}
    for method in VARIANTS:
        path = folder/'train'/f'{method}.pt'
        if digest(path) != hashes[method]:
            raise ValueError('weight hash mismatch')
        net = restore(path, method)
        states = Counter()
        coverage = Counter()
        logs = json.loads((folder/'eval'/f'{method}.json').read_text())
        for log in logs:
            env = Active(generate(seed=log['case'], **CFG['scene']))
            for t, j, p, k, r, n in log['steps']:
                obs = env.observe()
                g = build(obs, method)
                pi, _ = net([g])
                if (t != obs.time or n != g.mask.sum().item()
                        or not torch.equal(pi.probs[0] > 0, g.mask)
                        or g.actions[pi.probs[0].argmax().item()] != Action(j,p,k)):
                    raise ValueError('policy reproduction failed')
                states['steps'] += 1
                states['slots'] += len(g.mask)
                states['masked'] += len(g.mask) - n
                states['all_five'] += len(set(g.types.tolist())) == len(Node)
                states['beyond_pool_size'] += n > 8
                states['edge_actions'] += k >= len(obs.plant.local)
                coverage.update({Rel(i).name for i in (g.rel % DIRECTIONS).tolist()})
                if env.step(Action(j,p,k))[1] != r:
                    raise ValueError('reward mismatch')
            env.check()
        counts[method] = dict(states=states, relation_steps=coverage)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(dict(case_ids=CFG['test_ids'], pairs=sensitivity(args.folder),
                          verification=verify(args.folder)), indent=2, sort_keys=True))
