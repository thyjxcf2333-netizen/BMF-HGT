"""Independent small P1 holdout with relation-only ablations and initialization control."""
import argparse
import json
from pathlib import Path

import torch

from .experiment import CFG, ROOT, digest, evaluate, replay, save, train
from .graph import EDGE_CUTS, SUPPORTED

PILOT = ROOT/'reports/hgt_ppo/pilot'
CASES = list(range(532001, 532017))
NEW = tuple(EDGE_CUTS)
MODELS = SUPPORTED + ('initial',)


def check(output):
    if set(CASES).intersection(CFG['test_ids']+CFG['train_ids']):
        raise ValueError('test IDs were used before')
    original = json.loads((PILOT/'eval/metadata.json').read_text())['weights']
    metadata = json.loads((output/'eval/metadata.json').read_text())
    if metadata['config'] != {**CFG, 'test_ids': CASES}:
        raise ValueError('unexpected experiment configuration')
    for method, expected in original.items():
        if metadata['weights'][method] != expected:
            raise ValueError(f'pilot policy changed: {method}')
    for method in NEW:
        if digest(output/'train'/f'{method}.pt') != metadata['weights'][method]:
            raise ValueError('new checkpoint mismatch')
    return dict(train=replay(output/'train', True, variants=NEW),
                eval=replay(output/'eval', False, variants=MODELS, cases=CASES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train','eval','check'))
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == 'train':
        train(args.folder/'train', NEW)
    elif args.mode == 'eval':
        evaluate(args.folder/'eval', args.folder/'train', variants=MODELS, cases=CASES,
                 archived=PILOT/'train')
        save(args.folder/'audit.json', check(args.folder))
    else:
        print(json.dumps(check(args.folder), indent=2))


if __name__ == '__main__':
    main()
