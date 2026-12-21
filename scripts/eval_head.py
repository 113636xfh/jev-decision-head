"""Evaluate a trained head on extracted shards without retraining.

Reuses jev.train's collect/evaluate so the eval path matches training
exactly. Head hyperparameters come from the head directory's
manifest.json 'args' entry.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from jev.head import Head
from jev.readout import layers_of
from jev.train import collect, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', required=True)
    ap.add_argument('--head', required=True)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    manifest = json.load(open(Path(args.head) / 'manifest.json', encoding='utf-8'))
    targs = manifest['args']
    layers = layers_of(targs['layers'])
    records, _contract = collect([args.shards], layers)
    norm = np.load(Path(args.head) / 'norm.npz')
    head = Head(len(layers), hc=targs['hc'], n_embd=targs['n_embd'],
                d=targs['d'], blocks=targs['blocks'], dropout=targs['dropout'],
                fusion=targs['fusion']).to(args.device)
    head.load_state_dict(torch.load(Path(args.head) / 'best.pt',
                                    map_location=args.device, weights_only=True))
    splits = {s: [r for r in records if r['item']['split'] == s]
              for s in ('train', 'dev', 'test', 'ood', 'calibration')}
    for split, recs in splits.items():
        if not recs:
            continue
        metrics, _ = evaluate(head, recs, layers, (norm['mu'], norm['sd']),
                              args.device, targs['batch'])
        print(json.dumps({'split': split, **metrics}, indent=1))


if __name__ == '__main__':
    main()
