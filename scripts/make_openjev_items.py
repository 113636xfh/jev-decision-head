"""Convert Open-Jev v1.1 gz JSONL splits into jev-v2.1 decision items.

The raw records carry `state` (JSON object or text), a plain-string
`question`, `options`, a soft `target` distribution and `metadata.family`.
The decision-head protocol wants `text`, `question`, `options`, `crit`,
`gold` and `target`; criteria default to the option label itself (the
label_as_option rendering, as in make_jevbench_items.py).

Sampling is deterministic (hash of id) and component-aware in the sense
that whole `group_id` groups are kept or dropped together: cap selection
is done per group, never per item, so no group crosses a split boundary
inside a sampled file. Splits are taken from the source file's own
`split` field, which is already group-disjoint upstream.

This is baseline/formal training data plumbing, not a release claim:
selection, caps and hashes are recorded in the printed summary.
"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jev.common import SCHEMA, canonical, digest


def keep_group(group_id, cap_groups, seed):
    """Deterministic group-level sampling: keep roughly cap_groups groups."""
    h = int(hashlib.sha256((seed + '|' + group_id).encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < cap_groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', default='qwen4-openjev-v1')
    ap.add_argument('--train-groups', type=float, default=0.04,
                    help='fraction of train groups to keep (~6k items at 0.04)')
    ap.add_argument('--dev-groups', type=float, default=0.04)
    ap.add_argument('--test-groups', type=float, default=0.04)
    ap.add_argument('--ood-groups', type=float, default=0.04)
    ap.add_argument('--cal-groups', type=float, default=0.04)
    args = ap.parse_args()
    frac = {'train': args.train_groups, 'dev': args.dev_groups, 'test': args.test_groups,
            'ood': args.ood_groups, 'calibration': args.cal_groups}
    files = [('train.jsonl.gz', 'train'), ('validation.jsonl.gz', 'dev'),
             ('test.jsonl.gz', 'test'), ('ood.jsonl.gz', 'ood'),
             ('calibration.jsonl.gz', 'calibration')]
    rows = []
    for src_name, split in files:
        with gzip.open(f'{args.src_dir}/{src_name}', 'rt', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if d.get('split') not in (None, split, split if split != 'dev' else 'validation'):
                    continue
                if not keep_group(d.get('group_id') or d['id'], frac[split], args.seed):
                    continue
                options = [str(o) for o in d['options']]
                target = [float(v) for v in d['target']]
                if len(target) != len(options) or not options:
                    continue
                gold = options[target.index(max(target))]
                rows.append({
                    'schema': SCHEMA, 'uid': d['id'], 'group_id': d.get('group_id') or d['id'],
                    'component': d.get('group_id') or d['id'], 'split': split,
                    'text': canonical(d['state']), 'question': str(d['question']),
                    'options': options, 'crit': {o: o for o in options},
                    'gold': gold, 'target': target,
                    'metadata': {'family': (d.get('metadata') or {}).get('family', '?')},
                })
    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    from collections import Counter
    print(json.dumps({'written': len(rows), 'sha256': digest(args.out),
                      'splits': dict(Counter(r['split'] for r in rows))}, indent=1))


if __name__ == '__main__':
    main()
