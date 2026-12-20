"""Verify packed extraction against single-item extraction.

Packs the first N items of an items file, extracts them in one request,
and compares every feature vector against the pre-existing single-item
shards (jev-qwen4-smoke2 style: span{s}.L{l}.{pool} FP16 arrays).

Pass criterion: max abs difference < 1e-3 (FP16 archival rounding);
report the distribution so boundary effects stay visible.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jev.common import identity
from jev.extract import tokenizer
from jev.packed import extract_packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--single-dir', required=True)
    ap.add_argument('--tokenizer-dir', required=True)
    ap.add_argument('--module-dir', required=True)
    ap.add_argument('--base', default='http://127.0.0.1:8100')
    ap.add_argument('--layers', default='19,24,29,34,-1')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--max-segments', type=int, default=12)
    args = ap.parse_args()

    items = []
    with open(args.items, encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
            if len(items) >= args.n:
                break
    tok, tpl, _ = tokenizer(args.tokenizer_dir, args.module_dir)
    packed = extract_packed(items, tok, tpl, args.base, args.layers,
                            max_segments=args.max_segments)
    diffs = []
    for item, per_item in zip(items, packed):
        path = Path(args.single_dir) / (identity(item['uid']) + '.npz')
        with np.load(path) as z:
            for (s, layer, pool), data in per_item.items():
                single = z[f'span{s}.L{layer}.{pool}'].astype(np.float32)
                got = np.frombuffer(data, dtype='<f4').astype(np.float32)
                assert single.shape == got.shape, (item['uid'], s, layer, pool)
                diffs.append(float(np.abs(single - got).max()))
    diffs = np.array(diffs)
    print(json.dumps({'items': len(items), 'vectors': len(diffs),
                      'max_abs_diff': float(diffs.max()),
                      'median_abs_diff': float(np.median(diffs)),
                      'frac_exact': float((diffs == 0).mean()),
                      'pass': bool(diffs.max() < 1e-3)}, indent=1))


if __name__ == '__main__':
    main()
