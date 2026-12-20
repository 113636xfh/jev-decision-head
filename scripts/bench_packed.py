"""Packed-latent latency: time N items through extract_packed and report
the packed average per item (not single-item latency)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jev.extract import tokenizer
from jev.packed import extract_packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--tokenizer-dir', required=True)
    ap.add_argument('--module-dir', required=True)
    ap.add_argument('--base', default='http://127.0.0.1:8100')
    ap.add_argument('--layers', default='19,24,29,34,-1')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--max-segments', type=int, default=12)
    args = ap.parse_args()

    items = []
    with open(args.items, encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
            if len(items) >= args.n:
                break
    tok, tpl, _ = tokenizer(args.tokenizer_dir, args.module_dir)
    t0 = time.perf_counter()
    out = extract_packed(items, tok, tpl, args.base, args.layers,
                         max_segments=args.max_segments)
    elapsed = time.perf_counter() - t0
    print(json.dumps({'items': len(items), 'vectors_per_item': len(out[0]),
                      'elapsed_s': round(elapsed, 3),
                      'packed_avg_s_per_item': round(elapsed / len(items), 4),
                      'requests': (len(items) + args.max_segments - 1) // args.max_segments},
                     indent=1))


if __name__ == '__main__':
    main()
