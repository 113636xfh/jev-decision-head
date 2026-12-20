"""Packed extraction: same NPZ/record format as jev.extract, but N items
per /v1/latent request via jev.packed.extract_packed. Resumable like
jev.extract (skip items whose NPZ+record exist and hash-match).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jev.common import PROMPT_VERSION, SCHEMA, atomic_json, digest, identity
from jev.extract import tokenizer
from jev.packed import extract_packed
from jev.readout import build, layers_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', default='19,24,29,34,-1')
    ap.add_argument('--hc', type=int, default=4)
    ap.add_argument('--n-embd', type=int, default=2048)
    ap.add_argument('--tokenizer-dir', required=True)
    ap.add_argument('--module-dir', required=True)
    ap.add_argument('--base', default='http://127.0.0.1:8100')
    ap.add_argument('--max-segments', type=int, default=4)
    ap.add_argument('--max-total-tokens', type=int, default=1200,
                    help='token budget per packed request (super-chunk VRAM headroom)')
    ap.add_argument('--max-prompt-tokens', type=int, default=262144)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, tpl, _ = tokenizer(args.tokenizer_dir, args.module_dir)

    items = []
    with open(args.items, encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if item.get('schema') != SCHEMA or item['split'] == 'quarantine':
                raise ValueError('incompatible/quarantined item')
            items.append(item)
    if args.limit:
        items = items[:args.limit]

    def pending(item):
        name = identity(item['uid'])
        target, rec_path = out / (name + '.npz'), out / (name + '.json')
        if target.exists() and rec_path.exists():
            rec = json.loads(rec_path.read_text())
            if rec['item_sha256'] == identity(item) and rec['npz_sha256'] == digest(target):
                return None
        return name, target, rec_path

    todo = [(i, p) for i, item in enumerate(items) if (p := pending(item)) is not None]
    done = len(items) - len(todo)
    print(json.dumps({'total': len(items), 'done': done, 'todo': len(todo)}), flush=True)
    # Group by segment count AND total token budget (super-chunk VRAM headroom).
    groups, cur, cur_tokens = [], [], 0
    for entry in todo:
        n_tok = len(build(items[entry[0]], tok, tpl, args.layers, args.max_prompt_tokens)['latent_ids'])
        if cur and (len(cur) >= args.max_segments or cur_tokens + n_tok > args.max_total_tokens):
            groups.append(cur); cur, cur_tokens = [], 0
        cur.append(entry); cur_tokens += n_tok
    if cur:
        groups.append(cur)
    def extract_with_retry(batch):
        try:
            return extract_packed(batch, tok, tpl, args.base, args.layers,
                                  hc=args.hc, n_embd=args.n_embd,
                                  max_segments=len(batch))
        except Exception:
            if len(batch) == 1:
                raise
            mid = len(batch) // 2
            return extract_with_retry(batch[:mid]) + extract_with_retry(batch[mid:])
    for chunk in groups:
        batch = [items[i] for i, _ in chunk]
        t0 = time.monotonic()
        packed = extract_with_retry(batch)
        for item, per_item in zip(batch, packed):
            name, target, rec_path = pending(item)
            req = build(item, tok, tpl, args.layers, args.max_prompt_tokens)
            vectors = {}
            for (s, layer, pool), data in per_item.items():
                v = np.frombuffer(data, dtype='<f4').astype(np.float16)
                if not np.isfinite(v).all():
                    raise ValueError('FP16 archival overflow')
                vectors[f'span{s}.L{layer}.{pool}'] = v
            tmp = target.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f, latent_ids=np.asarray(req['latent_ids'], dtype=np.int32),
                         latent_spans=np.asarray(req['latent_spans'], dtype=np.int64), **vectors)
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, target)
            atomic_json(rec_path, {'item': item, 'item_sha256': identity(item),
                                   'npz_sha256': digest(target),
                                   'prompt_sha256': identity(req),
                                   'prompt_tokens': len(req['latent_ids']),
                                   'spans': req['latent_spans'],
                                   'prompt_version': PROMPT_VERSION,
                                   'elapsed_ms': (time.monotonic() - t0) * 1000,
                                   'packed_max_segments': args.max_segments})
            done += 1
            print(json.dumps({'completed': done, 'split': item['split'],
                              'tokens': len(req['latent_ids'])}), flush=True)


if __name__ == '__main__':
    main()
