"""Multimodal extraction CLI: same shard format as jev.extract, media-aware.

Shards are validated against the same contract fields train.collect
expects; `compute_backend` records that the messages path reports
`verify` (tap readouts through the engine's verify window), unlike the
text path's batched-prefill.
"""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .common import PROMPT_VERSION, SCHEMA, atomic_json, digest, identity, source_hashes
from .extract import tokenizer
from .mm import extract_mm
from .readout import layers_of

STRATA = os.environ.get('STRATA_ROOT', os.path.expanduser('~/strata'))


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
    ap.add_argument('--server-file', required=True)
    ap.add_argument('--engine-file', required=True)
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--model-artifact', action='append', default=[])
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    lock = open('/tmp/jev-mm-extraction.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, tpl, token_hashes = tokenizer(args.tokenizer_dir, args.module_dir)
    contract = {'schema': SCHEMA, 'prompt_version': PROMPT_VERSION,
                'input_sha256': digest(args.items), 'layers': layers_of(args.layers),
                'pools': ['span_last', 'span_mean'], 'tokenizer': token_hashes,
                'server_sha256': digest(args.server_file), 'engine_sha256': digest(args.engine_file),
                'model_config_sha256': digest(args.model_config),
                'model_artifacts': {str(Path(p).absolute()): digest(p) for p in args.model_artifact},
                'code': source_hashes(), 'base': args.base, 'hc': args.hc, 'n_embd': args.n_embd,
                'compute_backend': 'multimodal-verify-two-step', 'qwen4_smoke': True}
    path = out / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != contract:
            raise ValueError('resume provenance changed; use a new output directory')
    else:
        atomic_json(path, contract)
    done = 0
    with open(args.items, encoding='utf-8') as rows:
        for line in rows:
            item = json.loads(line)
            if item.get('schema') != SCHEMA or 'modality' not in item:
                raise ValueError('incompatible item')
            name = identity(item['uid'])
            target, record_path = out / (name + '.npz'), out / (name + '.json')
            item_sha = identity(item)
            if target.exists() and record_path.exists():
                rec = json.loads(record_path.read_text())
                if rec['item_sha256'] != item_sha or rec['npz_sha256'] != digest(target):
                    raise ValueError('resume item/shard hash mismatch')
                done += 1
            else:
                vectors, prompt_tokens, decision_pos = extract_mm(
                    item, tok, tpl, args.base, args.layers, args.hc, args.n_embd)
                arrays = {f'span{s}.L{l}.{p}': np.frombuffer(d, dtype='<f4').astype(np.float16)
                          for (s, l, p), d in vectors.items()}
                if not all(np.isfinite(v).all() for v in arrays.values()):
                    raise ValueError('FP16 archival overflow')
                tmp = target.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez(f, **arrays)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, target)
                atomic_json(record_path, {'item': item, 'item_sha256': item_sha,
                                          'npz_sha256': digest(target),
                                          'prompt_tokens': prompt_tokens,
                                          'decision_pos': decision_pos,
                                          'prompt_version': PROMPT_VERSION})
                done += 1
                print(json.dumps({'completed': done, 'split': item['split'],
                                  'modality': item['modality'], 'tokens': prompt_tokens}), flush=True)
            if args.limit and done >= args.limit:
                break


if __name__ == '__main__':
    main()
