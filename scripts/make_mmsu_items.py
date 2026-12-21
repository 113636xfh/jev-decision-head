"""Build Jev audio items from the MMSU parquet shards.

Options are the non-empty choice_a..d fields, gold is answer_gt.
Splits are by clip hash (train 80% / dev 10% / test 10%); each clip is
its own component so train.py's component guard holds.
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import pyarrow.parquet as pq


def h01(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet-glob', default='/home/xfh/audio_benchmarks/MMSU/data/*.parquet')
    ap.add_argument('--audio-dir', default='/home/xfh/audio_benchmarks/MMSU/audio')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    table = pq.read_table(args.parquet_glob)
    rows = []
    for r in table.to_pylist():
        path = os.path.join(args.audio_dir, r['id'] + '.wav')
        if not os.path.exists(path):
            continue
        options = [r[k] for k in ('choice_a', 'choice_b', 'choice_c', 'choice_d') if r.get(k)]
        if len(options) < 2 or r['answer_gt'] not in options:
            continue
        h = h01('mmsu-v1|' + r['id'])
        split = 'dev' if h < 0.10 else ('test' if h < 0.20 else 'train')
        rows.append({'schema': 'jev-v2.1', 'uid': f'mmsu-{r["id"]}',
                     'group_id': r['id'], 'component': r['id'],
                     'split': split, 'modality': 'audio', 'media_path': path,
                     'text': '', 'question': r['question'], 'options': options,
                     'crit': {o: o for o in options}, 'gold': r['answer_gt'],
                     'target': [1.0 if o == r['answer_gt'] else 0.0 for o in options],
                     'task': r['task_name']})
    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'written': len(rows), 'splits': dict(Counter(r['split'] for r in rows))}))


if __name__ == '__main__':
    main()
