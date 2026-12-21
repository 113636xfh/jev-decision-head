"""Build transcription-matching items at scale from a transcript manifest.

Manifest rows carry audio_path + text_path (ground-truth transcript).
Training clips are sampled deterministically from the train manifest;
dev/test come from the validation manifest split by clip hash, so the
evaluation pool never overlaps training audio. Distractors are other
clips' transcripts in the same language group with similar length.
"""
import argparse
import hashlib
import json
import os
from collections import Counter


def h01(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-manifest', required=True)
    ap.add_argument('--val-manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-train', type=int, default=1000)
    ap.add_argument('--n-options', type=int, default=4)
    args = ap.parse_args()

    def load(path):
        pool = []
        for line in open(path, encoding='utf-8'):
            r = json.loads(line)
            if not (os.path.exists(r['audio_path']) and os.path.exists(r['text_path'])):
                continue
            text = open(r['text_path'], encoding='utf-8').read().strip()
            if text:
                pool.append({'clip': r['id'], 'path': r['audio_path'],
                             'text': text, 'lang': r.get('group', '?'),
                             'seconds': r.get('duration_sec', 0)})
        return pool

    train_pool = load(args.train_manifest)
    val_pool = load(args.val_manifest)
    print(f'pools: train={len(train_pool)} val={len(val_pool)}')
    train_pool.sort(key=lambda p: h01('audio-scale-v1|' + p['clip']))
    train_pool = train_pool[:args.n_train]

    def emit(p, split, pool):
        cands = [q for q in pool
                 if q['clip'] != p['clip'] and q['lang'] == p['lang']
                 and 0.5 * len(p['text']) <= len(q['text']) <= 2.0 * len(p['text'])]
        cands.sort(key=lambda q: (abs(len(q['text']) - len(p['text'])), q['clip']))
        distractors = [q['text'] for q in cands[:args.n_options - 1]]
        if len(distractors) < args.n_options - 1:
            return None
        options = [p['text']] + distractors
        options.sort(key=lambda o: h01(f'shuffle|{p["clip"]}|{o}'))
        return {'schema': 'jev-v2.1', 'uid': f'mm-audio-scale-{p["clip"]}',
                'group_id': p['clip'], 'component': p['clip'],
                'split': split, 'modality': 'audio',
                'media_path': p['path'], 'text': '',
                'question': 'Which of the following transcripts matches the spoken audio?',
                'options': options, 'crit': {o: o for o in options},
                'gold': p['text'],
                'target': [1.0 if o == p['text'] else 0.0 for o in options]}

    rows = []
    for p in train_pool:
        row = emit(p, 'train', train_pool)
        if row:
            rows.append(row)
    for p in val_pool:
        split = 'dev' if h01('audio-scale-val|' + p['clip']) < 0.5 else 'test'
        row = emit(p, split, val_pool + train_pool)
        if row:
            rows.append(row)
    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'written': len(rows), 'splits': dict(Counter(r['split'] for r in rows))}))


if __name__ == '__main__':
    main()
