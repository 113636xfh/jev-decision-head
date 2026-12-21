"""Build real-speech transcription-matching items from omni-label-100.

Each item shows one audio clip and asks which candidate transcript
matches the spoken audio. The gold transcript comes from the
machine-draft annotations (Qwen3-Omni teacher, unreviewed) - this is a
pilot validation of the audio readout, not a gold-standard benchmark.
Distractors are other clips' transcripts in the same language with
similar length. Splits are by clip hash; each clip is its own
component so train.py's component guard holds.
"""
import argparse
import hashlib
import json
import os
from collections import Counter


def h01(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_for(clip_id):
    h = h01('mm-audio-real-v1|' + clip_id)
    if h < 0.20:
        return 'dev'
    if h < 0.40:
        return 'test'
    return 'train'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--annotations', default='/mnt/hdd2/Small-audio_encoder/pilots/omni-label-100-20261024/annotations.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-options', type=int, default=4)
    args = ap.parse_args()

    pool = []
    for line in open(args.annotations, encoding='utf-8'):
        r = json.loads(line)
        text = None
        for seg in r.get('segments', []):
            if seg.get('kind') == 'speech' and seg.get('transcript', {}).get('text'):
                text = seg['transcript']['text'].strip()
                break
        if not text or not os.path.exists(r['audio']['path']):
            continue
        lang = r.get('language')
        lang = lang[0] if isinstance(lang, list) and lang else (str(lang) if lang else '?')
        lang_key = 'zh' if lang.startswith('zh') else lang
        pool.append({'clip': r['audio_id'], 'path': r['audio']['path'],
                     'text': text, 'lang': lang_key, 'seconds': r['audio']['duration_sec']})
    print(f'pool: {len(pool)} clips with transcripts, '
          f'languages: {dict(Counter(p["lang"] for p in pool))}')

    rows = []
    for p in pool:
        cands = [q for q in pool
                 if q['clip'] != p['clip'] and q['lang'] == p['lang']
                 and 0.5 * len(p['text']) <= len(q['text']) <= 2.0 * len(p['text'])]
        cands.sort(key=lambda q: (abs(len(q['text']) - len(p['text'])), q['clip']))
        distractors = [q['text'] for q in cands[:args.n_options - 1]]
        if len(distractors) < args.n_options - 1:
            continue
        options = [p['text']] + distractors
        # deterministic shuffle by clip hash
        options.sort(key=lambda o: h01(f'shuffle|{p["clip"]}|{o}'))
        rows.append({'schema': 'jev-v2.1', 'uid': f'mm-audio-real-{p["clip"]}',
                     'group_id': p['clip'], 'component': p['clip'],
                     'split': split_for(p['clip']), 'modality': 'audio',
                     'media_path': p['path'], 'text': '',
                     'question': 'Which of the following transcripts matches the spoken audio?',
                     'options': options, 'crit': {o: o for o in options},
                     'gold': p['text'],
                     'target': [1.0 if o == p['text'] else 0.0 for o in options]})
    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'written': len(rows), 'splits': dict(Counter(r['split'] for r in rows))}))


if __name__ == '__main__':
    main()
