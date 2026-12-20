"""Generate synthetic, verifiable audio decision tasks.

Pure tones and silence are rendered as WAV files; the gold answer is a
function of the generation parameters (frequency / duration / presence).
This validates the audio readout -> head pipeline end to end. It does
not measure speech understanding - see docs/QWEN4.md.
"""
import argparse
import hashlib
import json
import math
import struct
import wave
from pathlib import Path

PITCHES = {'low': 220, 'mid': 440, 'high': 880}


def write_tone(path, freq, seconds, sr=16000, amp=12000):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = b''.join(struct.pack('<h', int(amp * math.sin(2 * math.pi * freq * i / sr)))
                          for i in range(int(sr * seconds)))
        w.writeframes(frames)


def write_silence(path, seconds, sr=16000):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b'\x00\x00' * int(sr * seconds))


def split_for(component, dev_frac=0.25, test_frac=0.2):
    h = int(hashlib.sha256(('mm-audio-v1|' + component).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < dev_frac:
        return 'dev'
    if h < dev_frac + test_frac:
        return 'test'
    return 'train'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--wav-dir', required=True)
    ap.add_argument('--per-family', type=int, default=20)
    args = ap.parse_args()
    Path(args.wav_dir).mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0

    def emit(family, question, options, gold, media_path, text=''):
        nonlocal idx
        idx += 1
        rows.append({'schema': 'jev-v2.1', 'uid': f'mm-audio-{idx:05d}',
                     'group_id': family, 'component': family,
                     'split': split_for(family), 'modality': 'audio',
                     'media_path': str(media_path), 'text': text, 'question': question,
                     'options': options, 'crit': {o: o for o in options},
                     'gold': gold, 'target': [1.0 if o == gold else 0.0 for o in options]})

    for k in range(args.per_family):
        name = list(PITCHES)[k % 3]
        path = f'{args.wav_dir}/pitch_{name}_{k}.wav'
        write_tone(path, PITCHES[name], 1.0)
        emit(f'pitch-choice/{name}', 'Which pitch is the tone?', ['low', 'mid', 'high'], name, path)
        emit(f'pitch-high/{name}', 'Is the tone high-pitched?', ['yes', 'no'], 'yes' if name == 'high' else 'no', path)
    for k in range(args.per_family):
        dur = 0.5 if k % 2 else 2.0
        path = f'{args.wav_dir}/dur_{dur}_{k}.wav'
        write_tone(path, 440, dur)
        emit(f'duration/{dur}', 'Is the tone longer than one second?', ['yes', 'no'], 'yes' if dur > 1 else 'no', path)
    for k in range(args.per_family):
        if k % 2:
            path = f'{args.wav_dir}/present_{k}.wav'
            write_tone(path, 440, 1.0)
            gold = 'yes'
        else:
            path = f'{args.wav_dir}/silence_{k}.wav'
            write_silence(path, 1.0)
            gold = 'no'
        emit(f'presence/{gold}', 'Is there a tone in the audio?', ['yes', 'no'], gold, path)

    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    from collections import Counter
    print(json.dumps({'written': len(rows), 'splits': dict(Counter(r['split'] for r in rows))}, indent=1))


if __name__ == '__main__':
    main()
