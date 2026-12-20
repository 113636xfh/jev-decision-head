"""Generate synthetic, verifiable image decision tasks for the multimodal head.

Cards are rendered with PIL (word cards, shape cards, count cards); the
gold answer is a function of the generation parameters, so no human or
model labelling is involved. Splits are by template family (component),
never by individual item. Media files are written next to the items
file; items carry `modality: image` and an absolute `media_path`.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WORDS = ['CAT', 'DOG', 'BIRD', 'FISH', 'HORSE', 'SNAKE', 'LION', 'TIGER',
         'APPLE', 'HOUSE', 'TREE', 'BOOK', 'CHAIR', 'CLOCK', 'RIVER', 'MOUNTAIN']
COLORS = {'red': (220, 40, 40), 'blue': (40, 80, 220), 'green': (30, 160, 60),
          'yellow': (230, 190, 30), 'purple': (140, 60, 190)}
SHAPES = ['circle', 'square', 'triangle']


def font(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def split_for(component, dev_frac=0.25, test_frac=0.2):
    h = int(hashlib.sha256(('mm-image-v1|' + component).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < dev_frac:
        return 'dev'
    if h < dev_frac + test_frac:
        return 'test'
    return 'train'


def draw_word(path, word, color_name):
    img = Image.new('RGB', (640, 480), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.text((320, 240), word, font=font(110), fill=COLORS[color_name], anchor='mm')
    img.save(path)


def draw_shape(path, shape, color_name):
    img = Image.new('RGB', (640, 480), (245, 245, 245))
    d = ImageDraw.Draw(img)
    c = COLORS[color_name]
    if shape == 'circle':
        d.ellipse([170, 90, 470, 390], fill=c)
    elif shape == 'square':
        d.rectangle([170, 90, 470, 390], fill=c)
    else:
        d.polygon([(320, 80), (480, 400), (160, 400)], fill=c)
    img.save(path)


def draw_count(path, n, color_name):
    img = Image.new('RGB', (640, 480), (245, 245, 245))
    d = ImageDraw.Draw(img)
    c = COLORS[color_name]
    cols, rows = 5, 2
    for i in range(n):
        cx, cy = 110 + (i % cols) * 110, 130 + (i // cols) * 200
        d.ellipse([cx - 55, cy - 55, cx + 55, cy + 55], fill=c)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--per-family', type=int, default=40)
    args = ap.parse_args()
    Path(args.img_dir).mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0

    def emit(family, question, options, gold, text=''):
        nonlocal idx
        idx += 1
        rows.append({'schema': 'jev-v2.1', 'uid': f'mm-image-{idx:05d}',
                     'group_id': family, 'component': family,
                     'split': split_for(family), 'modality': 'image',
                     'media_path': '', 'text': text, 'question': question,
                     'options': options, 'crit': {o: o for o in options},
                     'gold': gold, 'target': [1.0 if o == gold else 0.0 for o in options]})

    # Word choice: which word is shown (4 options)
    for k in range(args.per_family):
        word = WORDS[k % len(WORDS)]
        others = [w for w in WORDS if w != word]
        opts = [word] + sorted(others[:3])
        path = f'{args.img_dir}/word_{k}.png'
        draw_word(path, word, list(COLORS)[k % len(COLORS)])
        emit(f'word-choice/{word}', 'Which word is shown on the card?', opts, word)
        rows[-1]['media_path'] = path
    # Yes/no: is this word shown?
    for k in range(args.per_family):
        word = WORDS[k % len(WORDS)]
        shown = WORDS[(k + 3) % len(WORDS)] if k % 2 else word
        path = f'{args.img_dir}/wordyn_{k}.png'
        draw_word(path, shown, 'blue')
        emit(f'word-yesno/{word}', f'Is the word "{word}" shown on the card?', ['yes', 'no'],
             'yes' if shown == word else 'no')
        rows[-1]['media_path'] = path
    # Shape + color choice
    for k in range(args.per_family):
        shape = SHAPES[k % len(SHAPES)]
        color = list(COLORS)[k % len(COLORS)]
        path = f'{args.img_dir}/shape_{k}.png'
        draw_shape(path, shape, color)
        opts = [f'{shape} ({color})'] + [f'{SHAPES[(k + 1) % 3]} ({list(COLORS)[(k + 1) % 5]})',
                                         f'{shape} ({list(COLORS)[(k + 2) % 5]})']
        emit(f'shape-choice/{shape}-{color}', 'Which shape and colour is shown?', opts, opts[0])
        rows[-1]['media_path'] = path
    # Count yes/no
    for k in range(args.per_family):
        n = 1 + (k % 8)
        path = f'{args.img_dir}/count_{k}.png'
        draw_count(path, n, 'red')
        ask = 1 + ((k + 2) % 8)
        emit(f'count-yesno/{n}', f'Are there exactly {ask} red circles on the card?', ['yes', 'no'],
             'yes' if n == ask else 'no')
        rows[-1]['media_path'] = path

    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    from collections import Counter
    print(json.dumps({'written': len(rows), 'splits': dict(Counter(r['split'] for r in rows))}, indent=1))


if __name__ == '__main__':
    main()
