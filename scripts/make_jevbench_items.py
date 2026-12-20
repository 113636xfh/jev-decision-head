"""Convert the frozen JevBench public-231 tasks into jev-v2.1 decision items.

Baseline/smoke use only: assigns a deterministic train/dev split by hashing the
task id (seed fixed), so a Qwen4 head can be trained end-to-end without the
formal 23k-item corpus. Gold is the expected label; target is one-hot over the
label_as_option rendering. Never use these splits for release claims.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jev.common import SCHEMA, canonical, digest
from jev.jevbench import build_item, load_tasks


def split_for(component, dev_fraction=0.35):
    # Split by component (task group), never by individual task: jev.train.collect
    # rejects a component appearing in two splits.
    h = int(hashlib.sha256(('qwen4-smoke-v1|' + component).encode()).hexdigest()[:8], 16)
    return 'dev' if h / 0xFFFFFFFF < dev_fraction else 'train'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='benchmarks/jevbench-public231/tasks.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dev-fraction', type=float, default=0.35)
    args = ap.parse_args()
    rows = []
    for task in load_tasks(args.tasks):
        item = build_item(task, 'label_as_option')
        gold = str(task['expected'])
        if gold not in item['options']:
            raise ValueError('expected label %r not among options for %s' % (gold, task['id']))
        target = [1.0 if opt == gold else 0.0 for opt in item['options']]
        rows.append({
            'schema': SCHEMA, 'uid': task['id'], 'group_id': task.get('group') or task['id'],
            'component': task.get('group') or task['id'],
            'split': split_for(task.get('group') or task['id'], args.dev_fraction),
            'text': item['text'], 'question': item['question'], 'options': item['options'],
            'crit': item['crit'], 'gold': gold, 'target': target,
        })
    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    counts = {s: sum(1 for r in rows if r['split'] == s) for s in ('train', 'dev')}
    print(json.dumps({'written': len(rows), 'sha256': digest(args.out), 'splits': counts}, indent=1))


if __name__ == '__main__':
    main()
