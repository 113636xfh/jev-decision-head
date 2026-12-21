"""Write a train.py-compatible manifest.json for a packed_extract output
directory, mirroring the single-extraction contract fields (hashes of the
current server/engine/config) and marking compute_backend as packed.
"""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--items', required=True)
    ap.add_argument('--template', default='/home/xfh/jev-qwen4-smoke2/manifest.json')
    ap.add_argument('--server-file', required=True)
    ap.add_argument('--engine-file', required=True)
    ap.add_argument('--model-config', required=True)
    args = ap.parse_args()

    m = json.load(open(args.template, encoding='utf-8'))
    m['input_sha256'] = digest(args.items)
    m['server_sha256'] = digest(args.server_file)
    m['engine_sha256'] = digest(args.engine_file)
    m['model_config_sha256'] = digest(args.model_config)
    m['qwen4_smoke'] = True
    m['compute_backend'] = 'packed-prefill-run-multi'
    json.dump(m, open(Path(args.out) / 'manifest.json', 'w'), indent=1)
    print('manifest written to', Path(args.out) / 'manifest.json')


if __name__ == '__main__':
    main()
