"""Letter-logit baseline: single-token logprobs for A/B/C/D... answers.

No generation beyond one token: the prompt ends at "Answer:" and the
logprobs of the first generated token are scored over letter tokens.
Compares the backbone's direct letter choice against the decision head.
"""
import argparse
import json
import urllib.request

LETTERS = "ABCDEFGH"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--split', default='dev')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--base', default='http://127.0.0.1:8100')
    ap.add_argument('--model', default='qwen4-35b')
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items, encoding='utf-8')
             if json.loads(l)['split'] == args.split][:args.n]
    correct = 0
    done = 0
    for item in items:
        opts = item['options']
        if len(opts) > len(LETTERS):
            continue
        prompt = (
            "Answer the question by choosing one option. Reply with ONLY one letter.\n"
            f"STATE:\n{item['text']}\nQUESTION:\n{item['question']}\nOPTIONS:\n"
            + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
            + "\nAnswer:"
        )
        payload = {
            'model': args.model,
            'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': 1,
            'temperature': 0,
            'logprobs': True,
            'top_logprobs': 10,
            'chat_template_kwargs': {'enable_thinking': False},
        }
        req = urllib.request.Request(
            args.base + '/v1/chat/completions',
            data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
        except Exception as e:
            print('skip', item['uid'], type(e).__name__, e)
            continue
        try:
            lp = data['choices'][0]['logprobs']['content'][0]['top_logprobs']
        except (KeyError, IndexError, TypeError):
            print('no logprobs', item['uid'])
            continue
        best, best_lp = None, float('-inf')
        for entry in lp:
            tok = entry['token'].strip()
            if len(tok) == 1 and tok in LETTERS[:len(opts)] and entry['logprob'] > best_lp:
                best, best_lp = LETTERS.index(tok), entry['logprob']
        if best is not None and best == opts.index(item['gold']):
            correct += 1
        done += 1
    print(f"letter-logit {args.split}: {correct}/{done} = {correct/done:.4f}" if done else 'no data')


if __name__ == '__main__':
    main()
