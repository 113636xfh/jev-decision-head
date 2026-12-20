"""Packed decision extraction: N items in one prefill window.

Builds one packed prompt from N text items (each rendered exactly as
jev.readout.build does, concatenated), sends a single /v1/latent
request with `latent_segments` partitioning the prompt and the union of
all spans, then splits the returned segments back per item. Feature
vectors must match single-item extraction (validated by
scripts/verify_packed.py); this client only repackages them.
"""
import json
import urllib.request

from .readout import build, validate_response


def pack(items, tok, tpl, layers='19,24,29,34,-1', max_tokens=262144):
    """Return (request, item_spans) where item_spans[i] is the list of
    (global_span_index, local_span_index) pairs for item i."""
    ids, spans, segments, item_spans = [], [], [], []
    for item in items:
        req = build(item, tok, tpl, layers, max_tokens)
        seg_start = len(ids)
        ids.extend(req['latent_ids'])
        local = []
        for j, sp in enumerate(req['latent_spans']):
            local.append((len(spans), j))
            spans.append([sp[0] + seg_start, sp[1] + seg_start])
        item_spans.append(local)
        segments.append([seg_start, len(ids)])
    request = {'latent_ids': ids, 'latent_taps': layers,
               'latent_spans': spans, 'latent_pool': 'last,mean',
               'latent_segments': ','.join(f'{a}:{b}' for a, b in segments),
               'latent_backend': 'fast'}
    return request, item_spans


def _post(base, req, timeout=600):
    request = urllib.request.Request(base + '/v1/latent', data=json.dumps(req).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def extract_packed(items, tok, tpl, base, layers='19,24,29,34,-1', hc=4, n_embd=2048,
                   max_segments=12):
    """Extract features for a batch of items via packed requests.

    Items are chunked into groups of at most `max_segments` per request:
    the engine allocates one SessionState per segment and the GPU0
    headroom fits roughly 16, so 12 keeps a safety margin. Returns a
    list of per-item dicts keyed like readout.validate_response:
    {(local_span, layer, pool): base64_bytes}. The decision span is the
    last local span, matching single-item extraction.
    """
    out = []
    for start in range(0, len(items), max_segments):
        chunk = items[start:start + max_segments]
        request, item_spans = pack(chunk, tok, tpl, layers)
        blob = _post(base, request)
        if blob.get('contract_version') != 'jev-readout-v2':
            raise ValueError('packed readout contract mismatch')
        arrays = validate_response(blob, request, hc=hc, n_embd=n_embd)
        for local in item_spans:
            remap = {global_idx: local_idx for global_idx, local_idx in local}
            per_item = {}
            for (global_idx, layer, pool), data in arrays.items():
                if global_idx in remap:
                    per_item[(remap[global_idx], layer, pool)] = data
            out.append(per_item)
    return out
