"""Multimodal decision readout via the messages path of /v1/latent.

Text decisions use `latent_ids` (client-tokenised, exact spans). Images and
audio expand server-side: one `< |image_pad|>` (image) or AUDIO_SLOT_MARK
(audio) placeholder token becomes the media's token run, whose length the
client does not know a priori. Extraction is therefore two-step:

  1. POST the messages with taps only -> prompt_tokens (expanded length)
     and the decision position.
  2. Recompute every span in expanded coordinates
     (shift = media_len - 1 for everything after the placeholder) and
     POST again with latent_spans + latent_pool.

The second request's decision position is re-validated against step 1, so
a rendering mismatch fails loudly instead of silently shifting spans.
Segments use the same span/layer/pool keys as text extraction, so the
existing Head and train.py work unchanged.
"""
import base64
import json
import urllib.request

from .common import identity
from .readout import layers_of, validate_response

IMAGE_PLACEHOLDER = '< |image_pad|>'
AUDIO_PLACEHOLDER = '\U000F0E0F\U000F0E0E\U000F0E0F'


def media_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


def mime_of(path):
    if path.lower().endswith(('.jpg', '.jpeg')):
        return 'image/jpeg'
    if path.lower().endswith('.png'):
        return 'image/png'
    if path.lower().endswith('.wav'):
        return 'audio/wav'
    if path.lower().endswith('.mp3'):
        return 'audio/mpeg'
    raise ValueError('unsupported media extension: ' + path)


def _text_body(item):
    return (('### State:\n' + item['text'] + '\n\n### Questions:\n') if item.get('text') else '') \
        + item['question'] + '\n' \
        + ''.join('   - ' + opt + ': ' + item['crit'][opt] + '\n' for opt in item['options'])


def build_mm(item, tok, tpl, layers='19,24,29,34,-1', max_tokens=262144):
    """Render the decision prompt.

    Image: placeholder space (media = one token); spans shift by the
    server-side expansion, recovered from a step-1 prompt_tokens probe.
    Audio: pure text space (audio rides a side channel and contributes
    no prompt tokens; the server drops the final token, so the decision
    span comes from the step-1 probe). Returns
    (messages, ids, spans, placeholder_pos) - placeholder_pos is None
    for audio.
    """
    layers_of(layers)
    sentinel = '\0JEV_V2_SENTINEL\0'
    rendered = tpl.render([{'role': 'user', 'content': sentinel}],
                          add_generation_prompt=True, enable_thinking=False)
    if rendered.count(sentinel) != 1:
        raise ValueError('template must contain sentinel once')
    prefix, suffix = rendered.split(sentinel)
    ids, spans = [], []
    def add(text, span=False):
        encoded = tok.encode(text, parse_special=True)
        if span:
            if not encoded:
                raise ValueError('empty span')
            spans.append([len(ids), len(ids) + len(encoded)])
        ids.extend(encoded)
    placeholder_pos = None
    media_span = None
    add(prefix)
    if item['modality'] == 'image':
        placeholder_pos = len(ids)
        media_span = [len(ids), len(ids) + 1]
        add(IMAGE_PLACEHOLDER)
    elif item['modality'] == 'audio':
        placeholder_pos = len(ids)
        media_span = [len(ids), len(ids) + len(tok.encode(AUDIO_PLACEHOLDER, parse_special=True))]
        add(AUDIO_PLACEHOLDER)
    if item.get('text'):
        add('### State:\n' + item['text'] + '\n\n### Questions:\n')
    add(item['question'] + '\n', True)
    for opt in item['options']:
        add('   - ' + opt + ': ' + item['crit'][opt] + '\n', True)
    before = len(ids)
    add(suffix)
    if len(ids) <= before:
        raise ValueError('missing assistant generation suffix')
    spans.append([len(ids) - 1, len(ids)])
    messages = [{'role': 'user', 'content': [
        {'type': 'image_url' if item['modality'] == 'image' else 'audio_url',
         ('image_url' if item['modality'] == 'image' else 'audio_url'):
             {'url': f"data:{mime_of(item['media_path'])};base64,{media_b64(item['media_path'])}"}},
        {'type': 'text', 'text': _text_body(item)},
    ]}]
    return messages, ids, spans, media_span


def _post(base, req, timeout=300):
    request = urllib.request.Request(base + '/v1/latent', data=json.dumps(req).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def extract_mm(item, tok, tpl, base, layers='19,24,29,34,-1', hc=4, n_embd=2048):
    """Two-step multimodal readout; returns (vectors, prompt_tokens, decision_pos0)."""
    messages, ids, spans_ph, media_span = build_mm(item, tok, tpl, layers)
    step1 = _post(base, {'messages': messages, 'latent_taps': layers, 'latent_backend': 'fast'})
    if step1.get('contract_version') != 'jev-readout-v2':
        raise ValueError('multimodal readout contract mismatch')
    if step1.get('hc') != hc or step1.get('n_embd') != n_embd:
        raise ValueError('backbone geometry mismatch')
    prompt_tokens = step1['prompt_tokens']
    # The media placeholder span expands to media_len real tokens;
    # everything after it shifts by media_len - span_len.
    media_len = prompt_tokens - len(ids) + (media_span[1] - media_span[0])
    if media_len < 1:
        raise ValueError('media expansion length is not positive')
    decision_pos = (len(ids) - 1) + (media_len - (media_span[1] - media_span[0]))
    if not step1.get('segments') or step1['segments'][0].get('pos0') != decision_pos:
        raise ValueError('step-1 decision position does not match reconstructed expansion')
    shift = media_len - (media_span[1] - media_span[0])
    spans = [[a + shift if a >= media_span[1] else a, b + shift if b >= media_span[1] else b] for a, b in spans_ph]
    if item['modality'] == 'audio':
        # Audio pitch/duration signal lives on the audio tokens themselves:
        # text spans are ~identical across media. Replace the question span
        # with the expanded media span (first slot, options/decision slots
        # keep their Head layout). The question text stays in the prompt
        # and still conditions attention.
        spans = [[media_span[0], media_span[0] + media_len]] + spans[1:]
        spans[-1] = [decision_pos, decision_pos + 1]
    step2 = _post(base, {'messages': messages, 'latent_taps': layers,
                         'latent_spans': spans, 'latent_pool': 'last,mean',
                         'latent_backend': 'fast'})
    # validate_response expects a request with latent_ids; the expanded
    # coordinates are what the server indexed, so validate against a
    # synthetic request whose latent_ids length equals prompt_tokens.
    check_req = {'latent_ids': [0] * prompt_tokens, 'latent_taps': layers, 'latent_spans': spans}
    arrays = validate_response(step2, check_req, hc=hc, n_embd=n_embd)
    return arrays, prompt_tokens, decision_pos
