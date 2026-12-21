# Qwen4-35B-A3B adaptation (text baseline)

The shipped head in this repository is trained on `Qwen3.8-Flash-Next-GSQ-RCO
IQ3_S` (48 layers, `n_embd` 2560, hc 4). This note records the first
Qwen4-35B-A3B port, done by reusing the same method (single forward pass,
multi-layer taps, span last/mean pooling, 13.19 M-parameter head) on the
Strata-vjp-merged engine instead of the pinned 0.1.44.1 build.

## Backbone geometry

| | Qwen3.8 (shipped) | Qwen4-35B-A3B-UD-Q4_K_XL |
|---|---|---|
| layers | 48 | 40 |
| `n_embd` | 2560 | 2048 |
| hc (residual streams) | 4 | 4 |
| service | Strata 0.1.44.1, `patches/0001` | Strata-vjp-merged `build-q4lite/strata`, `/v1/latent` already present |

Head layers rescaled proportionally from `[23,29,35,41,-1]` to
`[19,24,29,34,-1]` (see `jev/backbones/qwen4-35b-a3b.json`). Smoke
extractions archive only these five layers; the Qwen3.8 archive kept a
sixth layer for ablations.

## Serving configuration (e5)

`Strata-vjp-merged/configs/2gpu-gpu01-jev.json`, derived from `2gpu.json`:

- `gpu: [0, 1]` (was `[2, 0]`); `vision.cuda_device: 1`; audio encoder
  `device: cuda:1` (added from `strata-e5-tuned-optimal.json`); launch with
  `CUDA_VISIBLE_DEVICES=0,1`.
- `latent_n_layers: 40` (required by `_latent`; without it every tap
  request fails with "latent layer geometry is unknown").
- `--vram-reserve-mib` / `--vram-reserve-later-mib`: 2048 (was 256) so
  head training can run on GPU1's headroom. Inference leaves ~2.2 GiB
  free per card; training runs with `CUDA_VISIBLE_DEVICES=1 --device cuda:0`
  (single visible device, remapped). CPU training is not used.

Verified readout contract on this build: `hc=4`, `n_embd=2048`,
`contract_version=jev-readout-v2`, `readout_backend=batched-prefill`,
segment bytes `4*2048*4`.

## Code changes

- `jev/extract.py`: `--hc` / `--n-embd` / `--tokenizer-dir` / `--module-dir`;
  `--qwen4-smoke` (skips the 0.1.41 acceptance gate and full weight
  fingerprint, requires `--model-artifact`, caps at 512 items; still
  enforces `jev-readout-v2` and batched-prefill).
- `jev/train.py`: single-visible-device GPU training gate (was pinned to
  `CUDA_VISIBLE_DEVICES=3`); train+dev mandatory, other splits optional;
  `metadata.family` no longer required.
- `jev/selfcheck.py`: norm shape uses `geometry['hc']`.
- `scripts/make_jevbench_items.py`: public-231 → jev-v2.1 items, split by
  component (group), never by individual task.

## Baseline result (smoke, not a benchmark claim)

Public-231 only: 146 train / 85 dev (component split, seed fixed).
Extracted with `--layers 19,24,29,34,-1`, trained on GPU1, 8 epochs,
early stop on dev NLL. Best checkpoint (epoch 1):

- dev: **61/85 = 71.8%**, NLL 0.526, Brier 0.310

This proves the pipeline end to end (live tokenizer → multi-layer readout
→ head → dev evaluation) on Qwen4-35B. It is not comparable to the
85.71% shipped result, which used ~23.7k training items on Qwen3.8.

## Multimodal (done as pipeline; audio encoder-limited)

`jev/mm.py` + `jev/mm_extract.py` extract the same span/layer/pool
shard format through the `/v1/latent` messages path, using a two-step
span reconstruction (step 1: taps only, recover the media expansion
length from `prompt_tokens`; step 2: expanded `latent_spans`).

- **Image**: works. Synthetic PIL cards (word/shape/count, verifiable
  gold): dev 25/25, test 15/15 - a pipeline proof only; the cards are
  trivially separable.
- **Audio**: the pipeline works after a one-line server fix
  (`_latent` must call `openai_to_messages(req, audio=True)`; without
  it, audio parts are silently dropped). But the AuT speech encoder
  does not perceive pure tones (generation answers "High" for a 220 Hz
  tone too), and tone-based readouts are ~identical across pitches, so
  tone decision accuracy is encoder-limited, not a readout bug. Real
  speech decision data is needed to validate the audio head.

Audio spans use the expanded media span in the first ("question") slot
of the Head layout; option and decision slots are unchanged.

Real-speech validation (omni-label-100, machine-draft transcripts,
55 transcription-matching items, 4 options): the head scores 0/10 dev
and 2/12 test (chance 25%). A controlled probe shows why: swapping the
audio for a different clip moves the decision-span vector by
cos 0.99-0.999, while swapping the text prompt drops it to 0.75-0.88,
and a "transcribe first" prompt does not help. The text-span readout
is therefore essentially audio-blind in this path (audio rides a side
channel and contributes no prompt tokens), even though generation
transcribes the same clips near-verbatim. Audio decision heads need
either latent spans over audio token positions (engine work) or a
generation-mediated two-stage decision; neither is in place.

## Speed

Extraction is engine-bound: tap readouts take the engine exclusively
(`latent_lease`), so client parallelism does not help. Smoke rate was
~1.1 s/item (short) to ~4.3 s/item (3.5k tokens). The only client-side
saving taken was archiving five head layers instead of six.
