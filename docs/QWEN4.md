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
55 transcription-matching items, 4 options): initially the head
scored 0/10 dev and 2/12 test (chance 25%). A controlled probe
showed every span bit-identical across different clips except a ~1%
perturbation of the final token - because `_latent` only called
`svc.prepare()` for image requests, so audio-only latent requests
rendered the audio as a bare slot placeholder: no expansion, no
embeddings. One-line server fix (call `prepare()` for audio too,
commit `7c2c230a1` on the E5 VJP branch) makes prompt_tokens grow
with the audio (434 vs 302 tokens for 8.9 s vs 3.7 s clips) and the
media span differ strongly across clips (cos 0.80-0.93). Re-extracted
with the fix, the same head scores dev 8/10 and test 12/12. The
readout was never audio-blind; the latent path was dropping the
audio. Small pilot (n=10/12), teacher-labelled transcripts.

Large-scale follow-up (transcript5000 ground-truth manifests,
1000 train / 105 dev / 95 test, 4 options, same-language
length-matched distractors): dev 98.1% (NLL 0.039), test 95/95
(100%, NLL 0.002). The frozen-backbone head learns transcription
matching at scale once the readout actually receives the audio;
no backbone adaptation was needed for this task.

Professional-benchmark check (MMSU, spoken language understanding):
the transcript-matching head transfers zero-shot at 60% on dev
(n=100). Trained on 2,000 MMSU items: dev 67.0% / test 66.5%
(n=200), saturating at epoch 1-2; a larger head (d=1024, blocks=4)
reaches 66.0% / 65.5%. Qwen-Audio-Jev reports 82.38% on MMSU after
jointly fine-tuning encoder, backbone and head on ~500k examples.
The bottleneck is representation adaptation, not head capacity.

## Speed

Extraction is engine-bound: tap readouts take the engine exclusively
(`latent_lease`), so client parallelism does not help. Smoke rate was
~1.1 s/item (short) to ~4.3 s/item (3.5k tokens). The only client-side
saving taken was archiving five head layers instead of six.
