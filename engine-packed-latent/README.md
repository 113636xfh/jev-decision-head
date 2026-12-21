# Packed-latent engine optimization (Strata)

The six commits below implement the segment-isolated packed prefill used
by `jev/packed.py` and `scripts/packed_extract.py`: many decision prompts
are packed into one long prefill window, with per-segment sessions
isolating causal attention, GDN recurrence, QSA indexer state, and PLE
n-gram history, and the decision readout is taken at the end of each
segment via `on_layer` hooks. The backbone is not modified.

These patches were developed on the E5 Strata tree
(`/home/xfh/strata/Strata-vjp-merged`, branch `merge/studio-vjp-prod`)
against the Qwen4-35B-A3B GGUF. They are vendored here as
`format-patch` output because this repository does not carry the Strata
source tree; apply them in order on a matching Strata checkout:

```bash
git am engine-packed-latent/patches/*.patch
```

## Commit series

| # | Commit | Scope |
|---|---|---|
| 0001 | `d2a7a6985` | Design doc for segment-isolated packed prefill |
| 0002 | `d582d7549` | `latseg=` protocol parsing, validation, server forwarding |
| 0003 | `0162e90e6` | `run_multi` routing with per-segment sessions and `on_layer` hooks |
| 0004 | `f0e67336d` | lend/refill expert-cache lifecycle, deferred-write hook, WMMA grouped tiles |
| 0005 | `99e97fc96` | State-only sessions (GDN/QSA/PLE state only, no scratch arenas) and per-phase timing |
| 0006 | `9d62035d9` | Server-side logging of `lend_ms`/`run_ms`/`refill_ms` |

## Measured effect (E5, 4× V100-SXM2, GPU0-only, expert-cache 1500)

- 32 segments / ~18K tokens per request, ~1716 tok/s end-to-end,
  0.21–0.33 s per decision packed average (not single-task latency).
- 64 segments do not fit: per-segment GDN state is ~71 MiB and the
  super-chunk workspace exceeds the remaining VRAM.
- Packed features are numerically close to single-item extraction
  (median abs diff ~0.04) and a head trained on packed features scored
  dev 87.1% / OOD 87.6% on Open-Jev.

Session: `01a2933e-c7bc-717d-a7d2-0ede2e23a3a5`.
