# Audio latent fix (Strata)

One-commit server fix: `_latent` called `svc.prepare()` only when an
image was present, so audio-only latent requests rendered the audio as
a bare slot placeholder - no expansion, no embeddings, and every span
was bit-identical across different clips. Calling `prepare()` for
audio too expands the audio into pad tokens with embeddings attached,
which the latent run already consumes.

Apply on a matching Strata checkout:

```bash
git am engine-audio-latent/patches/*.patch
```

Source: Strata-vjp-merged `merge/studio-vjp-prod`, commit
`7c2c230a1`. Effect on real-speech transcription matching: head
dev 0/10 -> 8/10, test 2/12 -> 12/12.

Session: `01a2933e-c7bc-717d-a7d2-0ede2e23a3a5`.
