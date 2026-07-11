# gemma-f64-oracle

A self-contained C++ float64 CPU reference implementation ("oracle") of the
**Gemma 4 family** (text path), for refereeing other implementations by
logit diffing — GPU ports, faster CPU kernels, quantized runtimes.

Verified checkpoints: **gemma-4-31B-it**, **gemma-4-12B** (Gemma4Unified),
**gemma-4-E2B / E4B** (per-layer embeddings, KV-shared layers, double-wide MLP),
**gemma-4-26B-A4B** (MoE: 128 experts, top-8). Feature coverage: dual head dims,
`attention_k_eq_v`, sliding/full layer mix, partial "proportional" RoPE,
`layer_scalar`, logit softcap, PLE, KV sharing, double-wide MLP, MoE routing,
**MTP assistant drafting** (`--mtp`), **vision** (`--mm-inputs`: SigLIP-style tower
and the 12B's encoder-free embedder, all three multimodal mask regimes), and
**audio** (`--audio-inputs`: the USM conformer on E2B/E4B and the 12B's
encoder-free path). Preprocessing (tokenizer, image processor, feature extractor)
stays in canonical HF tooling; the oracle consumes their outputs.

- **Pure IEEE f64 end to end.** BF16 checkpoint weights are converted exactly
  (bf16 ⊂ f64); every intermediate — norms, RoPE tables, attention softmax,
  activations, logit softcap — is computed in f64.
- **Bitwise deterministic and libm-free.** The binary imports no math-library
  functions (`nm -D` shows none): `exp/log/pow/sin/cos/tanh` are fixed-constant
  FDLIBM-derived implementations in `src/fmath.hpp` built from exactly-rounded
  IEEE ops only (+,−,×,÷, hardware sqrt/fma), ≤1 ulp for exp/sin/cos (measured
  against glibc; `make fmath-test`). Every reduction has a fixed order independent
  of thread count; compiled with `-ffp-contract=off`, no fast-math. Same inputs ⇒
  same bits on **any** IEEE-754 platform, independent of glibc/SLEEF versions.
- **No dependencies.** Local HuggingFace cache resolver, safetensors mmap reader
  and JSON parser are built in (~2 kLOC total). Weights stay mmapped in bf16;
  ~62 GB of page cache is enough for the 31B — no 248 GB f64 materialization.
- **Verified against HF transformers** op for op — see `VERIFICATION.md` for the
  methodology and measured numbers, and `ARCHITECTURE.md` for the line-referenced
  spec of everything the model computes.

## Build

```sh
make          # g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp
```

## Run

```sh
# token ids in → logits out (f64 [T, V] row-major in logits.bin)
./gemma4-oracle --model google/gemma-4-31B-it --ids 2,105,2364,107 --out out/run1

# resolve ids from a file; dump per-layer hidden states; pin threads
./gemma4-oracle --model google/gemma-4-31B-it --ids out/ids.txt \
    --out out/run2 --dump-hidden --threads 32
```

```sh
# MTP drafting oracle: backbone prefill + N greedy draft steps via the -assistant
# model (all-KV-shared MTP head). Writes out/run3/mtp/{logits.bin [N,V], meta.json
# with draft_tokens} alongside the usual backbone dumps.
./gemma4-oracle --model google/gemma-4-31B-it --mtp google/gemma-4-31B-it-assistant \
    --ids out/ids.txt --out out/run3 --draft 8

# BF16 execution semantics (the referee target for GPU/accelerator ports, which
# are bf16/f16-native): storage-dtype values at every point stock HF materializes
# a tensor, exact f64 arithmetic in between — verified BITWISE against a rounding-
# instrumented HF reference across the whole family + MTP + vision + audio.
# --attn flash skips the eager materialization of attention scores/probs (fused-
# kernel semantics). --dtype f16 uses the same machinery.
./gemma4-oracle --model google/gemma-4-31B-it --ids out/ids.txt \
    --out out/run4 --dtype bf16
```

`--model` accepts a snapshot directory or a repo id resolved through the local
HF cache (`$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`,
`refs/<revision>` → `snapshots/<commit>`; `--revision` selects a branch or a
40-hex commit). The oracle never touches the network.

Tokenization is done once, outside the oracle (ids are the interface —
exactly what you want when refereeing):

```sh
/home/muks/torch/bin/python py/encode_prompt.py --model google/gemma-4-31B-it \
    --prompt "Why is the sky blue?" --chat --out out/ids.txt
```

## Dump format

Each run writes into `--out`:

| file | contents |
|---|---|
| `logits.bin` | f64 `[T, vocab]` row-major, after the final softcap |
| `meta.json` | ids, shapes, model path |
| `hidden_XX.bin` | (with `--dump-hidden`) f64 `[T, hidden]`: `00` = scaled embedding, `i+1` = output of decoder layer `i` (i < L−1), `L` = final-norm output — the same indexing HF's `output_hidden_states=True` produces, so layers align 1:1 |

## Refereeing another implementation

1. Encode the prompt once with `encode_prompt.py`; feed the same ids to both.
2. Have the candidate dump logits in the same trivial format (f64 `[T,V]` + meta).
3. `python py/diff_logits.py out/oracle out/candidate` → max/mean abs diff,
   relative diff, per-position argmax agreement, top-k overlap; with hidden
   dumps on both sides it also prints the per-layer divergence table, which
   localizes the first broken layer immediately.

Python tooling (uses the `/home/muks/torch` env):

| script | purpose |
|---|---|
| `py/ref_forward.py` | HF-transformers f64 forward: `--load full` (tiny) or `--load streamed` (31B, weights materialized layer-by-layer); `--pure` lifts HF's three hard-coded f32 casts to f64; `--dtype bf16\|f16` runs stock torch in that dtype, or (with `--pure`) the rounding-instrumented reference the oracle's `--dtype` is gated against |
| `py/make_tiny.py` | tiny random Gemma4 checkpoint exercising every 31B feature |
| `py/diff_logits.py` | compare two dump dirs |
| `py/diff_lp.py` | compare two low-precision dump dirs: ulp distances in the storage grid, argmax agreement, per-layer flip tables |
| `py/probe_bf16.py` | measures the torch bf16/f16 semantics the oracle replicates (cast chains, per-op materialization, gelu kernel structure, buffer instantiation) |
| `py/encode_prompt.py` | prompt → token ids (chat template optional) |

## Numerics policy (what "oracle" means here)

Stock HF transformers, even when executed in f64, rounds three things through
float32 (hard-coded casts): RMSNorm internals, RoPE tables/trig, and the eager
attention softmax. The oracle deliberately computes these in f64 — it defines
the model function at maximum precision. Consequences:

- vs **patched HF-f64** (the three casts lifted, everything else HF's own code):
  agreement at the f64 accumulation-order floor — this is the correctness gate.
- vs **stock HF-f64**: a measured ~1e-5-level gap fully attributable to those
  f32 quirks (dominated by f32 RoPE tables; grows with position).
- bf16/f16 production implementations sit orders of magnitude above both.

`--hf-f32-compat` additionally replicates stock HF's three f32 sites (same cast
placement; f32 values within ~2 ulp of torch's). Measured caveat, worth knowing
before reaching for it: it does **not** land closer to stock HF-f64 than the pure
oracle does (31B: 7.5e-05 vs pure's 2.3e-05) — "stock f32 numerics" is a noise
cloud set by torch's SLEEF ulps and vectorized f32 reduction orders, which no
independent implementation reproduces bit-for-bit. Pure f64 remains the default
and the verified contract.

`--dtype bf16|f16` executes canonical low-precision storage semantics (see
ARCHITECTURE.md "Low-precision execution modes"): rounded exactly where a stock
`from_pretrained(dtype=bfloat16)` run materializes tensors, exact f64 arithmetic
between those points. Verified **bitwise** (logits and every per-layer hidden
state, zero differing bytes) against a rounding-instrumented HF reference on all
five checkpoints, all five MTP pairs, vision (all three mask regimes) and audio;
the measured gap to *stock* torch bf16 is the f32-gemm-accumulation floor that
separates any two correct bf16 implementations (VERIFICATION.md has the tables —
e.g. 31B: most logits within a few bf16 ulp, greedy argmax 116/116). Determinism
and the libm-free property carry over unchanged.

Scope: batch 1, prefill logits (+ greedy MTP drafting via `--mtp`); vision and
audio run from the HF processors' dumped outputs (`--mm-inputs`,
`--audio-inputs`). Everything is implemented per the installed transformers
5.13.0 source, in f64 (default), bf16 or f16 execution semantics.
