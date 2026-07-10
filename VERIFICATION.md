# Verification — gemma4-oracle vs HF transformers

**Claim being verified:** the C++ oracle computes exactly the model function defined
by the installed reference implementation (`transformers 5.13.0`,
`models/gemma4/modeling_gemma4.py`), at pure-f64 precision, for the text path of
`google/gemma-4-31B-it`.

## Why a naive f64 diff cannot be the gate

Stock HF hard-codes three float32 round-trips that survive even a `dtype=torch.float64`
run: `Gemma4RMSNorm` internals (`.float()`, L212–214), the RoPE tables and trig
(f32 `inv_freq` at init L1160 + forced-f32 `cos/sin` L1170–1178), and the eager
attention softmax (`dtype=torch.float32`, L854). A pure-f64 implementation therefore
*cannot* match stock HF-f64 bit-closely; the f32 noise (~1e-4 on logits) would mask
real structural bugs.

## Method

Three-layer proof:

1. **Patched-reference equivalence (the gate).** `py/ref_forward.py --pure` runs HF's
   own model code with a *precision-only* 3-site patch lifting those f32 casts to f64
   (see `apply_pure_f64_patches` — formulas, operation order, module wiring all remain
   HF's). Oracle and patched HF-f64 must agree at the f64 accumulation-order floor
   (different summation orders: BLAS vs fixed 4-accumulator loops).
2. **Feature-complete tiny model.** `py/make_tiny.py` builds a random 0.34M-param
   Gemma4 checkpoint through transformers itself with the same on-disk layout and
   every 31B feature: GQA, dual head dims (sliding 8 / global 16), `attention_k_eq_v`
   full layers (V = pre-k_norm K projection), unscaled `v_norm`, partial "proportional"
   RoPE (2 rotating + 6 zero frequencies), sliding window 8 (crossed by T=32 and T=9
   prompts), trained-value `layer_scalar`s, softcap 30, tied embeddings, two full
   5-sliding:1-full periods. Per-layer hidden states are compared, not just logits.
3. **Full-scale 31B.** HF's own modules executed in f64 via `--load streamed`
   (skeleton on meta; each decoder layer's weights materialized bf16→f64 by forward
   hooks, freed after — peak RSS ~18 GB instead of 248 GB). Streamed-vs-full was
   proven **bitwise identical** on the tiny model first. Same patched/unpatched
   comparison on the real checkpoint, short and >sliding-window prompts.

Additionally, the quirk floor (oracle vs *stock unpatched* HF-f64) is measured so the
residual is attributable, and determinism is checked (same bits across thread counts
and repeat runs).

## Results

Prompts: tiny model — random ids, T ∈ {1, 9, 32} (sliding_window = 8);
31B — chat-templated "Why is the sky blue? …" (T=25) and a 1152-token
chat-templated document prompt (crosses sliding_window = 1024).

### Gate: oracle vs patched HF-f64 (max |Δlogit| over all positions)

Numbers below are for the **libm-free** build (`src/fmath.hpp`; see "Math functions"
). The pre-fmath build measured the same floor (tiny 32: 1.9e-13; 31B 25: 5.9e-13;
31B 1152: 6.5e-11).

| model | T | max abs | mean abs | argmax match | top-20 overlap |
|---|---|---|---|---|---|
| tiny | 1 | 4.9e-15 | 1.1e-15 | 1/1 | 100% |
| tiny | 9 | 1.1e-13 | 7.9e-15 | 9/9 | 100% |
| tiny | 32 | 3.4e-13 | 1.7e-14 | 32/32 | 100% |
| 31B | 25 | 7.2e-13 | 4.6e-14 | 25/25 | 100% |
| 31B | 1152 | 1.2e-10 | 1.9e-13 | 1152/1152 | 100% |

Per-layer hidden-state agreement: tiny T=32 — embedding bit-identical (0.0), layers
drift 3.9e-15 → 5.1e-13 through 12 layers + final norm. 31B — all 61 dumped states in
the e-13 band at T=25 (worst 1.8e-12, final norm), ≤ 2.8e-10 at T=1152 (worst layer 44).
Pure summation-order noise scaling with sequence length; no structural deviation at
any layer. The last-position top-5 (id, logit) printed by both sides agree to all six
displayed decimals on every run.

### Quirk floor: oracle vs stock unpatched HF-f64

| model | T | max abs | argmax match |
|---|---|---|---|
| tiny | 32 | 7.8e-05 | 32/32 |
| 31B | 25 | 2.3e-05 | 25/25 |

Attribution: on the same 31B inputs, oracle-vs-stock max abs = 2.2732713744e-05 and
patched-HF-vs-stock = 2.2732713957e-05 — identical to 8 significant digits. The entire
gap to stock HF is its three f32 casts; the oracle sits exactly on the pure-f64 side.

### Determinism

`cmp` on `logits.bin`: tiny 1 vs 32 threads, repeated runs — **bitwise identical**;
31B 32 vs 8 threads — **bitwise identical** (both modes, libm-free build).

### Math functions (libm-free)

The oracle binary imports no math-library symbols (`nm -D` clean). `src/fmath.hpp`
provides FDLIBM-derived `exp/log/expm1/tanh/sin/cos` and `pow = exp(b·log a)` with an
fma cross-term, all built from exactly-rounded IEEE ops with fixed constants — so
oracle output is bit-reproducible on any IEEE-754 platform regardless of libc/SLEEF
versions. Accuracy vs glibc (`make fmath-test`, 2M points per range): exp/log/expm1/
sin/cos ≤ 1 ulp, tanh ≤ 3 ulp, pow ≤ 13 ulp on |b·ln a| ≤ 16 (matches the exp∘log
error model), ≤ 8 ulp on the actual RoPE grid — a ≤1.8e-15 relative inv_freq error,
i.e. phase error < 5e-10 rad at the model's maximum position (262144), invisible at
the gate. sin/cos argument reduction is the FDLIBM medium path (valid to 2^20·π/2,
guarded by an exception; RoPE angles are ≤ max position).

### `--hf-f32-compat` mode

Replicates stock HF's three f32 sites with identical cast placement (f32 RMSNorm
internals, f32 RoPE tables, f32 softmax; f32 values within ~2 ulp of torch's).
Measured against stock streamed HF-f64:

| model | T | compat vs stock | pure vs stock |
|---|---|---|---|
| tiny | 32 | 1.10e-04 | 7.84e-05 |
| 31B | 25 | 7.51e-05 | 2.27e-05 |

The compat mode lands **farther** from stock than the pure oracle (tiny: ×√2 — the
signature of two independent samples from one noise cloud; 31B: ×3.3). This is the
empirical demonstration that stock HF's f32 numerics are not a reproducible target:
the distance is set by torch's SLEEF ulps and vectorized f32 reduction orders, not
by cast placement. Both modes agree with stock on argmax (25/25, 32/32) and top-20.
Pure f64 is the default and the verified contract; compat exists for experiments
that specifically want stock-style f32 tables/softmax semantics.

### Family extension gates (E2B / E4B / 12B / 26B-A4B, google base checkpoints)

New features exercised: PLE per-layer embeddings + KV-shared layers (+ double-wide
MLP on E2B), the Gemma4Unified architecture class (12B — text stack verified
class-for-class identical to gemma4 by source diff), and MoE with the f32 router
softmax as a **4th** patched/compat cast site. Feature-complete tiny variants gated
first (`tiny_ple` 7.0e-13, `tiny_moe` 1.1e-12 vs patched HF-f64), then the real
models on a 36-token prompt (each encoded with its own tokenizer):

| model | features | max abs vs patched HF-f64 | argmax | worst layer |
|---|---|---|---|---|
| gemma-4-E2B | PLE, 20 KV-shared, double-wide MLP | 2.2e-13 | 36/36 | 7.3e-13 |
| gemma-4-E4B | PLE, 18 KV-shared | 2.9e-13 | 36/36 | 5.6e-13 |
| gemma-4-12B | Gemma4Unified, k_eq_v | 5.5e-13 | 36/36 | 1.1e-12 |
| gemma-4-26B-A4B | MoE 128 experts top-8, k_eq_v | 2.1e-13 | 36/36 | 3.8e-13 |

Quirk floors vs stock streamed HF-f64: E2B 6.8e-06, 26B-A4B 8.5e-06 (expert routing
agreed with stock at every position on this prompt; on near-tied router
probabilities, stock-f32 vs pure-f64 routing can legitimately flip experts and
produce isolated outliers — the patched gate is immune since both route in f64).
Determinism (32-vs-8 threads, `cmp` on logits): bitwise identical for all four.
The dense 31B path is bit-identical before/after the extension (regression `cmp`).

Notable trap covered by tests: E2B/E4B checkpoints *ship* `k_proj`/`v_proj` tensors
for KV-shared layers; HF ignores them (`_keys_to_ignore_on_load_unexpected`), and
the oracle binds strictly by config. The reference must also force
`experts_implementation="eager"` in f64 (grouped-mm MoE backends reject Double).

### Environment and runtime

transformers 5.13.0, torch 2.13.0+cu130 (CPU), Python 3.14.4 at `/home/muks/torch`;
g++ 15.2.0, glibc 2.43; AMD Ryzen 9 9950X (32 threads), 89 GB RAM. Checkpoint
snapshot `518276fb130dc81caf9a4f772e65e63ef2526493` (BF16, 2 shards, 59 GB).
Oracle wall times with weights hot in page cache: T=25 → 16 s, T=1152 → ~11 min
(32 threads). The streamed HF-f64 reference: T=25 → ~4 min, T=1152 → ~13 min,
peak RSS ~18 GB.

### Structural audit (independent line-by-line review + dormant-path tests)

Because the end-to-end gates only prove paths that were exercised, two additional
checks were run:

**Independent adversarial audit.** A separate reviewer pass compared every kernel in
`gemma4.hpp` (gemm layout/strides, RMSNorm both modes, rope table construction and
application, attention loop incl. GQA mapping/mask bounds/k_eq_v ordering, decoder
shell, compat-mode cast placement) and `safetensors.hpp` offset arithmetic against
the transformers source line by line. Findings, all addressed:
1. *Real latent divergence:* HF forces `layer_types[-1]="full_attention"`
   unconditionally (configuration_gemma4.py L204-208) — the C++ only handled the
   defaulted-pattern case. Latent for the 31B (last layer already full). Fixed with
   the same forcing + warning; verified on a hand-edited last-sliding config: both
   sides warn and agree to 3.4e-13; well-formed configs bit-identical before/after.
2. *Absent-key config defaults* now match the `Gemma4TextConfig` dataclass defaults
   (head_dim 256, global_head_dim 512, num_key_value_heads 4, default
   rope_parameters) instead of generic derivations — previously fail-loud via shape
   checks, never silent, but wrong semantics.
Everything else audited clean (no missing/extra ops, no swapped operands, no stride
or aliasing bugs, f16 subnormal conversion verified numerically).

**Dormant-path gates.** Tiny variants exercising code the 31B never touches, each
gated against patched HF-f64 (T=32):

| variant | exercises | max abs |
|---|---|---|
| `tiny_untied` | untied `lm_head.weight` (outer-config tie flag priority) | 1.1e-12 |
| `tiny_f32` | F32-dtype checkpoint (`to_f64` F32 path) | 7.6e-13 |
| `tiny_factor` | proportional rope with `factor=8.0` | 2.5e-13 |
| `tiny_lastsliding` | unconditional last-layer full_attention forcing | 3.4e-13 |

The `tiny_factor` variant was also compared against *stock* HF-f64 (5.8e-05, the
usual f32-quirk floor) — this bounds any shared-formula error in the pure patch on
the factor path, since stock HF computes its rope tables with its own code. The
untied test also surfaced (and fixed) a tie-flag priority subtlety: the OUTER
`Gemma4Config.tie_word_embeddings` is what `Gemma4ForConditionalGeneration`
consults, not the text config's.

## What the gate numbers mean

f64 has ~2.2e-16 relative precision; summing thousands of terms in different orders
(PyTorch BLAS vs the oracle's fixed-order loops) legitimately differs at the
1e-13…1e-9 level after 60 layers. A structural mistake (wrong eps placement, wrong
norm weight application, swapped rope halves, wrong mask bound, missing layer_scalar…)
produces diffs at 1e-6…1e0 — several orders above the observed floor; each was watched
for at per-layer granularity. The patch itself cannot hide structural bugs because it
only changes the dtype of three intermediate computations.

## Residual risks (stated honestly)

- The oracle itself is now libc/libm-independent (bit-reproducible on any IEEE-754
  platform given `-ffp-contract=off`). The *comparison to torch* still contains
  torch's SLEEF-vs-fmath ulp differences — absorbed in the observed gate floor.
- RMSNorm's `pow(ms, -0.5)`: torch dispatches this to `rsqrt`, measured ≤2 ulp from
  the oracle's `1/sqrt(ms)` (two exactly-rounded hardware ops) — included in the floor.
- The oracle implements exactly the checkpoint's config family (loader rejects MoE,
  PLE, KV-sharing, double-wide MLP, bidirectional-text variants rather than guessing).
- Prefill only; a future KV-cache decode path must be re-verified (a full-context
  re-forward of prompt+generated tokens is the natural self-check).
