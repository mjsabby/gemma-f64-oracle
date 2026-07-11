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

### MTP assistant gates (`-assistant` drafting heads)

The MTP pipeline (ARCHITECTURE.md "MTP assistant models") was verified end to end:
backbone prefill capturing `shared_kv_states` (full-length K/V of the last layer per
type) + last-position final-normed hidden, then 8 greedy draft steps mirroring HF's
MTP candidate generator (concat [scaled backbone embed of last token; hidden] →
pre_projection → all-KV-shared assistant stack at the constant position with
bidirectional masks (sliding = last W+1 keys via the flip) → post_projection feedback
+ logits, no softcap). Tiny gates first: plain head 2.2e-13, `use_ordered_embeddings`
clustered head 1.2e-13, tokens identical. Real assistants (per-step draft logits vs
patched HF-f64; all 8 drafted tokens identical in every row):

| backbone + assistant | head | max abs | tokens |
|---|---|---|---|
| 31B-it + 31B-it-assistant | plain | 2.4e-13 | 8/8 |
| 12B + 12B-it-assistant (unified classes) | plain | 3.9e-13 | 8/8 |
| 26B-A4B + 26B-A4B-it-assistant (MoE backbone) | plain | 2.7e-13 | 8/8 |
| E2B + E2B-it-assistant (KV-shared backbone) | ordered | 6.0e-13 | 8/8 |
| E4B + E4B-it-assistant | ordered | 2.1e-13 | 8/8 |

The ordered-head agreement at 1e-13 also certifies the data-dependent fill value
(min(selected)−1) and the centroid top-k selection matched exactly. MTP output is
bitwise deterministic across thread counts (tiny + E2B checked). All five pairs were
re-verified against the proper `-it` backbones once downloaded (2.1e-13 … 2.4e-13,
tokens identical), superseding the earlier base-backbone runs. Draft tokens are
discrete argmax decisions: implementations with different rounding can legitimately
diverge on near-ties, so referee comparisons should check per-step logits and tokens
jointly.

**Acceptance / throughput** (not an oracle property — measured with HF bf16, greedy,
`generate(assistant_model=…)`, this 9950X CPU; `py/accept_rate.py`; 48 new tokens,
31B 32; k = assistant's `num_assistant_tokens`):

Three prompts × 64 new tokens each (31B: 32). "per-step p" = probability the next
drafted token survives verification given the previous ones did — the depth-invariant
statistic (raw matched/drafted punishes deep drafting mechanically):

| pair | k/round | per-step p | accepted/round | tokens/backbone-call | base tok/s | MTP tok/s | speedup |
|---|---|---|---|---|---|---|---|
| E2B-it | 5.8 | 49.2% | 0.94 | 1.94 | 10.31 | 16.27 | 1.58× |
| E4B-it | 5.7 | 55.2% | 1.15 | 2.15 | 5.12 | 9.70 | 1.90× |
| 12B-it | 16.7 | 62.4% | 1.63 | 2.63 | 2.15 | 3.19 | 1.49× |
| 12B-it (k=6) | 5.8 | 63.2% | 1.60 | 2.60 | 2.13 | 4.36 | 2.05× |
| 26B-A4B-it | 5.8 | 73.9% | 2.38 | 3.38 | 4.86 | 7.16 | 1.47× |
| 31B-it | 5.5 | 67.4% | 1.82 | 2.82 | 0.86 | 2.02 | 2.36× |

Losslessness: assisted greedy output was token-identical to plain greedy except on
**exact bf16 ties** — root-caused on E4B prompt 2: at the divergence position both
candidate tokens have literally the same bf16 logit (gap 0.0000); different batch
shapes (k+1-token verification forward vs 1-token decode) legitimately resolve the
tie differently. Quality-neutral by construction; vanishes at f64. Caveats: three
prompts, short generations, CPU eager HF — acceptance is the portable number;
speedups are indicative for this box, not for an optimized runtime (the 12B default
k≈18 wastes draft compute on CPU; k=6 recovers 2.05×).

### Vision gates

Oracle input contract: the HF processor's outputs (patchified `pixel_values`,
`image_position_ids`, `mm_token_type_ids`) — preprocessing stays canonical, like
tokenization. Tiny gates first: `tiny_vision` (tower with **active** clipped-linear
clamps + standardize + 2×2 pooler + blockwise masks) **2.8e-13**; `tiny_plevis`
(PLE + vision + `use_bidirectional_attention: None` causal-only masks) **4.4e-12**;
bitwise thread-count determinism. Real models, synthetic image through each model's
own processor (T≈278 incl. 256 soft tokens):

| model | max abs vs patched HF-f64 | argmax | notes |
|---|---|---|---|
| 31B-it | 3.0e-09 | 278/278 | soft tokens 1.3e-12; smooth growth = accumulation |
| E2B-it | 1.7e-11 | 274/274 | live clip bounds; causal-only mm masks |
| E4B-it | 1.1e-11 | 274/274 | |
| 12B-it | 7.4e-08 (seed 7) / 5.3e-10 (seed 8) | 278/278 both | see sensitivity note |
| 26B-A4B-it | 9.0e-11 | 278/278 | MoE + vision |

Sensitivity note (12B, seed-7 image): per-layer diffs are e-12 until text layer 22,
which amplifies ×484 in one step, then plateaus — with a different image the spike
vanishes (smooth e-12→e-10). Data-dependent ill-conditioning (near-tied attention
scores amplify the f64 floor), not structure: soft tokens agree at 4.3e-13 and
argmax/top-20 are perfect in both runs. Expect isolated e-8-level outliers on
multimodal prompts; per-layer dumps distinguish them from bugs in one look
(smooth-vs-jump, seed-dependence).

Bugs the vision gates caught in the oracle before sign-off (all fixed + regated):
a 2D-rope table overflow (ASan), stale-binary Makefile deps, applying blockwise
masks to `use_bidirectional_attention: None` models (E2B/E4B logits were off by 33
until gated), and the gemma4_unified Gemma3-style mask regime + checkpoint renames
(12B off by 39 until both were mirrored).

### Audio gates

Input contract: the HF feature extractor's outputs (`input_features` [frames, 128 mel]
f32 + valid-frame count); audio positions are `mm_token_type_ids == 3` (PAD-embedded,
causal masks, scattered like image soft tokens). The conformer's chunked
relative-position attention is implemented in its equivalent direct form
(window [q−11, q], `score = q·k + q·relkey[dist]` — equivalence to the blocked
`_rel_shift` form proven by index algebra and confirmed at 0.0 diff against HF's
blocked implementation on identical inputs). Tiny conformer gate (2 layers,
active clip bounds, 18/20 valid frames exercising the subsampled mask): **6.8e-14**,
bitwise thread determinism. Real models (2 s synthetic waveform, ~50 soft tokens):

| model | max abs vs patched HF-f64 | argmax |
|---|---|---|
| E2B-it (conformer) | 1.6e-11 | 67/67 |
| E4B-it (conformer) | 4.8e-12 | 67/67 |
| 12B-it (unified encoder-free) | 7.8e-11 | 71/71 |

Two reference-harness pitfalls surfaced (both harness bugs — the oracle's conformer
was exact throughout, SSCP 4e-17 / layers ≤6e-15 stage-for-stage):
1. **HF eager-audio mask inversion (upstream quirk):** `Gemma4AudioModel` does
   `masked_fill(attention_mask.logical_not(), −1e9)`, which expects a boolean mask;
   under `attn_implementation="eager"` the mask creator returns a float 0/−inf mask
   and `logical_not` inverts the semantics. The harness pins the audio tower's
   sub-config to sdpa-style boolean masks; the oracle implements the intended
   (boolean) semantics. Anyone running HF Gemma4 audio under eager + padding hits
   this.
2. Streamed-loader non-persistent buffers: `softcap` and `inv_timescales` are
   garbage after `to_empty` and must be rebuilt (same class of issue as the text
   rotary/embed_scale buffers).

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

## BF16 / F16 execution modes (`--dtype`)

Purpose: GPU and accelerator implementations run in bf16/f16, so the referee
needs a low-precision target whose distance-to-correct is characterizable. The
oracle's `--dtype bf16|f16` executes the canonical storage semantics spelled out
in ARCHITECTURE.md ("Low-precision execution modes"): storage-dtype values at
exactly the tensor materialization points of a stock low-precision HF run, exact
f64 arithmetic in between.

### Method: a two-tier gate, again

1. **Instrumented reference (the correctness gate).** `py/ref_forward.py --dtype
   bf16 --pure` runs HF's own model classes in f64 with rounding inserted at the
   same materialization points (rewritten forwards; same streamed loader as the
   f64 gates). Oracle vs instrumented reference must agree **bitwise** — the
   storage rounding quantizes away sub-ulp implementation noise (f64 reduction
   order, ≤1-ulp transcendental differences survive only at ~2^-45-probability
   boundary ties), so unlike the f64 gates, exact equality is the expectation,
   not a floor.
2. **Stock torch (the quirk floor).** `--dtype bf16` without `--pure` is a real
   `from_pretrained(dtype=bfloat16, attn_implementation="eager")` run. Its
   distance to the oracle measures what stock's f32-accumulated gemms and SLEEF
   f32 kernels do to a bf16 computation — the irreducible spread *any* two
   correct bf16 implementations exhibit.

Underlying torch semantics (cast chain, per-op materialization, gelu's stepwise
f32 kernel, buffer instantiation chains, topk/argmax tie orders) were measured
directly: `py/probe_bf16.py` (casts 0/990k vs torch incl. crafted double-rounding
traps and f16 subnormals; add/mul/silu/softplus/tanh == rnd(exact) at 0/500k;
gelu association pinned to 0.44% = SLEEF-tanh-ulp floor).

### Results: oracle vs instrumented reference — bitwise everywhere

Every comparison below is exact equality of `logits.bin` **and every per-layer
hidden dump** (`cmp`, zero differing bytes).

- Tiny text suite: 7 checkpoints (tiny_model, untied, **f32-stored** (exercises
  the load cast), rope-factor, forced-last-sliding, PLE, MoE) × {bf16, f16} ×
  {eager, flash} × 2 prompts = **56/56 bitwise**. (The MoE case initially exposed
  torch.topk's introselect tie order — resolved by defining ties→lower-index as
  the oracle contract; see ARCHITECTURE.md.)
- Real checkpoints, bf16 eager: **gemma-4-31B-it** (61 dumps; plus a second run
  at T=742 > sliding_window=512, crossing the window on a real model),
  **12B** (49), **E2B** (36), **E4B** (43), **26B-A4B** (31) — all bitwise.
- MTP, bf16: tiny_assistant + tiny_assistant_ordered × {bf16, f16} bitwise with
  identical draft tokens; all five real `-it` + `-assistant` pairs bitwise
  (assistant logits) with identical 8-token drafts.
- Vision, bf16: tiny_vision + tiny_plevis × {bf16, f16} bitwise; real gates on
  E2B-it (causal mask regime + live clip bounds), 12B-it (unified encoder-free +
  Gemma3-style masks), 31B-it (tower + blockwise sliding masks + standardize) —
  all bitwise including all text hidden dumps.
- Audio, bf16: tiny_audio × {bf16, f16} bitwise; E2B-it / E4B-it (conformer) and
  12B-it (encoder-free) all bitwise.
- f16 on a real checkpoint: E2B bitwise (36 dumps), all values finite
  (max |hidden| ≈ 106 vs f16 max 65504). One harness bug was found on the way:
  streamed layer weights materialize after the whole-model fixup pass and were
  missing the f16 load-cast — invisible in bf16 (identity), dense 1-ulp flips in
  f16. Fixed in `materialize(round_dtype=)`; the oracle side was already correct
  (an independent exact recompute of the diverging layer matched the oracle
  bitwise before the fix).
- Determinism: bf16 runs bitwise-identical across `--threads` values, as in f64.

### Results: oracle vs stock torch bf16 (the floor)

Tiny checkpoints (K=64): tiny_untied and tiny_f32 are **bitwise equal to stock**;
tiny_model/lastsliding differ on 51/12288 logits at mean 1.6 ulp; tiny_ple first
diverges at layer 8 with 8 elements at ≤5 ulp; tiny_moe shows the expected
routing-tie divergence (stock's introselect vs canonical lower-index) — argmax
agreement 18/24 with all divergence downstream of one flipped expert set.

Real checkpoints (T=43 prompt; 31B T=116): stock's f32-accumulated gemms at real
K flip ~0.02–0.3% of each gemm's outputs by ±1 ulp (trained-weight dots cancel
heavily, so accumulation error is large relative to results); the flips cascade
to most elements differing by a few ulp at the logits, while greedy structure
stays intact:

| model | logits differing | mean ulp (differing) | max abs | argmax agreement |
|---|---|---|---|---|
| E2B | 84% | 147 (sign-crossers near 0 inflate; typ. 1-2) | 0.5 | 42/43 (flip is an exact bf16 logit tie) |
| E4B | 89% | 208 | 0.75 | 43/43 |
| 12B | 88% | 207 | 0.94 | 42/43 (exact tie) |
| 26B-A4B | 89% | 261 | 1.13 | 43/43 |
| 31B-it | 89% | 159 | 3.16 | **116/116** |

Attribution is measured, not assumed: (a) hidden_00 is bitwise on all models
(embedding path exact); (b) module-level first divergence on E2B layer 0 shows
q_proj 17/88064, k_proj 0/11008, attention P 2/14792 — sparse gemm-boundary
flips, everything else cascade; (c) a three-way experiment on the same q_proj —
oneDNN bf16 gemm vs an f32-upcast matmul vs exact-f64 — gives pairwise distances
17, 17, and 8 out of 88064: **two legitimate f32-accumulation orders differ from
each other as much as either differs from exact**, so the oracle sits inside the
spread of real implementations, and no bf16 implementation can be closer to all
of them than this floor. Stock itself is thread-count-stable (0 diffs), i.e. the
floor is between implementations, not within one.

MTP under stock bf16 (E2B-it): stock's own draft loop produces the **identical
8 draft tokens** as the oracle. Vision under stock bf16 (E2B-it): all 12 argmax
disagreements fall inside the image-token span (positions that "predict" from
soft tokens); all 13 post-image text positions agree.

### What to expect when refereeing a bf16 implementation

Compare against `--dtype bf16` (eager for HF-style kernels that materialize
attention scores in bf16; `--attn flash` for fused-softmax kernels). A correct
implementation with f32-accumulated gemms should show the stock-floor signature:
hidden_00 bitwise, sparse ±1-ulp flips appearing at gemm outputs, cascade with
depth, high argmax agreement with disagreements explainable as near-ties (use
`py/diff_lp.py`, which reports ulp distances and per-layer flip tables). A map
bug looks different: dense first-layer divergence at >1 ulp, or hidden_00
differing at all.
