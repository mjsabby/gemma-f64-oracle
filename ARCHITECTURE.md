# gemma-4-31B-it — exact text-path specification (oracle contract)

Source of truth: `transformers 5.13.0` installed at
`/home/muks/torch/lib/python3.14/site-packages/transformers/models/gemma4/modeling_gemma4.py`
(checkpoint `google/gemma-4-31B-it`, snapshot `518276fb130dc81caf9a4f772e65e63ef2526493`,
`architectures: ["Gemma4ForConditionalGeneration"]`). All line numbers below refer to that file.

The oracle implements the **text-only** path: `input_ids → logits`, batch = 1, no padding,
`attn_implementation="eager"` semantics, `model.eval()` (dropout 0).
For text-only inputs `Gemma4ForConditionalGeneration.forward` reduces exactly to:
scaled embedding → `Gemma4TextModel` decoder stack → final RMSNorm → tied `lm_head` → logit softcap
(multimodal merging is skipped when no image/video/audio tokens are present, L2319–2393;
`use_bidirectional_attention="vision"` only alters masks when `mm_token_type_ids` is passed, L2411–2422).

## Config (from checkpoint `config.json` → `text_config`)

| field | value |
|---|---|
| hidden_size H | 5376 |
| num_hidden_layers L | 60 |
| vocab_size V | 262144 |
| num_attention_heads | 32 |
| sliding layers: head_dim / num_key_value_heads | 256 / 16 (GQA groups = 2) |
| full ("global") layers: global_head_dim / num_global_key_value_heads | 512 / 4 (GQA groups = 8) |
| attention_k_eq_v | true → **full layers have no `v_proj`** |
| intermediate_size | 21504, `gelu_pytorch_tanh` |
| rms_norm_eps | 1e-6 |
| sliding_window | 1024 |
| layer_types | 5 sliding : 1 full, repeated (full at 0-based indices 5, 11, …, 59) |
| rope sliding_attention | rope_type=default, θ=10000, full rotary over 256 dims |
| rope full_attention | rope_type=proportional, θ=1e6, partial_rotary_factor=0.25 |
| attention score scaling | **1.0** (L1200: `self.scaling = 1.0`; not 1/√d — QK-norm plays that role) |
| final_logit_softcapping | 30.0 |
| tie_word_embeddings | true (`lm_head.weight = embed_tokens.weight`) |
| attention_bias | false (all projections bias-free) |
| PLE (`hidden_size_per_layer_input`) | 0 → disabled |
| MoE (`enable_moe_block`) / kv-shared layers / double-wide MLP | disabled / 0 / false |

Checkpoint tensor prefix: `model.language_model.…`; every tensor is **BF16** (exactly convertible
to f64). Per layer: `input_layernorm.weight`, `post_attention_layernorm.weight`,
`pre_feedforward_layernorm.weight`, `post_feedforward_layernorm.weight`, `layer_scalar` (shape [1],
trained values, e.g. layer0 = 0.08935546875), `self_attn.{q_proj,k_proj,o_proj,q_norm,k_norm}.weight`,
`self_attn.v_proj.weight` (sliding layers only), `mlp.{gate_proj,up_proj,down_proj}.weight`.
Global: `embed_tokens.weight` [V,H], `norm.weight` [H]. No `lm_head.weight` (tied).

## Ops, in execution order

### 1. Embedding (L1465–1476, L1607–1610)
`h[t,:] = embed_tokens[ids[t],:] * embed_scale`, `embed_scale = 5376**0.5`.
HF stores the scale in a buffer created at module init in the *execution default dtype*
(f64 run → exact f64 √5376; bf16 run → 73.5). Oracle: exact f64 `sqrt(5376.0)`.

### 2. Positions and masks
`position_ids = [0..T-1]` (L1689–1692). Masks (masking_utils.py):
- causal: `kv_idx <= q_idx` (L76)
- sliding (AND with causal): `kv_idx > q_idx - 1024` (L92) → allowed window `q-1023 … q` inclusive.
- eager materialization: additive 0 / `finfo(dtype).min` (L570); after f32 softmax, masked
  entries are exactly 0 probability → oracle simply excludes masked keys.

### 3. RoPE tables (L1093–1180; modeling_rope_utils.py L187–254)
Per layer type, computed once from `inv_freq`:
- sliding: `inv_freq[j] = 10000^(-2j/256)`, j ∈ [0,128)
- full (proportional, dim=512, factor 0.25): `rope_angles = 64`;
  `inv_freq[j] = 1e6^(-2j/512)` for j ∈ [0,64); `inv_freq[j] = 0` for j ∈ [64,256) → identity
  rotation on those dims (cos=1, sin=0). `attention_scaling = 1.0` both types.
- angle = `position * inv_freq[j]`; `cos/sin` tables of width head_dim = cat(freqs, freqs).
- HF computes inv_freq and cos/sin in **f32** even in an f64 run (hard-coded `.float()`
  L1160, L1170–1178). Oracle computes them in f64 (see "Numerics policy").

### 4. RMSNorm — `Gemma4RMSNorm` (L197–215)
`y = x * (mean(x^2) + eps)^(-1/2) * weight`   (eps **inside** the rsqrt argument, added to mean)
- **No `1 + weight`** (unlike Gemma 1–3): multiply by `weight` directly.
- `with_scale=False` variant (no weight) exists — used for `v_norm`.
- HF computes internals in f32 (`.float()` L212–214) even in f64 runs. Oracle: f64.

### 5. Decoder layer — `Gemma4TextDecoderLayer.forward` (L1405–1462), sandwich norms
```
r = h
x = input_layernorm(h)
a = self_attn(x)
h = r + post_attention_layernorm(a)
r = h
x = pre_feedforward_layernorm(h)
m = down_proj( gelu_tanh(gate_proj(x)) * up_proj(x) )      # L1088–1090
h = r + post_feedforward_layernorm(m)
h = h * layer_scalar                                        # L1461, trained bf16 scalar
```

### 6. Attention — `Gemma4TextAttention.forward` (L1235–1296) + `eager_attention_forward` (L827–858)
Let D = head_dim of this layer type (256 sliding / 512 full), n_kv per type (16 / 4).
```
q = q_proj(x)  → view [T, 32, D] → q_norm (RMSNorm over D, with weight)
             → RoPE (this layer type's cos/sin) → [32, T, D]
k = k_proj(x)  → view [T, n_kv, D]
v = v_proj(x)             (sliding layers)
v = k  (pre-norm k_proj output!)   (full layers, v_proj is None — L1264)
k → k_norm (with weight) → RoPE
v → v_norm (RMSNorm, NO weight; no RoPE)                    # L1220, L1270
scores[hq, tq, tk] = Σ_d q·k * 1.0            (GQA: kv head = hq // groups)
softmax over allowed tk (causal / causal∧sliding); masked keys excluded (prob 0)
out = Σ_tk p · v  → concat heads [T, 32·D] → o_proj
```
Ordering note: on full layers V is taken from the **raw k_proj output before k_norm**
(L1263–1264 evaluates `v = k_proj_out` prior to the k_norm assignment), then v_norm is applied.
HF softmax is forced f32 (L854); oracle uses f64 (max-subtracted).

### 7. Final head (L2590–2597)
`h = norm(h)` (RMSNorm) → `logits = h @ embed_tokens.weight^T` → softcap:
`logits = 30.0 * tanh(logits / 30.0)`.

### GELU-tanh exact form (ATen CPU, dtype-preserving)
`0.5 * x * (1 + tanh(kBeta * (x + 0.044715 * x^3)))`, `kBeta = M_SQRT2 * M_2_SQRTPI * 0.5` (= √(2/π) in
double rounding). Oracle mirrors this constant construction.

## Family extensions (E2B / E4B / 12B / 26B-A4B)

Feature matrix (google base checkpoints):

| | E2B | E4B | 12B | 26B-A4B |
|---|---|---|---|---|
| arch class | Gemma4 | Gemma4 | **Gemma4Unified** | Gemma4 |
| H / layers / q heads / kv heads | 1536/35/8/1 | 2560/42/8/2 | 3840/48/16/8 | 2816/30/16/8 |
| PLE (P=256) | ✓ | ✓ | – | – |
| KV-shared layers | 20 | 18 | – | – |
| double-wide MLP (shared layers) | ✓ | – | – | – |
| attention_k_eq_v / global kv heads | – | – | ✓ / 1 | ✓ / 2 |
| MoE | – | – | – | E=128, top-8, I_moe=704 |
| sliding_window / use_bidir | 512 / None | 512 / None | 1024 / "vision" | 1024 / "vision" |

**gemma4_unified (12B):** the text stack is class-for-class **identical** to gemma4's
(verified by normalized source diff: RMSNorm, rope, attention, MLP, decoder layer,
scaled embedding, masks all byte-equal) minus the PLE/MoE/KV-sharing branches it
doesn't carry. Same `model.language_model.` prefix, same tied head + softcap.

**PLE — per-layer embeddings** (L1744-1821, L1452-1459), when
`hidden_size_per_layer_input` P > 0:
- Precompute once: `token[t,l,:] = embed_tokens_per_layer[ids[t]] * sqrt(P)` reshaped
  `[T, L, P]`; `proj = (h_embed @ W_plp^T) * H^-0.5` reshaped `[T, L, P]`, then
  RMSNorm(P, with weight); `ple = (proj + token) * 2^-0.5`.
- Per layer i, after the MLP residual add and **before** `layer_scalar`:
  `h += post_per_layer_input_norm( W_proj_{P→H} ( gelu(W_gate_{H→P} h) ⊙ ple[:,i,:] ) )`.

**KV-shared layers** (L1204-1210, L1254-1276): layers `i ≥ L - num_kv_shared_layers`
have no k/v projections; they reuse the full-length post-norm post-rope K/V stored by
the **last non-shared layer of the same layer type**. Q is still computed per layer.
⚠ the checkpoints *ship* k_proj/v_proj tensors for shared layers anyway — HF ignores
them via `_keys_to_ignore_on_load_unexpected`; the oracle must ignore them too
(config governs, not checkpoint contents).

**Double-wide MLP** (L1077-1082): `intermediate_size × 2` when
`use_double_wide_mlp && i ≥ first_kv_shared > 0` (note the MLP uses `> 0` where
attention uses `>= 0` in the chained comparison).

**MoE** (L1299-1373, L1435-1447), when `enable_moe_block`:
- Router: `rn = RMSNorm_noweight(h_residual)`; `rs = (rn ⊙ scale) * H^-0.5`;
  `scores = rs @ W_router^T [T,E]`; `probs = softmax(scores)` — **f32-forced in stock
  HF (4th cast site)**; top-k (k=top_k_experts) by probability; renormalize the k
  weights to sum 1; multiply by `per_expert_scale[e]`.
- Experts (3D packed): `gate_up_proj [E, 2·I_moe, H]` (first I_moe rows = gate),
  `down_proj [E, H, I_moe]`; per selected (token, expert):
  `down( gelu(gate) ⊙ up ) * w`; accumulated per token in **ascending expert index**
  order (HF loops experts ascending with index_add_).
- Layer wiring: dense MLP still runs; `h1 = post_ffw_norm_1(mlp_out)`;
  router input is the **pre-norm residual**; `h2 = post_ffw_norm_2(experts(
  pre_ffw_norm_2(residual)))`; then the regular `post_feedforward_layernorm(h1+h2)`
  and residual add. `layer_scalar` still last.
- Note: routing is a discrete top-k decision — stock-f32 vs pure-f64 probabilities
  can flip expert selection on near-ties, so quirk-floor comparisons on MoE models
  may show isolated position outliers; the patched-f64 gate is immune.

## MTP assistant models (`-assistant`, multi-token prediction drafting)

Reference: `models/gemma4_assistant/modeling_gemma4_assistant.py` (+ a pure re-parented
subclass in `gemma4_unified_assistant` for the 12B) and the MTP candidate generator in
`generation/candidate_generator.py` (~L1240-1420). All five assistants share one shape:
4 layers `[s,s,s,full]`, **all KV-shared** (`num_kv_shared_layers = num_hidden_layers`,
so no k/v projections anywhere), no logit softcap, tied `lm_head` to the assistant's own
`embed_tokens` (used only as an output matrix — the assistant never embeds ids).
Checkpoint prefix `model.`, plus top-level `pre_projection.weight [Ha, 2·Hb]` and
`post_projection.weight [Hb, Ha]` (Ha = assistant hidden, Hb = backbone hidden).

Draft step (q_len = 1 always; position CONSTANT = last-prompt-position; greedy):
1. Backbone prefill returns (a) `shared_kv_states`: full-length post-norm post-rope K/V
   of the **last layer of each layer type** (`store_full_length_kv`, L1207-1210 —
   with no shared layers, "prev" is the whole stack) and (b) `hidden_states[-1]` at the
   last validated position (post-final-norm).
2. `inputs_embeds = cat([target_embed(last_token) — the backbone's **scaled** embedding
   (√Hb), backbone/assistant hidden], dim=-1)` → `pre_projection` → assistant stack.
3. Assistant attention: Q from its own `q_proj`+`q_norm`+rope (at the constant
   position); K/V are the backbone's stored states. Masks are **bidirectional**:
   full_attention → all S keys; sliding → `abs(q−kv) ≤ W` built position-invariantly
   then **flipped on the kv axis** → the last `min(W+1, S)` keys (note: W+1 keys,
   inclusive overlay — vs the causal sliding mask's W).
4. Final norm → `post_projection` → next step's hidden half; logits:
   - plain: `lm_head(h)` (31B/12B/26B assistants), or
   - `use_ordered_embeddings` (E2B/E4B): clustered head — `centroids [2048, Ha]` scores
     → top-32 clusters; `token_ordering [V] (I64)` is a vocab permutation partitioned
     into 2048×128 clusters; true logits `h·emb[id]` computed only for the 32×128
     selected token ids; every other vocab slot = `min(selected) − 1.0`
     (data-dependent fill), scattered by token id.
5. `next_token = argmax(logits)`; the hidden half of the next concat is the assistant's
   `post_projection` output (NOT a backbone re-run) — drafting is autoregressive in the
   assistant only.

Verification note: draft tokens are discrete argmax decisions; near-ties could diverge
between implementations, so gates compare per-step logits and tokens jointly.

## Vision path (spec; implementation in progress)

Oracle input contract (like token ids for text): the outputs of the HF processor —
`input_ids` (with `<boi>`/`<image>×N/`<eoi>`), `mm_token_type_ids`, patchified
`pixel_values [num_patches, 3·patch²]` (f32), `image_position_ids [num_patches, 2]`
(x,y; padding = (−1,−1)). Preprocessing (resize/patchify) stays in the canonical HF
processor; the oracle computes everything downstream in f64.

**gemma4 tower** (31B/E2B/E4B/26B; L579-1071, L2017-2082):
1. `x = 2·(pixel_values − 0.5)` (scaling in model code) → `input_proj` (Linear
   3·patch²→Hv, no bias) + 2D learned position embeddings: x-table + y-table lookup
   from `position_embedding_table [2, 10240, Hv]`, padding rows zeroed.
2. Encoder: N bidirectional layers (mask = padding only), sandwich norms, q/k/v norms
   (v_norm unscaled), scaling 1.0, ClippableLinear wrappers (clipping disabled in all
   these configs → plain linear, weights at `….linear.weight`). 2D RoPE: per-axis
   `inv_freq = θ^(−2j/spatial_dim)`, spatial_dim = head_dim/2, θ=100; per-axis
   cos/sin concatenated; `apply_multidimensional_rope` splits head_dim into 2 halves
   and applies standard rope per axis.
3. Pooler: zero padding rows; average k×k patch grids (k = pooling_kernel_size;
   `kernel_idx = ⌊x/k⌋ + ⌊(max_x+1)/k⌋·⌊y/k⌋`, one-hot/k² — **f32-forced matmul and
   √Hv scaling: 5th cast site** for the pure patch); strip padding cells;
   `standardize`: `(h − std_bias)·std_scale` (persistent buffers) when enabled.
4. `embed_vision` (Gemma4MultimodalEmbedder): RMSNorm-no-scale → Linear(Hv→H_text).
5. Merge: image-token positions embed as PAD then `masked_scatter` with the soft
   tokens (L2323-2351). Soft tokens per image = num_patches / k².

**gemma4_unified (12B)** — encoder-free `Gemma4UnifiedVisionEmbedder` (L783-846):
`LN₁ → Dense(+bias) → LN₂ → + factorized posemb (table [size, 2, D], x/y rows summed,
padding zeroed) → LN₃ → RMSNorm-no-scale → Linear`; padding patches stripped after.
Introduces nn.LayerNorm (mean-subtract + bias) and biased Linear to the oracle.

**Text masks for multimodal prompts** — three regimes, all verified:
- `use_bidirectional_attention: None` (E2B/E4B): **plain causal/sliding masks even
  with images** (Gemma4Model L2411-2422 falls through to create_masks_for_generate
  without block ids).
- `"vision"` on gemma4 (31B/26B; create_masks_for_vision_model L2112-2164):
  full-attention layers stay **pure causal**; sliding layers get
  `AND(window, OR(causal, same-block))` → contiguous range `[lo, max(q, block_end)]`.
- `"vision"` on gemma4_unified (12B): Gemma3-style — `block_sequence_ids` is passed
  through create_masks_for_generate into **both** layer types and OR'd **unwindowed**
  (masking_utils L997-1003): full → `[0, max(q, block_end)]`; sliding →
  `[min(lo, block_start), max(q, block_end)]` (a block wider than the window remains
  fully visible to its own queries).
`block_sequence_ids` come from `mm_token_type_ids` (vision runs = groups 0,1,…;
text = −1). Positions stay `arange`.

## Audio path

Input contract: the HF feature extractor's outputs — `input_features`
[frames, 128 mel] (f32) + `input_features_mask`; audio token positions have
`mm_token_type_ids == 3` (audio never joins vision mask blocks; text masks stay
causal for audio spans; audio positions embed as PAD before scatter, like images).

**gemma4 conformer** (E2B/E4B; `Gemma4AudioModel`, L218-580 + L1931-2014; hidden
1024, 12 layers, 8 heads, silu, ALL linears clip-bounded):
1. SSCP: 2 × (Conv2d 3×3 stride 2 pad 1 no-bias → LayerNorm over channels, weight
   only (bias=False), eps=1e-6 → ReLU) on [1, T, 128]; frame mask halved per layer
   (`mask[:, ::2]`); flatten (C=32 × mel/4=32) → Linear(1024, no bias).
2. Per layer: `ffw1 → r=· → clamp(±1e10) → norm_pre_attn → attn → clamp →
   norm_post_attn → +=r → lconv → ffw2 → clamp → norm_out`.
   - FFW (half-residual): `clamp → RMSNorm → ClipLin(h→4h) → silu → ClipLin(4h→h)
     → clamp → RMSNorm → ×0.5 → +residual`.
   - LightConv: `RMSNorm → ClipLin(h→2h) → GLU → depthwise causal Conv1d(k=5,
     no bias, left-pad 4) → clamp → RMSNorm → silu → ClipLin(h→h) → +residual`.
   - Attention (chunked local, Transformer-XL relative bias; L249-354): q,k,v via
     ClipLin then **f32-forced** (patch site); `q ×= d^-0.5/ln2 × softplus(
     per_dim_scale)`; `k ×= ln(1+e)/ln2`. The blocked form (chunk 12, context 24,
     `_rel_shift`) is exactly equivalent to the direct form the oracle implements:
     for query frame q, keys kv ∈ [q−11, q] (left horizon 12 incl. self, right 0),
     `score = q·k + q·relkey[dist]`, dist = q−kv (rel keys = relative_k_proj of the
     13-position sin|cos encoding, position values 12..0 at rows 0..12; the
     `_rel_shift` zero-padding lands only on masked slots — verified by index
     algebra). Then `50·tanh(score/50)` → invalid slots −1e9 → f32 softmax → ·v →
     `post` ClipLin. Sinusoidal encoding: `inv_timescales = exp(arange(h/2) ·
     −ln(10000)/(h/2−1))` (f32 buffer in stock — patch site), emb = [sin|cos].
3. `output_proj` (Linear **with bias** → 1536) → valid frames kept (subsampled
   mask) → `embed_audio` (RMSNorm-no-scale, eps=audio 1e-6 → Linear→H_text) →
   scattered at the type-3 positions. Soft tokens per clip = ceil(ceil(F/2)/2).

**gemma4_unified (12B)**: encoder-free — `embed_audio` (RMSNorm-no-scale → Linear)
applied directly to raw 640-sample waveform frames from its processor; valid frames
scattered the same way.

## Numerics policy (oracle)

The oracle is **pure IEEE f64 end to end**: BF16 weights are converted exactly (bf16 ⊂ f64),
every intermediate (norms, rope tables, softmax, activations, softcap) is computed in f64,
and every reduction has a **fixed, thread-count-independent order** (parallelism only across
output rows / heads / positions; each dot product is sequential with a fixed 4-accumulator
pattern; compiled with `-ffp-contract=off`, no fast-math).

Stock HF, even when run in f64, rounds three things through f32 (hard-coded casts):
RMSNorm internals, RoPE tables, attention softmax. The oracle deliberately lifts these to f64 —
it represents the model function at maximum precision. Equivalence to HF is proven with a
3-site precision-only patch of the reference (see VERIFICATION.md), plus a measured gap to
stock unpatched HF-f64.
