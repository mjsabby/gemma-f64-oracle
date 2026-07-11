// Gemma4 text-path forward in pure IEEE f64, mirroring transformers 5.13.0
// modeling_gemma4.py op for op (see ARCHITECTURE.md for the line-referenced spec).
//
// Numerics: BF16 weights are converted exactly; every intermediate is f64; every
// reduction has a fixed order independent of thread count (parallelism is only
// across independent output elements), so results are bitwise reproducible.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "fmath.hpp"
#include "hf.hpp"
#include "rounding.hpp"
#include "safetensors.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gemma4
{

    struct RopeParams
    {
        std::string rope_type; // "default" | "proportional"
        double theta = 10000.0;
        double partial_rotary_factor = 1.0;
        double factor = 1.0;
    };

    struct Config
    {
        int64_t hidden_size = 0, num_hidden_layers = 0, vocab_size = 0;
        int64_t num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
        int64_t num_global_key_value_heads = 0; // 0 → defaults to num_key_value_heads
        int64_t global_head_dim = 0;            // 0 → layers fall back to head_dim
        int64_t intermediate_size = 0, sliding_window = 0, max_position_embeddings = 0;
        double rms_norm_eps = 1e-6;
        int64_t pad_token_id = 0;
        std::string use_bidirectional_attention; // "", "vision", or "all"
        bool unified_arch = false;               // model_type gemma4_unified (Gemma3-style mm masks)
        bool attention_k_eq_v = false;
        bool tie_word_embeddings = true;
        double final_logit_softcapping = 0.0; // 0 → disabled
        // PLE (per-layer embeddings): 0 → disabled
        int64_t hidden_size_per_layer_input = 0, vocab_size_per_layer_input = 0;
        // KV sharing: last num_kv_shared_layers layers reuse K/V from the last
        // non-shared layer of the same type
        int64_t num_kv_shared_layers = 0;
        bool use_double_wide_mlp = false;
        // MoE
        bool enable_moe_block = false;
        int64_t num_experts = 0, top_k_experts = 0, moe_intermediate_size = 0;
        std::vector<std::string> layer_types;
        std::map<std::string, RopeParams> rope; // keyed by layer type

        bool layer_is_sliding(int64_t i) const { return layer_types[size_t(i)] == "sliding_attention"; }
        int64_t first_kv_shared() const { return num_hidden_layers - num_kv_shared_layers; }
        bool layer_is_kv_shared(int64_t i) const
        { // modeling_gemma4.py L1206 (chained: >= f >= 0)
            int64_t f = first_kv_shared();
            return i >= f && f >= 0;
        }
        bool layer_double_wide(int64_t i) const
        { // L1077-1078 (chained: >= f > 0)
            int64_t f = first_kv_shared();
            return use_double_wide_mlp && i >= f && f > 0;
        }
        int64_t layer_intermediate(int64_t i) const
        { // L1082
            return intermediate_size * (layer_double_wide(i) ? 2 : 1);
        }
        // L1207-1210: the layer whose K/V a shared layer of this type reuses
        int64_t kv_store_layer(const std::string &layer_type) const
        {
            int64_t f = first_kv_shared();
            for (int64_t i = f - 1; i >= 0; --i)
                if (layer_types[size_t(i)] == layer_type)
                    return i;
            throw std::runtime_error("no non-shared layer of type " + layer_type +
                                     " before the KV-shared region");
        }
        int64_t layer_head_dim(int64_t i) const
        { // modeling_gemma4.py L1194
            return (!layer_is_sliding(i) && global_head_dim) ? global_head_dim : head_dim;
        }
        bool layer_k_eq_v(int64_t i) const
        { // L1195
            return attention_k_eq_v && !layer_is_sliding(i);
        }
        int64_t layer_kv_heads(int64_t i) const
        { // L1196-1198
            if (layer_k_eq_v(i))
                return num_global_key_value_heads ? num_global_key_value_heads : num_key_value_heads;
            return num_key_value_heads;
        }
    };

    inline Config parse_config(const minijson::Value &root)
    {
        const minijson::Value *tcp = root.opt("text_config");
        const minijson::Value &tc = tcp ? *tcp : root;

        auto geti = [&](const char *k, int64_t dflt, bool required = false) -> int64_t
        {
            const minijson::Value *v = tc.opt(k);
            if (!v)
            {
                if (required)
                    throw std::runtime_error(std::string("config missing ") + k);
                return dflt;
            }
            return v->as_int();
        };
        auto reject = [&](const char *k, const char *why)
        {
            const minijson::Value *v = tc.opt(k);
            bool bad = false;
            if (v)
            {
                if (v->type == minijson::Value::Bool)
                    bad = v->b;
                else if (v->type == minijson::Value::Int)
                    bad = v->i != 0;
                else
                    bad = true;
            }
            if (bad)
                throw std::runtime_error(std::string("unsupported config: ") + k + " (" + why + ")");
        };

        Config c;
        c.hidden_size = geti("hidden_size", 0, true);
        c.num_hidden_layers = geti("num_hidden_layers", 0, true);
        c.vocab_size = geti("vocab_size", 0, true);
        c.num_attention_heads = geti("num_attention_heads", 0, true);
        // absent-key fallbacks = Gemma4TextConfig dataclass defaults (configuration_gemma4.py
        // L162-183), since HF may omit default-valued fields from saved configs
        c.num_key_value_heads = geti("num_key_value_heads", 4);
        c.head_dim = geti("head_dim", 256);
        c.num_global_key_value_heads = geti("num_global_key_value_heads", 0); // null → num_key_value_heads
        c.global_head_dim = geti("global_head_dim", 512);
        c.intermediate_size = geti("intermediate_size", 0, true);
        c.sliding_window = geti("sliding_window", 0, true);
        c.max_position_embeddings = geti("max_position_embeddings", 1 << 20);
        c.rms_norm_eps = tc.opt("rms_norm_eps") ? tc.opt("rms_norm_eps")->as_double() : 1e-6;
        c.pad_token_id = geti("pad_token_id", 0);
        if (const auto *v = tc.opt("use_bidirectional_attention"))
            c.use_bidirectional_attention = v->as_str();
        if (const auto *mt = root.opt("model_type"))
            c.unified_arch = (mt->as_str() == "gemma4_unified");
        else if (const auto *mt2 = tc.opt("model_type"))
            c.unified_arch = (mt2->as_str() == "gemma4_unified_text");
        c.attention_k_eq_v = tc.opt("attention_k_eq_v") && tc.opt("attention_k_eq_v")->as_bool();
        if (const auto *v = tc.opt("final_logit_softcapping"))
            c.final_logit_softcapping = v->as_double();
        // Gemma4ForConditionalGeneration consults the OUTER config's tie flag
        // (configuration_gemma4.py Gemma4Config.tie_word_embeddings); for bare text
        // checkpoints the root IS the text config.
        const minijson::Value *tie = root.opt("tie_word_embeddings");
        if (!tie)
            tie = tc.opt("tie_word_embeddings");
        c.tie_word_embeddings = !tie || tie->as_bool();

        c.hidden_size_per_layer_input = geti("hidden_size_per_layer_input", 256);
        c.vocab_size_per_layer_input = geti("vocab_size_per_layer_input", 262144);
        c.num_kv_shared_layers = geti("num_kv_shared_layers", 0);
        c.use_double_wide_mlp = tc.opt("use_double_wide_mlp") && tc.opt("use_double_wide_mlp")->as_bool();
        c.enable_moe_block = tc.opt("enable_moe_block") && tc.opt("enable_moe_block")->as_bool();
        if (c.enable_moe_block)
        {
            c.num_experts = geti("num_experts", 0, true);
            c.top_k_experts = geti("top_k_experts", 0, true);
            c.moe_intermediate_size = geti("moe_intermediate_size", 0, true);
            if (c.num_experts < 1 || c.top_k_experts < 1 || c.top_k_experts > c.num_experts ||
                c.moe_intermediate_size < 1)
                throw std::runtime_error("invalid MoE config");
        }
        if (c.hidden_size_per_layer_input < 0 ||
            (c.hidden_size_per_layer_input > 0 && c.vocab_size_per_layer_input < 1))
            throw std::runtime_error("invalid PLE config");
        if (c.num_kv_shared_layers < 0 || c.num_kv_shared_layers > c.num_hidden_layers)
            throw std::runtime_error("invalid num_kv_shared_layers");

        // features the oracle deliberately does not implement — fail loudly
        reject("attention_bias", "attention projections with bias");
        if (const auto *v = tc.opt("use_bidirectional_attention"))
            if (v->as_str() == "all")
                throw std::runtime_error("unsupported config: use_bidirectional_attention=all");
        if (const auto *v = tc.opt("hidden_activation"))
            if (v->as_str() != "gelu_pytorch_tanh")
                throw std::runtime_error("unsupported hidden_activation: " + v->as_str());

        if (const auto *lt = tc.opt("layer_types"))
        {
            for (size_t i = 0; i < lt->size(); ++i)
                c.layer_types.push_back((*lt)[i].as_str());
        }
        else
        { // configuration_gemma4.py __post_init__: default 5:1 pattern
            for (int64_t i = 0; i < c.num_hidden_layers; ++i)
                c.layer_types.push_back((i + 1) % 6 ? "sliding_attention" : "full_attention");
        }
        if (int64_t(c.layer_types.size()) != c.num_hidden_layers)
            throw std::runtime_error("layer_types length mismatch");
        // configuration_gemma4.py L204-208: the last layer is forced to full_attention
        // UNCONDITIONALLY (explicit lists included), with a warning
        if (c.layer_types.back() != "full_attention")
        {
            fprintf(stderr,
                    "warning: last layer must use full_attention, got %s — forcing full_attention "
                    "(matches Gemma4TextConfig.__post_init__)\n",
                    c.layer_types.back().c_str());
            c.layer_types.back() = "full_attention";
        }
        for (const auto &t : c.layer_types)
            if (t != "sliding_attention" && t != "full_attention")
                throw std::runtime_error("unsupported layer type: " + t);

        if (const minijson::Value *rp = tc.opt("rope_parameters"))
        {
            for (const auto &lt : {std::string("sliding_attention"), std::string("full_attention")})
            {
                const minijson::Value *p = rp->opt(lt);
                if (!p)
                    continue;
                RopeParams r;
                r.rope_type = p->at("rope_type").as_str();
                r.theta = p->at("rope_theta").as_double();
                if (const auto *v = p->opt("partial_rotary_factor"))
                    r.partial_rotary_factor = v->as_double();
                if (const auto *v = p->opt("factor"))
                    r.factor = v->as_double();
                if (r.rope_type != "default" && r.rope_type != "proportional")
                    throw std::runtime_error("unsupported rope_type: " + r.rope_type);
                c.rope[lt] = r;
            }
        }
        else
        {
            // configuration_gemma4.py L210-215 defaults
            c.rope["sliding_attention"] = RopeParams{"default", 10000.0, 1.0, 1.0};
            c.rope["full_attention"] = RopeParams{"proportional", 1000000.0, 0.25, 1.0};
        }
        for (const auto &t : c.layer_types)
            if (!c.rope.count(t))
                throw std::runtime_error("no rope_parameters for layer type " + t);
        return c;
    }

    // ---------------------------------------------------------------- weights

    struct LayerWeights
    {
        const st::Tensor *input_ln, *post_attn_ln, *pre_ffw_ln, *post_ffw_ln, *layer_scalar;
        const st::Tensor *q_proj, *o_proj, *q_norm;
        // null on k_eq_v layers (v_proj) / on KV-shared layers (all three)
        const st::Tensor *k_proj, *v_proj, *k_norm;
        const st::Tensor *gate, *up, *down;
        // PLE (null when disabled)
        const st::Tensor *ple_gate = nullptr, *ple_proj = nullptr, *ple_norm = nullptr;
        // MoE (null when disabled)
        const st::Tensor *router_proj = nullptr, *router_scale = nullptr,
                         *per_expert_scale = nullptr;
        const st::Tensor *experts_gate_up = nullptr, *experts_down = nullptr;
        const st::Tensor *post_ffw_ln_1 = nullptr, *post_ffw_ln_2 = nullptr,
                         *pre_ffw_ln_2 = nullptr;
    };

    struct Weights
    {
        const st::Tensor *embed = nullptr;
        const st::Tensor *final_norm = nullptr;
        const st::Tensor *lm_head = nullptr; // null → tied to embed
        // PLE globals (null when disabled)
        const st::Tensor *embed_per_layer = nullptr;
        const st::Tensor *ple_model_proj = nullptr;
        const st::Tensor *ple_proj_norm = nullptr;
        std::vector<LayerWeights> layers;
        std::string prefix;
    };

    inline void check_shape(const st::Tensor &t, std::vector<int64_t> want)
    {
        if (t.shape != want)
        {
            std::string msg = t.name + ": shape [";
            for (auto s : t.shape)
                msg += std::to_string(s) + ",";
            msg += "] expected [";
            for (auto s : want)
                msg += std::to_string(s) + ",";
            msg += "]";
            throw std::runtime_error(msg);
        }
    }

    inline Weights bind_weights(hf::ModelFiles &mf, const Config &c)
    {
        Weights w;
        for (const char *p : {"model.language_model.", "language_model.", "model.", ""})
        {
            if (mf.has(std::string(p) + "embed_tokens.weight"))
            {
                w.prefix = p;
                break;
            }
        }
        if (w.prefix.empty() && !mf.has("embed_tokens.weight"))
            throw std::runtime_error("cannot find embed_tokens.weight under any known prefix");

        w.embed = &mf.tensor(w.prefix + "embed_tokens.weight");
        check_shape(*w.embed, {c.vocab_size, c.hidden_size});
        w.final_norm = &mf.tensor(w.prefix + "norm.weight");
        check_shape(*w.final_norm, {c.hidden_size});
        if (!c.tie_word_embeddings)
        {
            w.lm_head = &mf.tensor("lm_head.weight");
            check_shape(*w.lm_head, {c.vocab_size, c.hidden_size});
        }

        const int64_t P = c.hidden_size_per_layer_input;
        if (P > 0)
        {
            w.embed_per_layer = &mf.tensor(w.prefix + "embed_tokens_per_layer.weight");
            check_shape(*w.embed_per_layer,
                        {c.vocab_size_per_layer_input, c.num_hidden_layers * P});
            w.ple_model_proj = &mf.tensor(w.prefix + "per_layer_model_projection.weight");
            check_shape(*w.ple_model_proj, {c.num_hidden_layers * P, c.hidden_size});
            w.ple_proj_norm = &mf.tensor(w.prefix + "per_layer_projection_norm.weight");
            check_shape(*w.ple_proj_norm, {P});
        }

        for (int64_t i = 0; i < c.num_hidden_layers; ++i)
        {
            std::string lp = w.prefix + "layers." + std::to_string(i) + ".";
            int64_t D = c.layer_head_dim(i), nkv = c.layer_kv_heads(i), nq = c.num_attention_heads;
            int64_t I = c.layer_intermediate(i);
            LayerWeights lw{};
            auto T = [&](const std::string &n) -> const st::Tensor *
            { return &mf.tensor(lp + n); };
            lw.input_ln = T("input_layernorm.weight");
            lw.post_attn_ln = T("post_attention_layernorm.weight");
            lw.pre_ffw_ln = T("pre_feedforward_layernorm.weight");
            lw.post_ffw_ln = T("post_feedforward_layernorm.weight");
            lw.layer_scalar = T("layer_scalar");
            lw.q_proj = T("self_attn.q_proj.weight");
            lw.q_norm = T("self_attn.q_norm.weight");
            lw.o_proj = T("self_attn.o_proj.weight");
            if (!c.layer_is_kv_shared(i))
            {
                // NOTE: checkpoints may ship k/v tensors for shared layers too — HF
                // ignores them (_keys_to_ignore_on_load_unexpected); config governs.
                lw.k_proj = T("self_attn.k_proj.weight");
                lw.k_norm = T("self_attn.k_norm.weight");
                lw.v_proj = c.layer_k_eq_v(i) ? nullptr : T("self_attn.v_proj.weight");
                check_shape(*lw.k_proj, {nkv * D, c.hidden_size});
                check_shape(*lw.k_norm, {D});
                if (lw.v_proj)
                    check_shape(*lw.v_proj, {nkv * D, c.hidden_size});
            }
            lw.gate = T("mlp.gate_proj.weight");
            lw.up = T("mlp.up_proj.weight");
            lw.down = T("mlp.down_proj.weight");
            if (P > 0)
            {
                lw.ple_gate = T("per_layer_input_gate.weight");
                lw.ple_proj = T("per_layer_projection.weight");
                lw.ple_norm = T("post_per_layer_input_norm.weight");
                check_shape(*lw.ple_gate, {P, c.hidden_size});
                check_shape(*lw.ple_proj, {c.hidden_size, P});
                check_shape(*lw.ple_norm, {c.hidden_size});
            }
            if (c.enable_moe_block)
            {
                lw.router_proj = T("router.proj.weight");
                lw.router_scale = T("router.scale");
                lw.per_expert_scale = T("router.per_expert_scale");
                lw.experts_gate_up = T("experts.gate_up_proj");
                lw.experts_down = T("experts.down_proj");
                lw.post_ffw_ln_1 = T("post_feedforward_layernorm_1.weight");
                lw.post_ffw_ln_2 = T("post_feedforward_layernorm_2.weight");
                lw.pre_ffw_ln_2 = T("pre_feedforward_layernorm_2.weight");
                check_shape(*lw.router_proj, {c.num_experts, c.hidden_size});
                check_shape(*lw.router_scale, {c.hidden_size});
                check_shape(*lw.per_expert_scale, {c.num_experts});
                check_shape(*lw.experts_gate_up,
                            {c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size});
                check_shape(*lw.experts_down,
                            {c.num_experts, c.hidden_size, c.moe_intermediate_size});
                check_shape(*lw.post_ffw_ln_1, {c.hidden_size});
                check_shape(*lw.post_ffw_ln_2, {c.hidden_size});
                check_shape(*lw.pre_ffw_ln_2, {c.hidden_size});
            }

            for (auto *n : {lw.input_ln, lw.post_attn_ln, lw.pre_ffw_ln, lw.post_ffw_ln})
                check_shape(*n, {c.hidden_size});
            if (lw.layer_scalar->numel() != 1)
                throw std::runtime_error(lp + "layer_scalar: expected 1 element");
            check_shape(*lw.q_proj, {nq * D, c.hidden_size});
            check_shape(*lw.o_proj, {c.hidden_size, nq * D});
            check_shape(*lw.q_norm, {D});
            check_shape(*lw.gate, {I, c.hidden_size});
            check_shape(*lw.up, {I, c.hidden_size});
            check_shape(*lw.down, {c.hidden_size, I});
            w.layers.push_back(lw);
        }
        return w;
    }

    // ---------------------------------------------------------------- math kernels

    // Y[t,o] = sum_i W[o,i] * X[t,i].  W is a checkpoint tensor [out,in] (bf16/f32),
    // converted to f64 row by row. Parallel over output rows only; the reduction per
    // output element is sequential with a fixed 4-accumulator pattern → deterministic.
    //
    // dt != F64: weights are rounded to the storage dtype after conversion (identity
    // for bf16-stored tensors in bf16 mode; the from_pretrained load cast otherwise)
    // and each output element is rounded once after the exact-f64 accumulation —
    // nn.Linear semantics with an ideal (exact) accumulator. round_out=false skips
    // the output rounding (for biased linears, where bias joins before the single
    // materialization).
    inline void gemm_slice(const st::Tensor &W, int64_t base, const double *X, double *Y,
                           int64_t T, int64_t in, int64_t out,
                           prec::Dtype dt = prec::Dtype::F64, bool round_out = true)
    {
#pragma omp parallel
        {
            std::vector<double> wrow(static_cast<size_t>(in));
#pragma omp for schedule(static)
            for (int64_t o = 0; o < out; ++o)
            {
                st::to_f64(W, base + o * in, in, wrow.data());
                if (dt != prec::Dtype::F64)
                    for (int64_t i = 0; i < in; ++i)
                        wrow[size_t(i)] = prec::round_act(dt, wrow[size_t(i)]);
                for (int64_t t = 0; t < T; ++t)
                {
                    const double *x = X + t * in;
                    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    int64_t i = 0;
                    for (; i + 4 <= in; i += 4)
                    {
                        a0 += wrow[size_t(i)] * x[i];
                        a1 += wrow[size_t(i + 1)] * x[i + 1];
                        a2 += wrow[size_t(i + 2)] * x[i + 2];
                        a3 += wrow[size_t(i + 3)] * x[i + 3];
                    }
                    double tail = 0;
                    for (; i < in; ++i)
                        tail += wrow[size_t(i)] * x[i];
                    const double acc = ((a0 + a1) + (a2 + a3)) + tail;
                    Y[t * out + o] = round_out ? prec::round_act(dt, acc) : acc;
                }
            }
        }
    }

    inline void gemm(const st::Tensor &W, const double *X, double *Y, int64_t T, int64_t in,
                     int64_t out, prec::Dtype dt = prec::Dtype::F64, bool round_out = true)
    {
        check_shape(const_cast<st::Tensor &>(W), {out, in});
        gemm_slice(W, 0, X, Y, T, in, out, dt, round_out);
    }

    // load a small checkpoint vector as f64, rounded to the storage dtype
    inline void load_vec(const st::Tensor &t, int64_t base, int64_t n, double *dst,
                         prec::Dtype dt)
    {
        st::to_f64(t, base, n, dst);
        if (dt != prec::Dtype::F64)
            for (int64_t i = 0; i < n; ++i)
                dst[i] = prec::round_act(dt, dst[i]);
    }

    // Gemma4RMSNorm (L197-215): y = x * (mean(x^2) + eps)^(-1/2) [* w]; weight applied
    // directly (no 1+w). torch pow(·,-0.5) dispatches to rsqrt = 1/sqrt (measured ≤2 ulp
    // from ours), so the rsqrt here is two IEEE-exact hardware ops — no math library.
    // f32_compat replicates stock HF's `.float()` round-trip: square/mean/rsqrt/scale in
    // f32, result upcast — matching HF's cast placement; f32 sum order is ours (fixed).
    // dt != F64: internals stay exact f64 (stock's f32 upcast canonicalized upward, as
    // with softmax) and the output is rounded once at `.type_as(x)`.
    // Row-parallel; in-place safe (Y may alias X).
    inline void rmsnorm_rows(const double *X, const double *w, double eps, double *Y, int64_t rows,
                             int64_t dim, bool f32_compat = false,
                             prec::Dtype dt = prec::Dtype::F64)
    {
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r)
        {
            const double *x = X + r * dim;
            double *y = Y + r * dim;
            if (f32_compat)
            {
                float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                int64_t i = 0;
                for (; i + 4 <= dim; i += 4)
                {
                    float x0 = float(x[i]), x1 = float(x[i + 1]);
                    float x2 = float(x[i + 2]), x3 = float(x[i + 3]);
                    b0 += x0 * x0;
                    b1 += x1 * x1;
                    b2 += x2 * x2;
                    b3 += x3 * x3;
                }
                float ftail = 0;
                for (; i < dim; ++i)
                {
                    float xi = float(x[i]);
                    ftail += xi * xi;
                }
                float ms = (((b0 + b1) + (b2 + b3)) + ftail) / float(dim) + float(eps);
                float r5 = 1.0f / std::sqrt(ms);
                if (w)
                    for (i = 0; i < dim; ++i)
                        y[i] = double((float(x[i]) * r5) * float(w[i]));
                else
                    for (i = 0; i < dim; ++i)
                        y[i] = double(float(x[i]) * r5);
                continue;
            }
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4)
            {
                a0 += x[i] * x[i];
                a1 += x[i + 1] * x[i + 1];
                a2 += x[i + 2] * x[i + 2];
                a3 += x[i + 3] * x[i + 3];
            }
            double tail = 0;
            for (; i < dim; ++i)
                tail += x[i] * x[i];
            double ms = (((a0 + a1) + (a2 + a3)) + tail) / double(dim) + eps;
            double r5 = 1.0 / std::sqrt(ms);
            if (w)
                for (i = 0; i < dim; ++i)
                    y[i] = prec::round_act(dt, (x[i] * r5) * w[i]);
            else
                for (i = 0; i < dim; ++i)
                    y[i] = prec::round_act(dt, x[i] * r5);
        }
    }

    // ATen CPU gelu(approximate="tanh"): 0.5*x*(1+tanh(kBeta*(x + kKappa*x^3)))
    inline double gelu_tanh(double x)
    {
        constexpr double kBeta = M_SQRT2 * M_2_SQRTPI * 0.5;
        constexpr double kKappa = 0.044715;
        double x3 = x * x * x;
        return 0.5 * x * (1.0 + fmath::tanh(kBeta * (x + kKappa * x3)));
    }

    // ---------------------------------------------------------------- rope tables

    struct RopeTable
    {
        int64_t dim = 0;              // head_dim this table serves; dim/2 cos/sin values per position
        std::vector<double> cos, sin; // [T, dim/2]
    };

    // mirrors Gemma4TextRotaryEmbedding.compute_default_rope_parameters and
    // modeling_rope_utils._compute_proportional_rope_parameters. Pure mode computes the
    // tables in f64; f32_compat mirrors stock HF's f32 pipeline (f32 inv_freq, f32
    // position product, f32 trig — each via correctly-rounded f64→f32, matching torch
    // within ~1 ulp of f32). Angles are bounded by max_position_embeddings, far inside
    // fmath's reduction range (2^20·π/2).
    //
    // dt != F64 replicates the stock materialization chain: inv_freq is an f32 buffer
    // (f32 division/power steps as torch performs them), freqs = rnd32(pos · inv_freq)
    // (the f32 matmul is one exact-product rounding per element), and cos/sin round to
    // the storage dtype at the `.to(x.dtype)` cast — trig itself is exact f64 (stock's
    // f32 SLEEF trig lands within 1 ulp of it; differences survive the storage rounding
    // only at boundary-tie rate).
    inline RopeTable build_rope_table(const Config &c, const std::string &layer_type, int64_t T,
                                      bool f32_compat = false, prec::Dtype dt = prec::Dtype::F64)
    {
        const RopeParams &p = c.rope.at(layer_type);
        RopeTable rt;
        int64_t dim;
        int64_t rope_angles;
        if (p.rope_type == "default")
        {
            dim = c.head_dim ? c.head_dim : c.hidden_size / c.num_attention_heads;
            rope_angles = dim / 2;
        }
        else
        { // proportional
            if (layer_type == "full_attention" && c.global_head_dim) // head_dim_key="global_head_dim"
                dim = c.global_head_dim;
            else
                dim = c.head_dim ? c.head_dim : c.hidden_size / c.num_attention_heads;
            rope_angles = int64_t(std::floor(p.partial_rotary_factor * double(dim) / 2.0));
        }
        rt.dim = dim;
        const int64_t half = dim / 2;
        rt.cos.resize(size_t(T * half));
        rt.sin.resize(size_t(T * half));

        if (dt != prec::Dtype::F64)
        {
            // stock f32 buffer chain: exponent = f32(2j)/f32(dim); power and reciprocal
            // are single f32-rounded ops (exact core via fmath); /factor is an f32 div
            std::vector<float> inv32(static_cast<size_t>(half), 0.0f);
            for (int64_t j = 0; j < rope_angles; ++j)
            {
                float e = float(2 * j) / float(dim);
                float pw = float(fmath::pow(double(float(p.theta)), double(e)));
                inv32[size_t(j)] = 1.0f / pw;
            }
            if (p.rope_type != "default")
                for (auto &f : inv32)
                    f = f / float(p.factor);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < half; ++j)
                {
                    float ang = float(t) * inv32[size_t(j)];
                    rt.cos[size_t(t * half + j)] = prec::round_act(dt, fmath::cos(double(ang)));
                    rt.sin[size_t(t * half + j)] = prec::round_act(dt, fmath::sin(double(ang)));
                }
            return rt;
        }

        std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
        for (int64_t j = 0; j < rope_angles; ++j)
            inv_freq[size_t(j)] = 1.0 / fmath::pow(p.theta, double(2 * j) / double(dim));
        if (p.rope_type != "default")
            for (auto &f : inv_freq)
                f /= p.factor;
        if (f32_compat)
        {
            std::vector<float> inv32(static_cast<size_t>(half));
            for (int64_t j = 0; j < half; ++j)
                inv32[size_t(j)] = float(inv_freq[size_t(j)]);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < half; ++j)
                {
                    float ang = float(t) * inv32[size_t(j)];
                    rt.cos[size_t(t * half + j)] = double(float(fmath::cos(double(ang))));
                    rt.sin[size_t(t * half + j)] = double(float(fmath::sin(double(ang))));
                }
            return rt;
        }
        for (int64_t t = 0; t < T; ++t)
            for (int64_t j = 0; j < half; ++j)
            {
                double ang = double(t) * inv_freq[size_t(j)];
                rt.cos[size_t(t * half + j)] = fmath::cos(ang);
                rt.sin[size_t(t * half + j)] = fmath::sin(ang);
            }
        return rt;
    }

    // x' = x*cos + rotate_half(x)*sin over one head vector (L786-812).
    // dt != F64: torch materializes (x*cos), (rotate_half(x)*sin), and their sum as
    // three separate tensor ops — three roundings per element.
    inline void apply_rope(double *x, const RopeTable &rt, int64_t t, int64_t dim,
                           prec::Dtype dt = prec::Dtype::F64)
    {
        int64_t half = dim / 2;
        const double *c = &rt.cos[size_t(t * half)];
        const double *s = &rt.sin[size_t(t * half)];
        if (dt != prec::Dtype::F64)
        {
            for (int64_t j = 0; j < half; ++j)
            {
                double lo = x[j], hi = x[j + half];
                x[j] = prec::round_act(dt, prec::round_act(dt, lo * c[j]) +
                                               prec::round_act(dt, -hi * s[j]));
                x[j + half] = prec::round_act(dt, prec::round_act(dt, hi * c[j]) +
                                                      prec::round_act(dt, lo * s[j]));
            }
            return;
        }
        for (int64_t j = 0; j < half; ++j)
        {
            double lo = x[j], hi = x[j + half];
            x[j] = lo * c[j] - hi * s[j];
            x[j + half] = hi * c[j] + lo * s[j];
        }
    }

    // ---------------------------------------------------------------- MoE (L1299-1373, L1435-1447)

    // Router + experts on the pre-norm residual Hin [T,H]; writes expert mixture to
    // Out [T,H]. Pure mode routes in f64; compat replicates stock HF's f32 router
    // softmax (4th f32 site). Per-token accumulation over experts is in ascending
    // expert order, matching HF's expert loop + index_add_.
    //
    // dt != F64: router logits materialize at storage dtype; the router softmax output
    // is an f32 tensor in stock (probabilities, top-k, renormalization, per-expert
    // scale all live in f32 — rnd32 at each op); the expert-output × weight product is
    // an f32 tensor (dtype promotion), rounded to storage at `.to()` and accumulated
    // one rounding per expert (index_add_).
    inline void moe_forward(const Config &c, const LayerWeights &lw, const double *Hin, int64_t T,
                            double *Out, bool compat, prec::Dtype dt = prec::Dtype::F64)
    {
        const int64_t H = c.hidden_size, E = c.num_experts, K = c.top_k_experts;
        const int64_t Im = c.moe_intermediate_size;
        const bool lp = dt != prec::Dtype::F64;

        // router: rs = (RMSNorm_noweight(h) * scale) * H^-0.5; scores = rs @ W^T
        std::vector<double> rn(size_t(T * H)), scores(size_t(T * E)), rscale(static_cast<size_t>(H));
        rmsnorm_rows(Hin, nullptr, c.rms_norm_eps, rn.data(), T, H, compat, dt);
        load_vec(*lw.router_scale, 0, H, rscale.data(), dt);
        const double root =
            lp ? prec::round_f32(1.0 / std::sqrt(double(H))) // scalar in f32 opmath
               : 1.0 / std::sqrt(double(H));                 // scalar_root_size = H**-0.5
#pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < T * H; ++j)
        {
            if (lp)
                rn[size_t(j)] = prec::round_act(
                    dt, prec::round_act(dt, rn[size_t(j)] * rscale[size_t(j % H)]) * root);
            else
                rn[size_t(j)] = (rn[size_t(j)] * rscale[size_t(j % H)]) * root;
        }
        gemm(*lw.router_proj, rn.data(), scores.data(), T, H, E, dt);

        std::vector<double> pes(static_cast<size_t>(E));
        load_vec(*lw.per_expert_scale, 0, E, pes.data(), dt);

        // per-token: softmax -> top-k (ties -> lower index) -> renormalize -> per-expert scale
        std::vector<int64_t> sel_idx(size_t(T * K));
        std::vector<double> sel_w(size_t(T * K));
#pragma omp parallel for schedule(static)
        for (int64_t t = 0; t < T; ++t)
        {
            double *s = &scores[size_t(t * E)];
            if (compat)
            {
                float m32 = -HUGE_VALF;
                for (int64_t e = 0; e < E; ++e)
                    m32 = std::max(m32, float(s[e]));
                float sum32 = 0;
                for (int64_t e = 0; e < E; ++e)
                {
                    float p = float(fmath::exp(double(float(s[e]) - m32)));
                    s[e] = double(p);
                    sum32 += p;
                }
                for (int64_t e = 0; e < E; ++e)
                    s[e] = double(float(s[e]) / sum32);
            }
            else
            {
                double mx = -HUGE_VAL;
                for (int64_t e = 0; e < E; ++e)
                    mx = std::max(mx, s[e]);
                double sum = 0;
                for (int64_t e = 0; e < E; ++e)
                {
                    s[e] = fmath::exp(s[e] - mx);
                    sum += s[e];
                }
                for (int64_t e = 0; e < E; ++e)
                    s[e] = lp ? prec::round_f32(s[e] / sum) // stock softmax output is f32
                              : s[e] / sum;
            }
            // top-k by probability, lower index on exact ties
            for (int64_t k = 0; k < K; ++k)
            {
                int64_t best = -1;
                double bv = -HUGE_VAL;
                for (int64_t e = 0; e < E; ++e)
                {
                    bool taken = false;
                    for (int64_t kk = 0; kk < k; ++kk)
                        if (sel_idx[size_t(t * K + kk)] == e)
                            taken = true;
                    if (!taken && s[e] > bv)
                    {
                        bv = s[e];
                        best = e;
                    }
                }
                sel_idx[size_t(t * K + k)] = best;
                sel_w[size_t(t * K + k)] = s[best];
            }
            if (compat)
            { // renormalization happens on the f32 tensor in stock HF
                float ws = 0;
                for (int64_t k = 0; k < K; ++k)
                    ws += float(sel_w[size_t(t * K + k)]);
                for (int64_t k = 0; k < K; ++k)
                    sel_w[size_t(t * K + k)] =
                        double(float(sel_w[size_t(t * K + k)]) / ws) * pes[size_t(sel_idx[size_t(t * K + k)])];
            }
            else if (lp)
            { // f32 tensor throughout: /= sum and * per_expert_scale round per op
                double ws = 0;
                for (int64_t k = 0; k < K; ++k)
                    ws += sel_w[size_t(t * K + k)];
                for (int64_t k = 0; k < K; ++k)
                    sel_w[size_t(t * K + k)] = prec::round_f32(
                        prec::round_f32(sel_w[size_t(t * K + k)] / ws) *
                        pes[size_t(sel_idx[size_t(t * K + k)])]);
            }
            else
            {
                double ws = 0;
                for (int64_t k = 0; k < K; ++k)
                    ws += sel_w[size_t(t * K + k)];
                for (int64_t k = 0; k < K; ++k)
                    sel_w[size_t(t * K + k)] =
                        (sel_w[size_t(t * K + k)] / ws) * pes[size_t(sel_idx[size_t(t * K + k)])];
            }
        }

        // experts input: pre_feedforward_layernorm_2(residual)
        std::vector<double> xin(size_t(T * H)), lnw2(static_cast<size_t>(H));
        load_vec(*lw.pre_ffw_ln_2, 0, H, lnw2.data(), dt);
        rmsnorm_rows(Hin, lnw2.data(), c.rms_norm_eps, xin.data(), T, H, compat, dt);

        for (int64_t j = 0; j < T * H; ++j)
            Out[size_t(j)] = 0.0;

        // expert loop ascending (deterministic accumulation order per token)
        std::vector<std::vector<std::pair<int64_t, double>>> routed(static_cast<size_t>(E));
        for (int64_t t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k)
                routed[size_t(sel_idx[size_t(t * K + k)])].push_back({t, sel_w[size_t(t * K + k)]});

        std::vector<double> Xe, A, Dn;
        for (int64_t e = 0; e < E; ++e)
        {
            const auto &toks = routed[size_t(e)];
            if (toks.empty())
                continue;
            const int64_t n = int64_t(toks.size());
            Xe.resize(size_t(n * H));
            A.resize(size_t(n * 2 * Im));
            Dn.resize(size_t(n * H));
            for (int64_t r = 0; r < n; ++r)
                std::memcpy(&Xe[size_t(r * H)], &xin[size_t(toks[size_t(r)].first * H)], size_t(H) * 8);
            // gate_up: [2*Im, H] slice of [E, 2*Im, H]; first Im rows = gate (chunk dim=-1)
            gemm_slice(*lw.experts_gate_up, e * 2 * Im * H, Xe.data(), A.data(), n, H, 2 * Im, dt);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t r = 0; r < n; ++r)
                for (int64_t i = 0; i < Im; ++i)
                {
                    if (lp)
                    {
                        const double a = prec::round_act(
                            dt, prec::gelu_tanh_f32chain(A[size_t(r * 2 * Im + i)],
                                                         [](double v)
                                                         { return fmath::tanh(v); }));
                        A[size_t(r * 2 * Im + i)] =
                            prec::round_act(dt, a * A[size_t(r * 2 * Im + Im + i)]);
                    }
                    else
                        A[size_t(r * 2 * Im + i)] =
                            gelu_tanh(A[size_t(r * 2 * Im + i)]) * A[size_t(r * 2 * Im + Im + i)];
                }
            // compact activations to [n, Im] stride for the down gemm
            for (int64_t r = 1; r < n; ++r)
                std::memmove(&A[size_t(r * Im)], &A[size_t(r * 2 * Im)], size_t(Im) * 8);
            gemm_slice(*lw.experts_down, e * H * Im, A.data(), Dn.data(), n, Im, H, dt);
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < n; ++r)
            {
                const double wgt = toks[size_t(r)].second;
                double *out_row = Out + toks[size_t(r)].first * H;
                const double *d = &Dn[size_t(r * H)];
                if (lp)
                    for (int64_t j = 0; j < H; ++j)
                        out_row[j] = prec::round_act(
                            dt, out_row[j] + prec::round_act(dt, prec::round_f32(wgt * d[j])));
                else
                    for (int64_t j = 0; j < H; ++j)
                        out_row[j] += wgt * d[j];
            }
        }
    }

    // ---------------------------------------------------------------- forward

    struct ForwardHooks
    {
        // called with (index, data[T*width], width); index convention matches HF
        // output_hidden_states: 0 = scaled embedding, i+1 = output of layer i
        // (i < L-1), L = final-norm output.
        virtual void on_hidden(int64_t index, const double *data, int64_t width) {}
        virtual ~ForwardHooks() = default;
    };

    // What an MTP assistant needs from the backbone prefill: the full-length
    // post-norm post-rope K/V of the last layer of each layer type
    // (store_full_length_kv, L1207-1210) and the final-normed hidden state of the
    // last position (hidden_states[-1][:, -1]).
    struct MtpCapture
    {
        std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> shared_kv;
        std::vector<double> final_hidden_last;
        int64_t kv_len = 0;
    };

    struct ForwardOptions
    {
        ForwardHooks *hooks = nullptr;
        // Replicate stock HF's three hard-coded f32 sites (RMSNorm internals, RoPE
        // tables, attention softmax) instead of pure f64. Matches stock HF-f64 within
        // f32 library/reduction noise; everything else stays f64. Default: pure f64.
        bool hf_f32_compat = false;
        // Storage dtype of the executed model. F64 = the pure oracle. BF16/F16
        // replicate a bf16/f16 execution: weights and every tensor HF materializes
        // are rounded to the storage dtype at exactly those points, with exact f64
        // arithmetic in between (upcast compute regions — norm/softmax internals —
        // canonicalized to f64). Incompatible with hf_f32_compat.
        prec::Dtype dtype = prec::Dtype::F64;
        // dtype != F64 only: skip the bf16/f16 materialization of attention scores
        // and probabilities (S and P), rounding only the attention output — the
        // semantics of a fused flash/sdpa kernel instead of HF's eager path.
        bool attn_flash = false;
        MtpCapture *mtp_capture = nullptr;
        // multimodal: soft tokens (row-major [n_soft, H]) scattered over positions
        // whose mm token type is 1|2 (image/video), in order (L2319-2351)
        const std::vector<double> *mm_soft = nullptr;
        const std::vector<int> *mm_types = nullptr;      // [T]; 0 text, 1 image, 2 video, 3 audio
        const std::vector<double> *audio_soft = nullptr; // scattered at type-3 positions
    };

    inline std::vector<double> forward(const Config &c, Weights &w, hf::ModelFiles & /*mf*/,
                                       const std::vector<int64_t> &ids,
                                       const ForwardOptions &opt = {})
    {
        ForwardHooks *hooks = opt.hooks;
        const bool compat = opt.hf_f32_compat;
        const prec::Dtype dt = opt.dtype;
        const bool lp = dt != prec::Dtype::F64;
        if (compat && lp)
            throw std::runtime_error("--hf-f32-compat is an f64-mode option; not valid with --dtype");
        auto rnd = [dt](double x)
        { return prec::round_act(dt, x); };
        const int64_t T = int64_t(ids.size()), H = c.hidden_size, nq = c.num_attention_heads;
        const int64_t V = c.vocab_size, L = c.num_hidden_layers;
        if (T < 1)
            throw std::runtime_error("empty prompt");
        if (T > c.max_position_embeddings)
            throw std::runtime_error("prompt longer than max_position_embeddings");
        for (int64_t id : ids)
            if (id < 0 || id >= V)
                throw std::runtime_error("token id out of range: " + std::to_string(id));

        // rope tables per layer type present in the model
        std::map<std::string, RopeTable> rope;
        for (const auto &lt : c.layer_types)
            if (!rope.count(lt))
                rope[lt] = build_rope_table(c, lt, T, compat, dt);

        // 1. scaled embedding (L1465-1476, L1607-1610). The embed_scale buffer is
        // materialized at the storage dtype (bf16(f32(sqrt(H))) in a bf16 run —
        // HF's own comment at L1607 documents sqrt(3072) becoming 55.5).
        const double embed_scale = rnd(std::sqrt(double(H)));
        std::vector<double> h(size_t(T * H));
        // multimodal: image/video positions embed as PAD (L2323-2327) and are then
        // overwritten by the soft tokens (masked_scatter, L2349); the PAD-substituted
        // ids also drive the PLE token component (L2329-2333)
        std::vector<int64_t> llm_ids = ids;
        std::vector<int64_t> block_id(static_cast<size_t>(T), -1);
        std::vector<int64_t> block_end_of(static_cast<size_t>(T), 0);
        std::vector<int64_t> block_start_of(static_cast<size_t>(T), 0);
        if (opt.mm_types)
        {
            if (int64_t(opt.mm_types->size()) != T)
                throw std::runtime_error("mm_types length mismatch");
            int64_t grp = -1;
            bool prev_vis = false;
            for (int64_t t = 0; t < T; ++t)
            {
                const int ty = (*opt.mm_types)[size_t(t)];
                const bool vis = (ty == 1 || ty == 2);
                if (vis)
                {
                    if (!prev_vis)
                        ++grp;
                    block_id[size_t(t)] = grp;
                }
                if (vis || ty == 3) // audio positions also embed as PAD (L2325-2327)
                    llm_ids[size_t(t)] = c.pad_token_id;
                prev_vis = vis;
            }
            for (int64_t t = T - 1; t >= 0; --t) // block end per position, for the mask
                block_end_of[size_t(t)] = (block_id[size_t(t)] >= 0 && t + 1 < T &&
                                           block_id[size_t(t + 1)] == block_id[size_t(t)])
                                              ? block_end_of[size_t(t + 1)]
                                              : t;
            for (int64_t t = 0; t < T; ++t) // block start per position
                block_start_of[size_t(t)] = (block_id[size_t(t)] >= 0 && t > 0 &&
                                             block_id[size_t(t - 1)] == block_id[size_t(t)])
                                                ? block_start_of[size_t(t - 1)]
                                                : t;
        }
        for (int64_t t = 0; t < T; ++t)
        {
            load_vec(*w.embed, llm_ids[size_t(t)] * H, H, &h[size_t(t * H)], dt);
            for (int64_t j = 0; j < H; ++j)
                h[size_t(t * H + j)] = rnd(h[size_t(t * H + j)] * embed_scale);
        }
        if (opt.mm_soft)
        {
            const int64_t n_soft = int64_t(opt.mm_soft->size()) / H;
            int64_t s = 0;
            for (int64_t t = 0; t < T; ++t)
                if (block_id[size_t(t)] >= 0)
                {
                    if (s >= n_soft)
                        throw std::runtime_error("fewer soft tokens than image positions");
                    std::copy(opt.mm_soft->begin() + s * H, opt.mm_soft->begin() + (s + 1) * H,
                              h.begin() + t * H);
                    ++s;
                }
            if (s != n_soft)
                throw std::runtime_error("soft token count != image positions");
        }
        if (opt.audio_soft)
        {
            const int64_t n_soft = int64_t(opt.audio_soft->size()) / H;
            int64_t s = 0;
            for (int64_t t = 0; t < T; ++t)
                if (opt.mm_types && (*opt.mm_types)[size_t(t)] == 3)
                {
                    if (s >= n_soft)
                        throw std::runtime_error("fewer audio soft tokens than audio positions");
                    std::copy(opt.audio_soft->begin() + s * H,
                              opt.audio_soft->begin() + (s + 1) * H, h.begin() + t * H);
                    ++s;
                }
            if (s != n_soft)
                throw std::runtime_error("audio soft token count != audio positions");
        }
        if (hooks)
            hooks->on_hidden(0, h.data(), H);

        // PLE precompute (L1744-1821): ple[t, l, :] used by layer l's PLE block
        const int64_t P = c.hidden_size_per_layer_input;
        std::vector<double> ple;
        if (P > 0)
        {
            for (int64_t id : llm_ids)
                if (id >= c.vocab_size_per_layer_input)
                    throw std::runtime_error("token id out of PLE vocab range");
            ple.resize(size_t(T * L * P));
            // embed_tokens_per_layer scale buffer, materialized at storage dtype
            const double token_scale = rnd(std::sqrt(double(P)));
#pragma omp parallel for schedule(static)
            for (int64_t t = 0; t < T; ++t)
            {
                load_vec(*w.embed_per_layer, llm_ids[size_t(t)] * L * P, L * P,
                         &ple[size_t(t * L * P)], dt);
                for (int64_t j = 0; j < L * P; ++j)
                    ple[size_t(t * L * P + j)] = rnd(ple[size_t(t * L * P + j)] * token_scale);
            }
            std::vector<double> proj(size_t(T * L * P));
            gemm(*w.ple_model_proj, h.data(), proj.data(), T, H, L * P, dt);
            // per_layer_model_projection_scale: python-float scalar (f32 in opmath)
            const double proj_scale = lp ? prec::round_f32(1.0 / std::sqrt(double(H)))
                                         : 1.0 / std::sqrt(double(H));
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < T * L * P; ++j)
                proj[size_t(j)] = rnd(proj[size_t(j)] * proj_scale);
            std::vector<double> pnw(static_cast<size_t>(P));
            load_vec(*w.ple_proj_norm, 0, P, pnw.data(), dt);
            rmsnorm_rows(proj.data(), pnw.data(), c.rms_norm_eps, proj.data(), T * L, P, compat, dt);
            // per_layer_input_scale = 2**-0.5 (python-float scalar); (a + b) * s is two ops
            const double comb = lp ? prec::round_f32(std::sqrt(0.5)) : std::sqrt(0.5);
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < T * L * P; ++j)
                ple[size_t(j)] = rnd(rnd(proj[size_t(j)] + ple[size_t(j)]) * comb);
        }

        // KV sharing (L1204-1210): which layer stores full-length K/V per layer type
        std::map<std::string, int64_t> kv_store;
        std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> shared_kv;
        for (int64_t i = c.first_kv_shared(); i < L && i >= 0; ++i)
            if (!kv_store.count(c.layer_types[size_t(i)]))
                kv_store[c.layer_types[size_t(i)]] = c.kv_store_layer(c.layer_types[size_t(i)]);
        if (opt.mtp_capture) // MTP: store the last layer of every type present
            for (const auto &lt : c.layer_types)
                if (!kv_store.count(lt))
                    kv_store[lt] = c.kv_store_layer(lt);

        // scratch buffers sized for the largest layer type
        int64_t maxD = 0, maxKV = 0, maxI = 0;
        for (int64_t i = 0; i < L; ++i)
        {
            maxD = std::max(maxD, c.layer_head_dim(i));
            maxKV = std::max(maxKV, c.layer_kv_heads(i) * c.layer_head_dim(i));
            maxI = std::max(maxI, c.layer_intermediate(i));
        }
        std::vector<double> xn(size_t(T * H)), attn_out(size_t(T * H));
        std::vector<double> Q(size_t(T * nq * maxD)), K(size_t(T * maxKV)), Vv(size_t(T * maxKV));
        std::vector<double> O(size_t(T * nq * maxD));
        std::vector<double> G(size_t(T * maxI)), U(size_t(T * maxI)), M(size_t(T * H));
        std::vector<double> moe_out(c.enable_moe_block ? size_t(T * H) : 0);
        std::vector<double> PG(P > 0 ? size_t(T * P) : 0), PH(P > 0 ? size_t(T * H) : 0);
#ifdef _OPENMP
        int max_threads = omp_get_max_threads();
#else
        int max_threads = 1;
#endif
        std::vector<std::vector<double>> score_scratch(static_cast<size_t>(max_threads), std::vector<double>(static_cast<size_t>(T)));

        std::vector<double> qnw(static_cast<size_t>(maxD)), knw(static_cast<size_t>(maxD));

        for (int64_t li = 0; li < L; ++li)
        {
            const LayerWeights &lw = w.layers[size_t(li)];
            const bool sliding = c.layer_is_sliding(li);
            const int64_t D = c.layer_head_dim(li), half = D / 2;
            const int64_t nkv = c.layer_kv_heads(li), groups = nq / nkv;
            const int64_t I = c.layer_intermediate(li);
            const bool kv_shared = c.layer_is_kv_shared(li);
            const RopeTable &rt = rope.at(c.layer_types[size_t(li)]);
            if (rt.dim != D)
                throw std::runtime_error("rope table dim mismatch on layer " + std::to_string(li));

            std::vector<double> lnw(static_cast<size_t>(H));

            // ---- attention block
            load_vec(*lw.input_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(h.data(), lnw.data(), c.rms_norm_eps, xn.data(), T, H, compat, dt);

            gemm(*lw.q_proj, xn.data(), Q.data(), T, H, nq * D, dt);
            load_vec(*lw.q_norm, 0, D, qnw.data(), dt);
            rmsnorm_rows(Q.data(), qnw.data(), c.rms_norm_eps, Q.data(), T * nq, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t t = 0; t < T; ++t)
                for (int64_t hh = 0; hh < nq; ++hh)
                    apply_rope(&Q[size_t((t * nq + hh) * D)], rt, t, D, dt);

            const double *Kp, *Vp;
            if (kv_shared)
            {
                // reuse full-length K/V from the last non-shared layer of this type
                // (L1254-1261); Q above is still this layer's own projection
                auto it = shared_kv.find(c.layer_types[size_t(li)]);
                if (it == shared_kv.end())
                    throw std::runtime_error("shared KV not stored for layer " + std::to_string(li));
                Kp = it->second.first.data();
                Vp = it->second.second.data();
            }
            else
            {
                gemm(*lw.k_proj, xn.data(), K.data(), T, H, nkv * D, dt);
                if (lw.v_proj)
                {
                    gemm(*lw.v_proj, xn.data(), Vv.data(), T, H, nkv * D, dt);
                }
                else
                {
                    // attention_k_eq_v: V is the raw k_proj output *before* k_norm (L1263-1264)
                    std::memcpy(Vv.data(), K.data(), size_t(T * nkv * D) * 8);
                }
                // k_norm → rope (L1266-1267); v_norm, no rope (L1270)
                load_vec(*lw.k_norm, 0, D, knw.data(), dt);
                rmsnorm_rows(K.data(), knw.data(), c.rms_norm_eps, K.data(), T * nkv, D, compat, dt);
                rmsnorm_rows(Vv.data(), nullptr, c.rms_norm_eps, Vv.data(), T * nkv, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t g = 0; g < nkv; ++g)
                        apply_rope(&K[size_t((t * nkv + g) * D)], rt, t, D, dt);
                auto st_it = kv_store.find(c.layer_types[size_t(li)]);
                if (st_it != kv_store.end() && st_it->second == li)
                { // store_full_length_kv (L1275-1276)
                    shared_kv[c.layer_types[size_t(li)]] = {
                        std::vector<double>(K.begin(), K.begin() + T * nkv * D),
                        std::vector<double>(Vv.begin(), Vv.begin() + T * nkv * D)};
                }
                Kp = K.data();
                Vp = Vv.data();
            }

            // eager attention, scaling = 1.0 (L1200), masked keys excluded exactly
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t hh = 0; hh < nq; ++hh)
            {
                for (int64_t tq = 0; tq < T; ++tq)
                {
#ifdef _OPENMP
                    double *scores = score_scratch[size_t(omp_get_thread_num())].data();
#else
                    double *scores = score_scratch[0].data();
#endif
                    const int64_t g = hh / groups;
                    const int64_t lo = sliding ? std::max<int64_t>(0, tq - c.sliding_window + 1) : 0;
                    // sliding layers with mm inputs: AND(window, OR(causal, same image
                    // block)) reduces to the contiguous range [lo, max(tq, block_end)]
                    // (create_masks_for_vision_model, L2152-2158); full layers stay causal
                    // multimodal ranges ("vision" mode only):
                    //  gemma4 (create_masks_for_vision_model): full = causal;
                    //    sliding = AND(window, OR(causal, block)) -> [lo, max(tq, be)]
                    //  gemma4_unified (block_sequence_ids through create_masks_for_
                    //    generate, Gemma3-style): block OR'd UNwindowed on BOTH types
                    //    -> full [0, max(tq, be)]; sliding [min(lo, bs), max(tq, be)]
                    int64_t lo2 = lo, hi = tq;
                    if (opt.mm_types && c.use_bidirectional_attention == "vision" &&
                        block_id[size_t(tq)] >= 0)
                    {
                        if (c.unified_arch)
                        {
                            hi = std::max(tq, block_end_of[size_t(tq)]);
                            if (sliding)
                                lo2 = std::min(lo, block_start_of[size_t(tq)]);
                        }
                        else if (sliding)
                        {
                            hi = std::max(tq, block_end_of[size_t(tq)]);
                        }
                    }
                    const double *q = &Q[size_t((tq * nq + hh) * D)];
                    double mx = -HUGE_VAL;
                    for (int64_t tk = lo2; tk <= hi; ++tk)
                    {
                        const double *k = &Kp[size_t((tk * nkv + g) * D)];
                        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        int64_t d = 0;
                        for (; d + 4 <= D; d += 4)
                        {
                            a0 += q[d] * k[d];
                            a1 += q[d + 1] * k[d + 1];
                            a2 += q[d + 2] * k[d + 2];
                            a3 += q[d + 3] * k[d + 3];
                        }
                        double sc = (a0 + a1) + (a2 + a3);
                        if (lp && !opt.attn_flash) // eager: S materializes at storage dtype
                            sc = prec::round_act(dt, sc);
                        scores[tk] = sc;
                        mx = std::max(mx, sc);
                    }
                    if (compat)
                    {
                        // stock HF: softmax(dtype=float32) — scores cast to f32 first
                        // (L854); max/sub/exp/sum/div in f32, probs upcast to f64
                        float m32 = -HUGE_VALF;
                        for (int64_t tk = lo2; tk <= hi; ++tk)
                            m32 = std::max(m32, float(scores[tk]));
                        float sum32 = 0;
                        for (int64_t tk = lo2; tk <= hi; ++tk)
                        {
                            float e = float(fmath::exp(double(float(scores[tk]) - m32)));
                            scores[tk] = e;
                            sum32 += e;
                        }
                        for (int64_t tk = lo2; tk <= hi; ++tk)
                            scores[tk] = double(float(scores[tk]) / sum32);
                    }
                    else
                    {
                        double sum = 0;
                        for (int64_t tk = lo2; tk <= hi; ++tk)
                        {
                            scores[tk] = fmath::exp(scores[tk] - mx);
                            sum += scores[tk];
                        }
                        if (lp && !opt.attn_flash) // P materializes at `.to(query.dtype)`
                            for (int64_t tk = lo2; tk <= hi; ++tk)
                                scores[tk] = prec::round_act(dt, scores[tk] / sum);
                        else
                            for (int64_t tk = lo2; tk <= hi; ++tk)
                                scores[tk] = scores[tk] / sum;
                    }
                    double *o = &O[size_t((tq * nq + hh) * D)];
                    for (int64_t d = 0; d < D; ++d)
                        o[d] = 0.0;
                    for (int64_t tk = lo2; tk <= hi; ++tk)
                    {
                        const double p = scores[tk];
                        const double *v = &Vp[size_t((tk * nkv + g) * D)];
                        for (int64_t d = 0; d < D; ++d)
                            o[d] += p * v[d];
                    }
                    if (lp) // P @ V materializes once
                        for (int64_t d = 0; d < D; ++d)
                            o[d] = prec::round_act(dt, o[d]);
                }
            }
            gemm(*lw.o_proj, O.data(), attn_out.data(), T, nq * D, H, dt);

            // h = residual + post_attention_layernorm(attn_out)   (L1428-1429)
            load_vec(*lw.post_attn_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(attn_out.data(), lnw.data(), c.rms_norm_eps, attn_out.data(), T, H,
                         compat, dt);
            for (size_t j = 0; j < size_t(T * H); ++j)
                h[j] = rnd(h[j] + attn_out[j]);

            // ---- MLP block (L1431-1450)
            load_vec(*lw.pre_ffw_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(h.data(), lnw.data(), c.rms_norm_eps, xn.data(), T, H, compat, dt);
            gemm(*lw.gate, xn.data(), G.data(), T, H, I, dt);
            gemm(*lw.up, xn.data(), U.data(), T, H, I, dt);
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < T * I; ++j)
            {
                if (lp)
                {
                    const double a = prec::round_act(
                        dt, prec::gelu_tanh_f32chain(G[size_t(j)], [](double v)
                                                     { return fmath::tanh(v); }));
                    G[size_t(j)] = prec::round_act(dt, a * U[size_t(j)]);
                }
                else
                    G[size_t(j)] = gelu_tanh(G[size_t(j)]) * U[size_t(j)];
            }
            gemm(*lw.down, G.data(), M.data(), T, I, H, dt);

            if (c.enable_moe_block)
            { // L1435-1447: combine dense MLP and expert mixture
                load_vec(*lw.post_ffw_ln_1, 0, H, lnw.data(), dt);
                rmsnorm_rows(M.data(), lnw.data(), c.rms_norm_eps, M.data(), T, H, compat, dt); // h1
                // router/experts operate on the pre-norm residual, which is still in h
                moe_forward(c, lw, h.data(), T, moe_out.data(), compat, dt);
                load_vec(*lw.post_ffw_ln_2, 0, H, lnw.data(), dt);
                rmsnorm_rows(moe_out.data(), lnw.data(), c.rms_norm_eps, moe_out.data(), T, H,
                             compat, dt); // h2
                for (size_t j = 0; j < size_t(T * H); ++j)
                    M[j] = rnd(M[j] + moe_out[j]);
            }

            load_vec(*lw.post_ffw_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(M.data(), lnw.data(), c.rms_norm_eps, M.data(), T, H, compat, dt);
            for (size_t j = 0; j < size_t(T * H); ++j)
                h[j] = rnd(h[j] + M[j]);

            if (P > 0)
            { // PLE block (L1452-1459), before layer_scalar
                gemm(*lw.ple_gate, h.data(), PG.data(), T, H, P, dt);
#pragma omp parallel for schedule(static) collapse(2)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t p = 0; p < P; ++p)
                    {
                        if (lp)
                        {
                            const double a = prec::round_act(
                                dt, prec::gelu_tanh_f32chain(PG[size_t(t * P + p)], [](double v)
                                                             { return fmath::tanh(v); }));
                            PG[size_t(t * P + p)] =
                                prec::round_act(dt, a * ple[size_t((t * L + li) * P + p)]);
                        }
                        else
                            PG[size_t(t * P + p)] = gelu_tanh(PG[size_t(t * P + p)]) *
                                                    ple[size_t((t * L + li) * P + p)];
                    }
                gemm(*lw.ple_proj, PG.data(), PH.data(), T, P, H, dt);
                load_vec(*lw.ple_norm, 0, H, lnw.data(), dt);
                rmsnorm_rows(PH.data(), lnw.data(), c.rms_norm_eps, PH.data(), T, H, compat, dt);
                for (size_t j = 0; j < size_t(T * H); ++j)
                    h[j] = rnd(h[j] + PH[j]);
            }

            // h *= layer_scalar (L1461); trained bf16 scalar, exact in f64
            double ls;
            load_vec(*lw.layer_scalar, 0, 1, &ls, dt);
            for (size_t j = 0; j < size_t(T * H); ++j)
                h[j] = rnd(h[j] * ls);

            if (hooks && li < L - 1)
                hooks->on_hidden(li + 1, h.data(), H);
        }

        // final norm (L1736) + tied lm_head + softcap (L2590-2597)
        std::vector<double> fnw(static_cast<size_t>(H));
        load_vec(*w.final_norm, 0, H, fnw.data(), dt);
        rmsnorm_rows(h.data(), fnw.data(), c.rms_norm_eps, h.data(), T, H, compat, dt);
        if (hooks)
            hooks->on_hidden(L, h.data(), H);

        if (opt.mtp_capture)
        {
            opt.mtp_capture->shared_kv = std::move(shared_kv);
            opt.mtp_capture->final_hidden_last.assign(h.begin() + (T - 1) * H, h.begin() + T * H);
            opt.mtp_capture->kv_len = T;
        }

        std::vector<double> logits(size_t(T * V));
        gemm(w.lm_head ? *w.lm_head : *w.embed, h.data(), logits.data(), T, H, V, dt);
        if (c.final_logit_softcapping != 0.0)
        {
            // three separate tensor ops in HF (L1896-1899): /cap, tanh, *cap
            const double cap = c.final_logit_softcapping;
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < T * V; ++j)
            {
                if (lp)
                    logits[size_t(j)] =
                        rnd(rnd(fmath::tanh(rnd(logits[size_t(j)] / cap))) * cap);
                else
                    logits[size_t(j)] = fmath::tanh(logits[size_t(j)] / cap) * cap;
            }
        }
        return logits;
    }

} // namespace gemma4
