// MTP ("-assistant") drafting for Gemma 4, mirroring
// models/gemma4_assistant/modeling_gemma4_assistant.py and the MTP candidate
// generator in generation/candidate_generator.py (see ARCHITECTURE.md).
//
// The assistant is a small all-KV-shared Gemma4 text stack: every layer's K/V
// come from the backbone prefill (MtpCapture); only Q is computed per layer.
// Drafting runs q_len = 1 at the constant position (prompt length - 1), greedy.
#pragma once

#include "gemma4.hpp"

namespace gemma4
{

    struct AssistantConfig
    {
        Config text;
        int64_t backbone_hidden = 0;
        bool use_ordered_embeddings = false;
        int64_t num_centroids = 0, centroid_top_k = 0;
    };

    inline AssistantConfig parse_assistant_config(const minijson::Value &root)
    {
        AssistantConfig a;
        a.text = parse_config(root);
        a.backbone_hidden = root.at("backbone_hidden_size").as_int();
        if (const auto *v = root.opt("use_ordered_embeddings"))
            a.use_ordered_embeddings = v->as_bool();
        if (const auto *v = root.opt("num_centroids"))
            a.num_centroids = v->as_int();
        if (const auto *v = root.opt("centroid_intermediate_top_k"))
            a.centroid_top_k = v->as_int();
        // configuration_gemma4_assistant.validate_architecture
        if (a.text.num_kv_shared_layers != a.text.num_hidden_layers)
            throw std::runtime_error("assistant: all layers must be KV-shared");
        if (a.text.hidden_size_per_layer_input || a.text.enable_moe_block ||
            a.text.use_double_wide_mlp)
            throw std::runtime_error("assistant: PLE/MoE/double-wide not allowed");
        if (a.use_ordered_embeddings)
        {
            if (a.num_centroids < 1 || a.text.vocab_size % a.num_centroids != 0)
                throw std::runtime_error("assistant: num_centroids must divide vocab_size");
            if (a.centroid_top_k < 1 || a.centroid_top_k > a.num_centroids)
                throw std::runtime_error("assistant: bad centroid_intermediate_top_k");
        }
        return a;
    }

    struct AssistantWeights
    {
        Weights text; // prefix "model." — embed (tied lm_head), norm, q-only layers
        const st::Tensor *pre_proj = nullptr, *post_proj = nullptr;
        const st::Tensor *centroids = nullptr, *token_ordering = nullptr;
    };

    inline AssistantWeights bind_assistant_weights(hf::ModelFiles &mf, const AssistantConfig &a)
    {
        AssistantWeights w;
        w.text = bind_weights(mf, a.text);
        w.pre_proj = &mf.tensor("pre_projection.weight");
        check_shape(*w.pre_proj, {a.text.hidden_size, 2 * a.backbone_hidden});
        w.post_proj = &mf.tensor("post_projection.weight");
        check_shape(*w.post_proj, {a.backbone_hidden, a.text.hidden_size});
        if (a.use_ordered_embeddings)
        {
            w.centroids = &mf.tensor("masked_embedding.centroids.weight");
            check_shape(*w.centroids, {a.num_centroids, a.text.hidden_size});
            w.token_ordering = &mf.tensor("masked_embedding.token_ordering");
            check_shape(*w.token_ordering, {a.text.vocab_size});
        }
        return w;
    }

    // Gemma4AssistantMaskedEmbedder.forward (L42-87): top-k centroids -> true
    // logits only for their token clusters, min(selected)-1 everywhere else.
    // dt != F64: centroid logits and the gathered dot products materialize at the
    // storage dtype (top-k ties therefore break on storage-rounded values), and the
    // fill value min-1.0 is rounded by torch.full's dtype cast.
    inline void masked_embedding(const AssistantConfig &ac, const AssistantWeights &aw,
                                 const double *h, double *out,
                                 prec::Dtype dt = prec::Dtype::F64)
    {
        const int64_t H = ac.text.hidden_size, V = ac.text.vocab_size;
        const int64_t NC = ac.num_centroids, K = ac.centroid_top_k, PC = V / NC;
        std::vector<double> cl(static_cast<size_t>(NC));
        gemm(*aw.centroids, h, cl.data(), 1, H, NC, dt);
        std::vector<int64_t> sel(static_cast<size_t>(K));
        std::vector<char> taken(static_cast<size_t>(NC), 0);
        for (int64_t k = 0; k < K; ++k)
        { // canonical ties -> lower index (torch.topk's CPU tie order is an
          // introselect artifact, not a spec; the instrumented reference matches this)
            int64_t best = -1;
            double bv = -HUGE_VAL;
            for (int64_t c = 0; c < NC; ++c)
                if (!taken[size_t(c)] && cl[size_t(c)] > bv)
                {
                    bv = cl[size_t(c)];
                    best = c;
                }
            sel[size_t(k)] = best;
            taken[size_t(best)] = 1;
        }
        const st::Tensor &emb = aw.text.lm_head ? *aw.text.lm_head : *aw.text.embed;
        std::vector<int64_t> ids;
        std::vector<double> lg;
        ids.reserve(size_t(K * PC));
        lg.reserve(size_t(K * PC));
        std::vector<double> erow(static_cast<size_t>(H));
        double mn = HUGE_VAL;
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < PC; ++j)
            {
                const int64_t id = st::i64_at(*aw.token_ordering, sel[size_t(k)] * PC + j);
                if (id < 0 || id >= V)
                    throw std::runtime_error("token_ordering entry out of range");
                load_vec(emb, id * H, H, erow.data(), dt);
                double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                int64_t i = 0;
                for (; i + 4 <= H; i += 4)
                {
                    a0 += h[i] * erow[size_t(i)];
                    a1 += h[i + 1] * erow[size_t(i + 1)];
                    a2 += h[i + 2] * erow[size_t(i + 2)];
                    a3 += h[i + 3] * erow[size_t(i + 3)];
                }
                double tail = 0;
                for (; i < H; ++i)
                    tail += h[i] * erow[size_t(i)];
                const double v = prec::round_act(dt, ((a0 + a1) + (a2 + a3)) + tail);
                ids.push_back(id);
                lg.push_back(v);
                mn = std::min(mn, v);
            }
        // mask_value = min(selected).item() - 1.0 in f64, cast by torch.full
        const double fill = prec::round_act(dt, mn - 1.0);
        for (int64_t v = 0; v < V; ++v)
            out[v] = fill;
        for (size_t i = 0; i < ids.size(); ++i)
            out[ids[i]] = lg[i];
    }

    // One assistant forward: q_len = 1 at position `pos`, K/V from the capture.
    inline void assistant_step(const AssistantConfig &ac, AssistantWeights &aw,
                               const MtpCapture &cap,
                               const std::map<std::string, RopeTable> &rope, int64_t pos,
                               const double *concat_in, double *logits_out,
                               double *hidden_next, bool compat,
                               prec::Dtype dt = prec::Dtype::F64, bool attn_flash = false)
    {
        const Config &c = ac.text;
        const bool lp = dt != prec::Dtype::F64;
        auto rnd = [dt](double x)
        { return prec::round_act(dt, x); };
        const int64_t H = c.hidden_size, nq = c.num_attention_heads, Hb = ac.backbone_hidden;
        const int64_t S = cap.kv_len, V = c.vocab_size, L = c.num_hidden_layers;

        std::vector<double> h(static_cast<size_t>(H));
        gemm(*aw.pre_proj, concat_in, h.data(), 1, 2 * Hb, H, dt);

        std::vector<double> lnw(static_cast<size_t>(H)), xn(static_cast<size_t>(H));
        std::vector<double> q, o, attn(static_cast<size_t>(H)), qnw, scores(static_cast<size_t>(S));
        std::vector<double> G, U, m(static_cast<size_t>(H));

        for (int64_t li = 0; li < L; ++li)
        {
            const LayerWeights &lw = aw.text.layers[size_t(li)];
            const bool sliding = c.layer_is_sliding(li);
            const int64_t D = c.layer_head_dim(li), nkv = c.layer_kv_heads(li);
            const int64_t groups = nq / nkv, I = c.layer_intermediate(li);
            const RopeTable &rt = rope.at(c.layer_types[size_t(li)]);
            // bidirectional masks (modeling_gemma4_assistant L204-245): full -> all S
            // keys; sliding -> |q-kv| <= W built position-invariantly then flipped on
            // the kv axis -> the last min(W+1, S) keys
            const int64_t lo = sliding ? std::max<int64_t>(0, S - (c.sliding_window + 1)) : 0;
            const auto &kv = cap.shared_kv.at(c.layer_types[size_t(li)]);
            if (int64_t(kv.first.size()) != S * nkv * D)
                throw std::runtime_error("assistant/backbone KV shape mismatch on layer " +
                                         std::to_string(li));
            const double *K = kv.first.data();
            const double *Vv = kv.second.data();

            load_vec(*lw.input_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(h.data(), lnw.data(), c.rms_norm_eps, xn.data(), 1, H, compat, dt);
            q.resize(size_t(nq * D));
            gemm(*lw.q_proj, xn.data(), q.data(), 1, H, nq * D, dt);
            qnw.resize(size_t(D));
            load_vec(*lw.q_norm, 0, D, qnw.data(), dt);
            rmsnorm_rows(q.data(), qnw.data(), c.rms_norm_eps, q.data(), nq, D, compat, dt);
            for (int64_t hh = 0; hh < nq; ++hh)
                apply_rope(&q[size_t(hh * D)], rt, pos, D, dt);

            o.assign(size_t(nq * D), 0.0);
            for (int64_t hh = 0; hh < nq; ++hh)
            {
                const int64_t g = hh / groups;
                const double *qh = &q[size_t(hh * D)];
                double mx = -HUGE_VAL;
                for (int64_t tk = lo; tk < S; ++tk)
                {
                    const double *k = &K[size_t((tk * nkv + g) * D)];
                    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    int64_t d = 0;
                    for (; d + 4 <= D; d += 4)
                    {
                        a0 += qh[d] * k[d];
                        a1 += qh[d + 1] * k[d + 1];
                        a2 += qh[d + 2] * k[d + 2];
                        a3 += qh[d + 3] * k[d + 3];
                    }
                    double sc = (a0 + a1) + (a2 + a3);
                    if (lp && !attn_flash)
                        sc = prec::round_act(dt, sc);
                    scores[size_t(tk)] = sc;
                    mx = std::max(mx, sc);
                }
                if (compat)
                {
                    float m32 = -HUGE_VALF;
                    for (int64_t tk = lo; tk < S; ++tk)
                        m32 = std::max(m32, float(scores[size_t(tk)]));
                    float sum32 = 0;
                    for (int64_t tk = lo; tk < S; ++tk)
                    {
                        float e = float(fmath::exp(double(float(scores[size_t(tk)]) - m32)));
                        scores[size_t(tk)] = e;
                        sum32 += e;
                    }
                    for (int64_t tk = lo; tk < S; ++tk)
                        scores[size_t(tk)] = double(float(scores[size_t(tk)]) / sum32);
                }
                else
                {
                    double sum = 0;
                    for (int64_t tk = lo; tk < S; ++tk)
                    {
                        scores[size_t(tk)] = fmath::exp(scores[size_t(tk)] - mx);
                        sum += scores[size_t(tk)];
                    }
                    if (lp && !attn_flash)
                        for (int64_t tk = lo; tk < S; ++tk)
                            scores[size_t(tk)] = prec::round_act(dt, scores[size_t(tk)] / sum);
                    else
                        for (int64_t tk = lo; tk < S; ++tk)
                            scores[size_t(tk)] = scores[size_t(tk)] / sum;
                }
                double *oh = &o[size_t(hh * D)];
                for (int64_t tk = lo; tk < S; ++tk)
                {
                    const double p = scores[size_t(tk)];
                    const double *v = &Vv[size_t((tk * nkv + g) * D)];
                    for (int64_t d = 0; d < D; ++d)
                        oh[d] += p * v[d];
                }
                if (lp)
                    for (int64_t d = 0; d < D; ++d)
                        oh[d] = prec::round_act(dt, oh[d]);
            }
            gemm(*lw.o_proj, o.data(), attn.data(), 1, nq * D, H, dt);
            load_vec(*lw.post_attn_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(attn.data(), lnw.data(), c.rms_norm_eps, attn.data(), 1, H, compat, dt);
            for (int64_t j = 0; j < H; ++j)
                h[size_t(j)] = rnd(h[size_t(j)] + attn[size_t(j)]);

            load_vec(*lw.pre_ffw_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(h.data(), lnw.data(), c.rms_norm_eps, xn.data(), 1, H, compat, dt);
            G.resize(size_t(I));
            U.resize(size_t(I));
            gemm(*lw.gate, xn.data(), G.data(), 1, H, I, dt);
            gemm(*lw.up, xn.data(), U.data(), 1, H, I, dt);
            for (int64_t j = 0; j < I; ++j)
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
            gemm(*lw.down, G.data(), m.data(), 1, I, H, dt);
            load_vec(*lw.post_ffw_ln, 0, H, lnw.data(), dt);
            rmsnorm_rows(m.data(), lnw.data(), c.rms_norm_eps, m.data(), 1, H, compat, dt);
            for (int64_t j = 0; j < H; ++j)
                h[size_t(j)] = rnd(h[size_t(j)] + m[size_t(j)]);

            double ls;
            load_vec(*lw.layer_scalar, 0, 1, &ls, dt);
            for (int64_t j = 0; j < H; ++j)
                h[size_t(j)] = rnd(h[size_t(j)] * ls);
        }

        std::vector<double> fnw(static_cast<size_t>(H));
        load_vec(*aw.text.final_norm, 0, H, fnw.data(), dt);
        rmsnorm_rows(h.data(), fnw.data(), c.rms_norm_eps, h.data(), 1, H, compat, dt);

        gemm(*aw.post_proj, h.data(), hidden_next, 1, H, Hb, dt);

        // Gemma4AssistantForCausalLM applies NO final softcap (L192-195)
        if (ac.use_ordered_embeddings)
            masked_embedding(ac, aw, h.data(), logits_out, dt);
        else
            gemm(aw.text.lm_head ? *aw.text.lm_head : *aw.text.embed, h.data(), logits_out, 1, H,
                 V, dt);
    }

    struct MtpResult
    {
        std::vector<double> logits; // [n_draft, V]
        std::vector<int64_t> tokens;
    };

    // The candidate-generator loop (candidate_generator.py ~L1378-1420), greedy.
    inline MtpResult mtp_draft(const Config &bc, const Weights &bw, const AssistantConfig &ac,
                               AssistantWeights &aw, const MtpCapture &cap, int64_t last_token,
                               int64_t n_draft, bool compat,
                               prec::Dtype dt = prec::Dtype::F64, bool attn_flash = false)
    {
        const int64_t Hb = ac.backbone_hidden, V = ac.text.vocab_size;
        if (bc.hidden_size != Hb)
            throw std::runtime_error("assistant backbone_hidden_size != backbone hidden_size");
        if (bc.vocab_size != V)
            throw std::runtime_error("assistant/backbone vocab mismatch");
        const int64_t pos = cap.kv_len - 1;

        std::map<std::string, RopeTable> rope;
        for (const auto &lt : ac.text.layer_types)
            if (!rope.count(lt))
                rope[lt] = build_rope_table(ac.text, lt, pos + 1, compat, dt);

        // the backbone's scaled-embedding buffer (storage-dtype value)
        const double bscale = prec::round_act(dt, std::sqrt(double(bc.hidden_size)));
        std::vector<double> concat(static_cast<size_t>(2 * Hb));
        std::vector<double> hidden(cap.final_hidden_last), hnext(static_cast<size_t>(Hb));
        std::vector<double> logits(static_cast<size_t>(V));
        MtpResult res;
        res.logits.reserve(size_t(n_draft * V));
        int64_t tok = last_token;
        for (int64_t step = 0; step < n_draft; ++step)
        {
            // inputs_embeds = cat([scaled backbone embedding of last token, hidden])
            load_vec(*bw.embed, tok * Hb, Hb, concat.data(), dt);
            for (int64_t j = 0; j < Hb; ++j)
                concat[size_t(j)] = prec::round_act(dt, concat[size_t(j)] * bscale);
            std::copy(hidden.begin(), hidden.end(), concat.begin() + Hb);

            assistant_step(ac, aw, cap, rope, pos, concat.data(), logits.data(), hnext.data(),
                           compat, dt, attn_flash);

            int64_t best = 0; // torch.argmax: first index on ties
            for (int64_t v = 1; v < V; ++v)
                if (logits[size_t(v)] > logits[size_t(best)])
                    best = v;
            res.logits.insert(res.logits.end(), logits.begin(), logits.end());
            res.tokens.push_back(best);
            tok = best;
            hidden = hnext;
        }
        return res;
    }

} // namespace gemma4
