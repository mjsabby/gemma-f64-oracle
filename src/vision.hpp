// Gemma 4 vision encoders in pure f64, mirroring modeling_gemma4.py
// (Gemma4VisionModel: patch embed -> bidirectional encoder with 2D rope ->
// k x k average pooler -> optional standardize -> multimodal embedder) and
// modeling_gemma4_unified.py (encoder-free Gemma4UnifiedVisionEmbedder).
// Input contract: the HF processor's outputs — patchified pixel_values
// [P, 3*patch^2] and image_position_ids [P, 2] (padding = (-1,-1)).
#pragma once

#include "gemma4.hpp"

namespace gemma4
{

    struct VisionConfig
    {
        bool unified = false;
        // gemma4_vision tower
        int64_t hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0;
        int64_t intermediate = 0, patch_size = 0, pooling_kernel = 0, posemb_size = 0;
        double rms_eps = 1e-6, rope_theta = 100.0;
        bool standardize = false, clipped = false;
        // gemma4_unified_vision embedder
        int64_t mm_embed_dim = 0, mm_posemb_size = 0, model_patch_size = 0, output_proj_dims = 0;
        int64_t text_hidden = 0;
    };

    inline VisionConfig parse_vision_config(const minijson::Value &root, int64_t text_hidden)
    {
        const minijson::Value *vcp = root.opt("vision_config");
        if (!vcp)
            throw std::runtime_error("config has no vision_config");
        const minijson::Value &vc = *vcp;
        VisionConfig v;
        v.text_hidden = text_hidden;
        std::string mt = vc.opt("model_type") ? vc.at("model_type").as_str() : "gemma4_vision";
        v.unified = (mt == "gemma4_unified_vision");
        auto geti = [&](const char *k, int64_t dflt) -> int64_t
        { return vc.opt(k) ? vc.opt(k)->as_int() : dflt; };
        v.rms_eps = vc.opt("rms_norm_eps") ? vc.opt("rms_norm_eps")->as_double() : 1e-6;
        v.patch_size = geti("patch_size", 16);
        v.pooling_kernel = geti("pooling_kernel_size", 3);
        if (v.unified)
        {
            v.mm_embed_dim = geti("mm_embed_dim", 0);
            v.mm_posemb_size = geti("mm_posemb_size", 0);
            v.model_patch_size = geti("model_patch_size", 48);
            v.output_proj_dims = geti("output_proj_dims", v.mm_embed_dim);
            if (v.mm_embed_dim < 1 || v.mm_posemb_size < 1)
                throw std::runtime_error("bad gemma4_unified_vision config");
            return v;
        }
        v.hidden = geti("hidden_size", 0);
        v.layers = geti("num_hidden_layers", 0);
        v.heads = geti("num_attention_heads", 0);
        v.kv_heads = geti("num_key_value_heads", v.heads);
        v.head_dim = geti("head_dim", v.hidden / v.heads);
        v.intermediate = geti("intermediate_size", 0);
        v.posemb_size = geti("position_embedding_size", 10240);
        v.standardize = vc.opt("standardize") && vc.opt("standardize")->as_bool();
        v.clipped = vc.opt("use_clipped_linears") && vc.opt("use_clipped_linears")->as_bool();
        if (const minijson::Value *rp = vc.opt("rope_parameters"))
        {
            if (rp->at("rope_type").as_str() != "default")
                throw std::runtime_error("unsupported vision rope_type");
            v.rope_theta = rp->at("rope_theta").as_double();
        }
        if (v.hidden < 1 || v.layers < 1)
            throw std::runtime_error("bad gemma4_vision config");
        if (v.head_dim % 4 != 0)
            throw std::runtime_error("vision head_dim must be divisible by 4 (2D rope)");
        return v;
    }

    // Gemma4ClippableLinear (L168-194): optional clamp -> linear -> clamp
    struct ClipLinear
    {
        const st::Tensor *w = nullptr;
        const st::Tensor *in_min = nullptr, *in_max = nullptr, *out_min = nullptr,
                         *out_max = nullptr;
    };

    struct VisionLayer
    {
        const st::Tensor *input_ln, *post_attn_ln, *pre_ffw_ln, *post_ffw_ln;
        const st::Tensor *q_norm, *k_norm;
        ClipLinear q, k, v, o, gate, up, down;
    };

    struct VisionWeights
    {
        // tower
        const st::Tensor *input_proj = nullptr, *posemb = nullptr;
        const st::Tensor *std_bias = nullptr, *std_scale = nullptr;
        std::vector<VisionLayer> layers;
        // unified embedder
        const st::Tensor *ln1_w = nullptr, *ln1_b = nullptr, *dense_w = nullptr,
                         *dense_b = nullptr;
        const st::Tensor *ln2_w = nullptr, *ln2_b = nullptr, *pos_embedding = nullptr;
        const st::Tensor *posn_w = nullptr, *posn_b = nullptr;
        // shared: multimodal embedder projection (pre-projection norm has no weight)
        const st::Tensor *embed_proj = nullptr;
    };

    inline ClipLinear bind_clip(hf::ModelFiles &mf, const std::string &base, bool clipped,
                                int64_t out, int64_t in)
    {
        ClipLinear c;
        c.w = &mf.tensor(base + ".linear.weight");
        check_shape(*c.w, {out, in});
        if (clipped)
        {
            c.in_min = &mf.tensor(base + ".input_min");
            c.in_max = &mf.tensor(base + ".input_max");
            c.out_min = &mf.tensor(base + ".output_min");
            c.out_max = &mf.tensor(base + ".output_max");
        }
        return c;
    }

    inline VisionWeights bind_vision_weights(hf::ModelFiles &mf, const VisionConfig &v)
    {
        VisionWeights w;
        if (v.unified)
        {
            const std::string p = "model.vision_embedder.";
            int64_t pd = 3 * v.model_patch_size * v.model_patch_size;
            w.ln1_w = &mf.tensor(p + "patch_ln1.weight");
            w.ln1_b = &mf.tensor(p + "patch_ln1.bias");
            check_shape(*w.ln1_w, {pd});
            w.dense_w = &mf.tensor(p + "patch_dense.weight");
            w.dense_b = &mf.tensor(p + "patch_dense.bias");
            check_shape(*w.dense_w, {v.mm_embed_dim, pd});
            w.ln2_w = &mf.tensor(p + "patch_ln2.weight");
            w.ln2_b = &mf.tensor(p + "patch_ln2.bias");
            w.pos_embedding = &mf.tensor(p + "pos_embedding");
            check_shape(*w.pos_embedding, {v.mm_posemb_size, 2, v.mm_embed_dim});
            w.posn_w = &mf.tensor(p + "pos_norm.weight");
            w.posn_b = &mf.tensor(p + "pos_norm.bias");
            w.embed_proj = &mf.tensor("model.embed_vision.embedding_projection.weight");
            check_shape(*w.embed_proj, {v.text_hidden, v.output_proj_dims});
            return w;
        }
        const std::string p = "model.vision_tower.";
        w.input_proj = &mf.tensor(p + "patch_embedder.input_proj.weight");
        check_shape(*w.input_proj, {v.hidden, 3 * v.patch_size * v.patch_size});
        w.posemb = &mf.tensor(p + "patch_embedder.position_embedding_table");
        check_shape(*w.posemb, {2, v.posemb_size, v.hidden});
        if (v.standardize)
        {
            w.std_bias = &mf.tensor(p + "std_bias");
            w.std_scale = &mf.tensor(p + "std_scale");
        }
        for (int64_t i = 0; i < v.layers; ++i)
        {
            std::string lp = p + "encoder.layers." + std::to_string(i) + ".";
            VisionLayer L{};
            L.input_ln = &mf.tensor(lp + "input_layernorm.weight");
            L.post_attn_ln = &mf.tensor(lp + "post_attention_layernorm.weight");
            L.pre_ffw_ln = &mf.tensor(lp + "pre_feedforward_layernorm.weight");
            L.post_ffw_ln = &mf.tensor(lp + "post_feedforward_layernorm.weight");
            L.q_norm = &mf.tensor(lp + "self_attn.q_norm.weight");
            L.k_norm = &mf.tensor(lp + "self_attn.k_norm.weight");
            check_shape(*L.q_norm, {v.head_dim});
            L.q = bind_clip(mf, lp + "self_attn.q_proj", v.clipped, v.heads * v.head_dim, v.hidden);
            L.k = bind_clip(mf, lp + "self_attn.k_proj", v.clipped, v.kv_heads * v.head_dim, v.hidden);
            L.v = bind_clip(mf, lp + "self_attn.v_proj", v.clipped, v.kv_heads * v.head_dim, v.hidden);
            L.o = bind_clip(mf, lp + "self_attn.o_proj", v.clipped, v.hidden, v.heads * v.head_dim);
            L.gate = bind_clip(mf, lp + "mlp.gate_proj", v.clipped, v.intermediate, v.hidden);
            L.up = bind_clip(mf, lp + "mlp.up_proj", v.clipped, v.intermediate, v.hidden);
            L.down = bind_clip(mf, lp + "mlp.down_proj", v.clipped, v.hidden, v.intermediate);
            w.layers.push_back(L);
        }
        w.embed_proj = &mf.tensor("model.embed_vision.embedding_projection.weight");
        check_shape(*w.embed_proj, {v.text_hidden, v.hidden});
        return w;
    }

    // dt != F64: the linear output materializes once (clamps are exact comparisons
    // against storage-valued bounds, on values already on the storage grid)
    inline void clip_gemm(const ClipLinear &cl, const std::vector<double> &X, double *Y,
                          int64_t T, int64_t in, int64_t out,
                          prec::Dtype dt = prec::Dtype::F64)
    {
        const double *xin = X.data();
        std::vector<double> clipped; // each projection clamps the ORIGINAL input (L185-187)
        if (cl.in_min)
        {
            double lo, hi;
            load_vec(*cl.in_min, 0, 1, &lo, dt);
            load_vec(*cl.in_max, 0, 1, &hi, dt);
            clipped.assign(X.begin(), X.begin() + T * in);
            for (auto &x : clipped)
                x = std::min(std::max(x, lo), hi);
            xin = clipped.data();
        }
        gemm(*cl.w, xin, Y, T, in, out, dt);
        if (cl.out_min)
        {
            double lo, hi;
            load_vec(*cl.out_min, 0, 1, &lo, dt);
            load_vec(*cl.out_max, 0, 1, &hi, dt);
            for (int64_t j = 0; j < T * out; ++j)
                Y[j] = std::min(std::max(Y[j], lo), hi);
        }
    }

    // torch nn.LayerNorm (eps 1e-5): (x - mean)/sqrt(var + eps) * w + b, biased var.
    // dt != F64: f32 internals in stock canonicalized to f64; one output rounding.
    inline void layernorm_rows(const double *X, const st::Tensor &w, const st::Tensor &b,
                               double *Y, int64_t rows, int64_t dim, double eps = 1e-5,
                               prec::Dtype dt = prec::Dtype::F64)
    {
        std::vector<double> ww(static_cast<size_t>(dim)), bb(static_cast<size_t>(dim));
        load_vec(w, 0, dim, ww.data(), dt);
        load_vec(b, 0, dim, bb.data(), dt);
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r)
        {
            const double *x = X + r * dim;
            double *y = Y + r * dim;
            double s = 0;
            for (int64_t i = 0; i < dim; ++i)
                s += x[i];
            const double mean = s / double(dim);
            double v = 0;
            for (int64_t i = 0; i < dim; ++i)
                v += (x[i] - mean) * (x[i] - mean);
            const double rstd = 1.0 / std::sqrt(v / double(dim) + eps);
            for (int64_t i = 0; i < dim; ++i)
                y[i] = prec::round_act(dt, (x[i] - mean) * rstd * ww[size_t(i)] + bb[size_t(i)]);
        }
    }

    // The tower's 2D rope: per-axis inv_freq over spatial_dim = head_dim/2,
    // theta^-2j/spatial_dim; apply standard rope per axis on each half of the head.
    inline void vision_forward(const VisionConfig &v, VisionWeights &w,
                               const std::vector<double> &pixel_values /*[P, patch_dim]*/,
                               const std::vector<int64_t> &pos /*[P,2]*/, int64_t P,
                               std::vector<double> &soft_out /*[n_soft, text_hidden]*/,
                               int64_t &n_soft, bool compat,
                               prec::Dtype dt = prec::Dtype::F64, bool attn_flash = false)
    {
        const bool lp = dt != prec::Dtype::F64;
        auto rnd = [dt](double x)
        { return prec::round_act(dt, x); };
        const int64_t Ht = v.text_hidden;
        std::vector<char> pad(static_cast<size_t>(P), 0);
        for (int64_t i = 0; i < P; ++i)
            pad[size_t(i)] = (pos[size_t(2 * i)] == -1 && pos[size_t(2 * i + 1)] == -1);

        if (v.unified)
        {
            const int64_t pd = 3 * v.model_patch_size * v.model_patch_size, D = v.mm_embed_dim;
            if (int64_t(pixel_values.size()) != P * pd)
                throw std::runtime_error("unified vision: pixel_values size mismatch");
            std::vector<double> h1(size_t(P * pd)), h2(size_t(P * D));
            if (lp)
            { // pixel_values (processor f32) cast to storage dtype first (L826-827)
                std::vector<double> px(pixel_values);
                for (auto &x : px)
                    x = rnd(x);
                layernorm_rows(px.data(), *w.ln1_w, *w.ln1_b, h1.data(), P, pd, 1e-5, dt);
            }
            else
                layernorm_rows(pixel_values.data(), *w.ln1_w, *w.ln1_b, h1.data(), P, pd);
            gemm(*w.dense_w, h1.data(), h2.data(), P, pd, D, dt, /*round_out=*/false);
            std::vector<double> bias(static_cast<size_t>(D));
            load_vec(*w.dense_b, 0, D, bias.data(), dt);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < P; ++i)
                for (int64_t j = 0; j < D; ++j)
                    h2[size_t(i * D + j)] =
                        prec::round_act(dt, h2[size_t(i * D + j)] + bias[size_t(j)]);
            layernorm_rows(h2.data(), *w.ln2_w, *w.ln2_b, h2.data(), P, D, 1e-5, dt);
            // factorized posemb: pos = (table[x,0,:]*valid + table[y,1,:]*valid).sum
            // (one materialization), then hidden + pos (a second one)
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < P; ++i)
            {
                double *r = &h2[size_t(i * D)];
                if (pad[size_t(i)])
                    continue; // pos vector is exactly zero; h + 0 is exact
                std::vector<double> ex(static_cast<size_t>(D)), ey(static_cast<size_t>(D));
                int64_t px_ = std::max<int64_t>(0, pos[size_t(2 * i)]);
                int64_t py_ = std::max<int64_t>(0, pos[size_t(2 * i + 1)]);
                load_vec(*w.pos_embedding, (px_ * 2 + 0) * D, D, ex.data(), dt);
                load_vec(*w.pos_embedding, (py_ * 2 + 1) * D, D, ey.data(), dt);
                if (lp)
                    for (int64_t j = 0; j < D; ++j)
                        r[j] = rnd(r[j] + rnd(ex[size_t(j)] + ey[size_t(j)]));
                else
                    for (int64_t j = 0; j < D; ++j)
                    { // sequential adds preserve the verified f64 association
                        r[j] += ex[size_t(j)];
                        r[j] += ey[size_t(j)];
                    }
            }
            layernorm_rows(h2.data(), *w.posn_w, *w.posn_b, h2.data(), P, D, 1e-5, dt);
            // multimodal embedder: RMSNorm-no-scale -> Linear
            rmsnorm_rows(h2.data(), nullptr, v.rms_eps, h2.data(), P, D, compat, dt);
            std::vector<double> proj(size_t(P * Ht));
            gemm(*w.embed_proj, h2.data(), proj.data(), P, D, Ht, dt);
            // strip padding
            soft_out.clear();
            for (int64_t i = 0; i < P; ++i)
                if (!pad[size_t(i)])
                    soft_out.insert(soft_out.end(), proj.begin() + i * Ht,
                                    proj.begin() + (i + 1) * Ht);
            n_soft = int64_t(soft_out.size()) / Ht;
            return;
        }

        const int64_t Hv = v.hidden, nq = v.heads, nkv = v.kv_heads, D = v.head_dim;
        const int64_t groups = nq / nkv, half = D / 2, quarter = D / 4;
        const int64_t patch_dim = 3 * v.patch_size * v.patch_size;
        if (int64_t(pixel_values.size()) != P * patch_dim)
            throw std::runtime_error("vision: pixel_values size mismatch");

        // patch embed: 2*(x-0.5) -> input_proj -> + pos tables (padding zeroed).
        // Stock computes 2*(pv-0.5) on the processor's f32 (two f32 ops) and then
        // casts to the storage dtype (L616-618).
        std::vector<double> px(size_t(P * patch_dim));
        if (lp)
            for (size_t i = 0; i < px.size(); ++i)
                px[i] = rnd(prec::round_f32(2.0 * prec::round_f32(pixel_values[i] - 0.5)));
        else
            for (size_t i = 0; i < px.size(); ++i)
                px[i] = 2.0 * (pixel_values[i] - 0.5);
        std::vector<double> h(size_t(P * Hv));
        gemm(*w.input_proj, px.data(), h.data(), P, patch_dim, Hv, dt);
        {
            std::vector<double> ex(static_cast<size_t>(Hv)), ey(static_cast<size_t>(Hv));
            for (int64_t i = 0; i < P; ++i)
            {
                if (pad[size_t(i)])
                    continue; // padding position embeddings zeroed (L609)
                double *r = &h[size_t(i * Hv)];
                int64_t px_ = std::max<int64_t>(0, pos[size_t(2 * i)]);
                int64_t py_ = std::max<int64_t>(0, pos[size_t(2 * i + 1)]);
                load_vec(*w.posemb, (int64_t(0) * v.posemb_size + px_) * Hv, Hv, ex.data(), dt);
                load_vec(*w.posemb, (int64_t(1) * v.posemb_size + py_) * Hv, Hv, ey.data(), dt);
                if (lp)
                { // pos = x_emb + y_emb materializes, then hidden + pos (L606-621)
                    for (int64_t j = 0; j < Hv; ++j)
                        r[j] = rnd(r[j] + rnd(ex[size_t(j)] + ey[size_t(j)]));
                }
                else
                {
                    for (int64_t j = 0; j < Hv; ++j)
                        r[j] += ex[size_t(j)];
                    for (int64_t j = 0; j < Hv; ++j)
                        r[j] += ey[size_t(j)];
                }
            }
        }

        // 2D rope tables per patch: cos/sin [P, half]; first quarter = x-axis, second = y
        std::vector<double> tcos(size_t(P * half)), tsin(size_t(P * half));
        {
            const int64_t spatial = half, nf = spatial / 2;
            std::vector<double> inv(static_cast<size_t>(nf));
            std::vector<float> inv32(static_cast<size_t>(nf));
            for (int64_t j = 0; j < nf; ++j)
                inv[size_t(j)] = 1.0 / fmath::pow(v.rope_theta, double(2 * j) / double(spatial));
            if (lp)
                for (int64_t j = 0; j < nf; ++j)
                { // stock f32 buffer chain (see build_rope_table)
                    float e = float(2 * j) / float(spatial);
                    inv32[size_t(j)] =
                        1.0f / float(fmath::pow(double(float(v.rope_theta)), double(e)));
                }
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < P; ++i)
                for (int axis = 0; axis < 2; ++axis)
                {
                    int64_t p_ = pos[size_t(2 * i + axis)];
                    double fp = double(p_);
                    for (int64_t j = 0; j < nf; ++j)
                    {
                        double ang = fp * inv[size_t(j)];
                        double c, s;
                        if (lp)
                        {
                            float a32 = float(p_) * inv32[size_t(j)];
                            c = rnd(fmath::cos(double(a32)));
                            s = rnd(fmath::sin(double(a32)));
                        }
                        else if (compat)
                        {
                            float a32 = float(float(fp) * float(inv[size_t(j)]));
                            c = double(float(fmath::cos(double(a32))));
                            s = double(float(fmath::sin(double(a32))));
                        }
                        else
                        {
                            c = fmath::cos(ang);
                            s = fmath::sin(ang);
                        }
                        // store the nf unique values per axis; cat(freqs,freqs)
                        // duplication is implicit in rope2d (c[j] == c[nf+j])
                        tcos[size_t(i * half + axis * quarter + j)] = c;
                        tsin[size_t(i * half + axis * quarter + j)] = s;
                    }
                }
        }
        // apply: split head into two halves (one per axis); standard rope within each
        auto rope2d = [&](double *x, int64_t patch)
        {
            for (int axis = 0; axis < 2; ++axis)
            {
                double *seg = x + axis * half;
                const double *c = &tcos[size_t(patch * half + axis * quarter)];
                const double *s = &tsin[size_t(patch * half + axis * quarter)];
                if (lp)
                { // three materializations per element, as in apply_rotary_pos_emb
                    for (int64_t j = 0; j < quarter; ++j)
                    {
                        double lo = seg[j], hi = seg[j + quarter];
                        seg[j] = rnd(rnd(lo * c[j]) + rnd(-hi * s[j]));
                        seg[j + quarter] = rnd(rnd(hi * c[j]) + rnd(lo * s[j]));
                    }
                    continue;
                }
                for (int64_t j = 0; j < quarter; ++j)
                {
                    double lo = seg[j], hi = seg[j + quarter];
                    seg[j] = lo * c[j] - hi * s[j];
                    seg[j + quarter] = hi * c[j] + lo * s[j];
                }
            }
        };

        std::vector<double> xn(size_t(P * Hv)), Q(size_t(P * nq * D)), K(size_t(P * nkv * D)),
            Vv(size_t(P * nkv * D)), O(size_t(P * nq * D)), attn(size_t(P * Hv)),
            G(size_t(P * v.intermediate)), U(size_t(P * v.intermediate)), M(size_t(P * Hv));
        std::vector<double> lnw(static_cast<size_t>(Hv)), qnw(static_cast<size_t>(D)),
            knw(static_cast<size_t>(D));
        std::vector<int64_t> valid;
        for (int64_t i = 0; i < P; ++i)
            if (!pad[size_t(i)])
                valid.push_back(i);

        for (auto &L : w.layers)
        {
            load_vec(*L.input_ln, 0, Hv, lnw.data(), dt);
            rmsnorm_rows(h.data(), lnw.data(), v.rms_eps, xn.data(), P, Hv, compat, dt);
            clip_gemm(L.q, xn, Q.data(), P, Hv, nq * D, dt);
            clip_gemm(L.k, xn, K.data(), P, Hv, nkv * D, dt); // clip mutates xn input copy
            clip_gemm(L.v, xn, Vv.data(), P, Hv, nkv * D, dt);
            load_vec(*L.q_norm, 0, D, qnw.data(), dt);
            load_vec(*L.k_norm, 0, D, knw.data(), dt);
            rmsnorm_rows(Q.data(), qnw.data(), v.rms_eps, Q.data(), P * nq, D, compat, dt);
            rmsnorm_rows(K.data(), knw.data(), v.rms_eps, K.data(), P * nkv, D, compat, dt);
            rmsnorm_rows(Vv.data(), nullptr, v.rms_eps, Vv.data(), P * nkv, D, compat, dt);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t t = 0; t < P; ++t)
                for (int64_t hh = 0; hh < nq; ++hh)
                    rope2d(&Q[size_t((t * nq + hh) * D)], t);
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t t = 0; t < P; ++t)
                for (int64_t g = 0; g < nkv; ++g)
                    rope2d(&K[size_t((t * nkv + g) * D)], t);

            // bidirectional attention over valid patches
#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t hh = 0; hh < nq; ++hh)
                for (int64_t tq = 0; tq < P; ++tq)
                {
                    const int64_t g = hh / groups;
                    const double *q = &Q[size_t((tq * nq + hh) * D)];
                    std::vector<double> sc(valid.size());
                    double mx = -HUGE_VAL;
                    for (size_t vi = 0; vi < valid.size(); ++vi)
                    {
                        const double *k = &K[size_t((valid[vi] * nkv + g) * D)];
                        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        int64_t d = 0;
                        for (; d + 4 <= D; d += 4)
                        {
                            a0 += q[d] * k[d];
                            a1 += q[d + 1] * k[d + 1];
                            a2 += q[d + 2] * k[d + 2];
                            a3 += q[d + 3] * k[d + 3];
                        }
                        sc[vi] = (lp && !attn_flash)
                                     ? prec::round_act(dt, (a0 + a1) + (a2 + a3))
                                     : (a0 + a1) + (a2 + a3);
                        mx = std::max(mx, sc[vi]);
                    }
                    if (compat)
                    {
                        float m32 = -HUGE_VALF, sum32 = 0;
                        for (auto &x : sc)
                            m32 = std::max(m32, float(x));
                        for (auto &x : sc)
                        {
                            float e = float(fmath::exp(double(float(x) - m32)));
                            x = e;
                            sum32 += e;
                        }
                        for (auto &x : sc)
                            x = double(float(x) / sum32);
                    }
                    else
                    {
                        double sum = 0;
                        for (auto &x : sc)
                        {
                            x = fmath::exp(x - mx);
                            sum += x;
                        }
                        if (lp && !attn_flash)
                            for (auto &x : sc)
                                x = prec::round_act(dt, x / sum);
                        else
                            for (auto &x : sc)
                                x /= sum;
                    }
                    double *o = &O[size_t((tq * nq + hh) * D)];
                    for (int64_t d = 0; d < D; ++d)
                        o[d] = 0.0;
                    for (size_t vi = 0; vi < valid.size(); ++vi)
                    {
                        const double p = sc[vi];
                        const double *vv = &Vv[size_t((valid[vi] * nkv + g) * D)];
                        for (int64_t d = 0; d < D; ++d)
                            o[d] += p * vv[d];
                    }
                    if (lp)
                        for (int64_t d = 0; d < D; ++d)
                            o[d] = prec::round_act(dt, o[d]);
                }
            clip_gemm(L.o, O, attn.data(), P, nq * D, Hv, dt);
            load_vec(*L.post_attn_ln, 0, Hv, lnw.data(), dt);
            rmsnorm_rows(attn.data(), lnw.data(), v.rms_eps, attn.data(), P, Hv, compat, dt);
            for (size_t j = 0; j < h.size(); ++j)
                h[j] = rnd(h[j] + attn[j]);

            load_vec(*L.pre_ffw_ln, 0, Hv, lnw.data(), dt);
            rmsnorm_rows(h.data(), lnw.data(), v.rms_eps, xn.data(), P, Hv, compat, dt);
            clip_gemm(L.gate, xn, G.data(), P, Hv, v.intermediate, dt);
            clip_gemm(L.up, xn, U.data(), P, Hv, v.intermediate, dt);
#pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < P * v.intermediate; ++j)
            {
                if (lp)
                {
                    const double a = prec::round_act(
                        dt, prec::gelu_tanh_f32chain(G[size_t(j)], [](double x)
                                                     { return fmath::tanh(x); }));
                    G[size_t(j)] = prec::round_act(dt, a * U[size_t(j)]);
                }
                else
                    G[size_t(j)] = gelu_tanh(G[size_t(j)]) * U[size_t(j)];
            }
            clip_gemm(L.down, G, M.data(), P, v.intermediate, Hv, dt);
            load_vec(*L.post_ffw_ln, 0, Hv, lnw.data(), dt);
            rmsnorm_rows(M.data(), lnw.data(), v.rms_eps, M.data(), P, Hv, compat, dt);
            for (size_t j = 0; j < h.size(); ++j)
                h[j] = rnd(h[j] + M[j]);
        }

        // pooler (L624-688): zero padding rows; average k x k grids; scale sqrt(Hv)
        for (int64_t i = 0; i < P; ++i)
            if (pad[size_t(i)])
                for (int64_t j = 0; j < Hv; ++j)
                    h[size_t(i * Hv + j)] = 0.0;
        const int64_t out_len = P / (v.pooling_kernel * v.pooling_kernel);
        std::vector<double> pooled;
        std::vector<char> cell_valid;
        if (P != out_len)
        {
            const int64_t k = int64_t(std::sqrt(double(P / out_len)));
            if (k * k * out_len != P)
                throw std::runtime_error("vision pooler: non-square pooling ratio");
            int64_t max_x = 0;
            for (int64_t i = 0; i < P; ++i)
                max_x = std::max(max_x, std::max<int64_t>(0, pos[size_t(2 * i)]));
            max_x += 1;
            pooled.assign(size_t(out_len * Hv), 0.0);
            cell_valid.assign(static_cast<size_t>(out_len), 0);
            // the one_hot/k^2 weights are an f32 tensor in stock (L659)
            const double inv_k2 =
                lp ? prec::round_f32(1.0 / double(k * k)) : 1.0 / double(k * k);
            for (int64_t i = 0; i < P; ++i)
            { // ascending patch order = HF's matmul accumulation order
                int64_t cx = std::max<int64_t>(0, pos[size_t(2 * i)]) / k;
                int64_t cy = std::max<int64_t>(0, pos[size_t(2 * i + 1)]) / k;
                int64_t cell = cx + (max_x / k) * cy;
                if (cell < 0 || cell >= out_len)
                    throw std::runtime_error("vision pooler: cell index out of range");
                cell_valid[size_t(cell)] = 1;
                double *dst = &pooled[size_t(cell * Hv)];
                const double *src = &h[size_t(i * Hv)];
                for (int64_t j = 0; j < Hv; ++j)
                    dst[j] += src[j] * inv_k2;
            }
            if (lp) // f32 matmul output (L660), then `.to(hidden.dtype)` (L662)
                for (auto &x : pooled)
                    x = rnd(prec::round_f32(x));
        }
        else
        {
            pooled = h;
            cell_valid.assign(static_cast<size_t>(P), 1);
            for (int64_t i = 0; i < P; ++i)
                cell_valid[size_t(i)] = !pad[size_t(i)];
        }
        const double root = std::sqrt(double(Hv));
        const double root32 = prec::round_f32(root); // python-float scalar, f32 opmath
        std::vector<double> sb, ss;
        if (v.standardize)
        {
            sb.resize(static_cast<size_t>(Hv));
            ss.resize(static_cast<size_t>(Hv));
            load_vec(*w.std_bias, 0, Hv, sb.data(), dt);
            load_vec(*w.std_scale, 0, Hv, ss.data(), dt);
        }
        std::vector<double> feats;
        for (int64_t c2 = 0; c2 < int64_t(cell_valid.size()); ++c2)
        {
            if (!cell_valid[size_t(c2)])
                continue;
            for (int64_t j = 0; j < Hv; ++j)
            {
                double x = pooled[size_t(c2 * Hv + j)];
                if (lp)
                { // .float() * root (f32 region, L687) -> standardize in f32
                  // (L2079) -> .to(inputs_embeds.dtype) (L2080)
                    x = prec::round_f32(x * root32);
                    if (v.standardize)
                    {
                        x = prec::round_f32(x - sb[size_t(j)]);
                        x = prec::round_f32(x * ss[size_t(j)]);
                    }
                    x = rnd(x);
                }
                else if (compat)
                {
                    x = double(float(float(x) * float(root)));
                    if (v.standardize)
                        x = double((float(x) - float(sb[size_t(j)])) * float(ss[size_t(j)]));
                }
                else
                {
                    x = x * root;
                    if (v.standardize)
                        x = (x - sb[size_t(j)]) * ss[size_t(j)];
                }
                feats.push_back(x);
            }
        }
        n_soft = int64_t(feats.size()) / Hv;
        // multimodal embedder: RMSNorm-no-scale -> Linear into text space
        rmsnorm_rows(feats.data(), nullptr, v.rms_eps, feats.data(), n_soft, Hv, compat, dt);
        soft_out.assign(size_t(n_soft * Ht), 0.0);
        gemm(*w.embed_proj, feats.data(), soft_out.data(), n_soft, Hv, Ht, dt);
    }

} // namespace gemma4
