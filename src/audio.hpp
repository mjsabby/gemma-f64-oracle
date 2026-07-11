// Gemma 4 audio encoders in pure f64: the USM-style conformer (E2B/E4B,
// Gemma4AudioModel) and the encoder-free unified embedder (12B). See
// ARCHITECTURE.md "Audio path" for the line-referenced spec; the chunked
// relative-position attention is implemented in its equivalent direct form
// (window [q-11, q], score = q.k + q.relkey[dist]).
#pragma once

#include "vision.hpp" // ClipLinear, clip_gemm, layernorm helpers

namespace gemma4
{

    struct AudioConfig
    {
        bool unified = false;
        int64_t hidden = 0, layers = 0, heads = 0, head_dim = 0;
        int64_t conv_ch0 = 128, conv_ch1 = 32, conv_kernel = 5;
        int64_t chunk = 12, left = 13, right = 0;
        double logit_cap = 50.0, invalid_logit = -1.0e9, residual_weight = 0.5;
        double rms_eps = 1e-6, grad_clip = 1e10;
        int64_t output_proj_dims = 1536;
        bool clipped = true;
        int64_t text_hidden = 0;
        // unified
        int64_t audio_embed_dim = 0;
    };

    inline AudioConfig parse_audio_config(const minijson::Value &root, int64_t text_hidden)
    {
        const minijson::Value *acp = root.opt("audio_config");
        if (!acp)
            throw std::runtime_error("config has no audio_config");
        const minijson::Value &ac = *acp;
        AudioConfig a;
        a.text_hidden = text_hidden;
        std::string mt = ac.opt("model_type") ? ac.at("model_type").as_str() : "gemma4_audio";
        a.unified = (mt == "gemma4_unified_audio");
        auto geti = [&](const char *k, int64_t d) -> int64_t
        { return ac.opt(k) ? ac.opt(k)->as_int() : d; };
        auto getd = [&](const char *k, double d) -> double
        { return ac.opt(k) ? ac.opt(k)->as_double() : d; };
        a.rms_eps = getd("rms_norm_eps", 1e-6);
        if (a.unified)
        {
            a.audio_embed_dim = geti("audio_embed_dim", 640);
            a.output_proj_dims = geti("output_proj_dims", a.audio_embed_dim);
            return a;
        }
        a.hidden = geti("hidden_size", 1024);
        a.layers = geti("num_hidden_layers", 12);
        a.heads = geti("num_attention_heads", 8);
        a.head_dim = a.hidden / a.heads;
        const minijson::Value *cc = ac.opt("subsampling_conv_channels");
        if (cc)
        {
            a.conv_ch0 = (*cc)[0].as_int();
            a.conv_ch1 = (*cc)[1].as_int();
        }
        a.conv_kernel = geti("conv_kernel_size", 5);
        a.chunk = geti("attention_chunk_size", 12);
        a.left = geti("attention_context_left", 13);
        a.right = geti("attention_context_right", 0);
        a.logit_cap = getd("attention_logit_cap", 50.0);
        a.invalid_logit = getd("attention_invalid_logits_value", -1.0e9);
        a.residual_weight = getd("residual_weight", 0.5);
        a.grad_clip = getd("gradient_clipping", 1e10);
        a.output_proj_dims = geti("output_proj_dims", 1536);
        a.clipped = !ac.opt("use_clipped_linears") || ac.opt("use_clipped_linears")->as_bool();
        if (const auto *v = ac.opt("hidden_act"))
            if (v->as_str() != "silu")
                throw std::runtime_error("unsupported audio hidden_act: " + v->as_str());
        if (a.right != 0)
            throw std::runtime_error("audio attention_context_right != 0 not supported");
        return a;
    }

    struct AudioFFW
    {
        ClipLinear l1, l2;
        const st::Tensor *pre_norm, *post_norm;
    };

    struct AudioLayerW
    {
        AudioFFW ffw1, ffw2;
        ClipLinear q, k, v, post;
        const st::Tensor *rel_k, *per_dim_scale;
        ClipLinear lconv_start, lconv_end;
        const st::Tensor *lconv_dw, *lconv_pre_norm, *lconv_conv_norm;
        const st::Tensor *norm_pre_attn, *norm_post_attn, *norm_out;
    };

    struct AudioWeights
    {
        const st::Tensor *conv0 = nullptr, *conv0_ln = nullptr;
        const st::Tensor *conv1 = nullptr, *conv1_ln = nullptr;
        const st::Tensor *input_proj = nullptr;
        std::vector<AudioLayerW> layers;
        const st::Tensor *out_proj_w = nullptr, *out_proj_b = nullptr;
        const st::Tensor *embed_proj = nullptr; // embed_audio (RMSNorm-no-scale + Linear)
    };

    inline AudioWeights bind_audio_weights(hf::ModelFiles &mf, const AudioConfig &a)
    {
        AudioWeights w;
        w.embed_proj = &mf.tensor("model.embed_audio.embedding_projection.weight");
        check_shape(*w.embed_proj, {a.text_hidden, a.output_proj_dims});
        if (a.unified)
            return w;
        const std::string p = "model.audio_tower.";
        w.conv0 = &mf.tensor(p + "subsample_conv_projection.layer0.conv.weight");
        check_shape(*w.conv0, {a.conv_ch0, 1, 3, 3});
        w.conv0_ln = &mf.tensor(p + "subsample_conv_projection.layer0.norm.weight");
        w.conv1 = &mf.tensor(p + "subsample_conv_projection.layer1.conv.weight");
        check_shape(*w.conv1, {a.conv_ch1, a.conv_ch0, 3, 3});
        w.conv1_ln = &mf.tensor(p + "subsample_conv_projection.layer1.norm.weight");
        w.input_proj = &mf.tensor(p + "subsample_conv_projection.input_proj_linear.weight");
        check_shape(*w.input_proj, {a.hidden, (a.conv_ch0 / 4) * a.conv_ch1});
        for (int64_t i = 0; i < a.layers; ++i)
        {
            std::string lp = p + "layers." + std::to_string(i) + ".";
            AudioLayerW L{};
            auto ffw = [&](const std::string &n) -> AudioFFW
            {
                AudioFFW f{};
                f.l1 = bind_clip(mf, lp + n + ".ffw_layer_1", a.clipped, a.hidden * 4, a.hidden);
                f.l2 = bind_clip(mf, lp + n + ".ffw_layer_2", a.clipped, a.hidden, a.hidden * 4);
                f.pre_norm = &mf.tensor(lp + n + ".pre_layer_norm.weight");
                f.post_norm = &mf.tensor(lp + n + ".post_layer_norm.weight");
                return f;
            };
            L.ffw1 = ffw("feed_forward1");
            L.ffw2 = ffw("feed_forward2");
            L.q = bind_clip(mf, lp + "self_attn.q_proj", a.clipped, a.hidden, a.hidden);
            L.k = bind_clip(mf, lp + "self_attn.k_proj", a.clipped, a.hidden, a.hidden);
            L.v = bind_clip(mf, lp + "self_attn.v_proj", a.clipped, a.hidden, a.hidden);
            L.post = bind_clip(mf, lp + "self_attn.post", a.clipped, a.hidden, a.hidden);
            L.rel_k = &mf.tensor(lp + "self_attn.relative_k_proj.weight");
            check_shape(*L.rel_k, {a.hidden, a.hidden});
            L.per_dim_scale = &mf.tensor(lp + "self_attn.per_dim_scale");
            check_shape(*L.per_dim_scale, {a.head_dim});
            L.lconv_start = bind_clip(mf, lp + "lconv1d.linear_start", a.clipped, a.hidden * 2, a.hidden);
            L.lconv_end = bind_clip(mf, lp + "lconv1d.linear_end", a.clipped, a.hidden, a.hidden);
            L.lconv_dw = &mf.tensor(lp + "lconv1d.depthwise_conv1d.weight");
            check_shape(*L.lconv_dw, {a.hidden, 1, a.conv_kernel});
            L.lconv_pre_norm = &mf.tensor(lp + "lconv1d.pre_layer_norm.weight");
            L.lconv_conv_norm = &mf.tensor(lp + "lconv1d.conv_norm.weight");
            L.norm_pre_attn = &mf.tensor(lp + "norm_pre_attn.weight");
            L.norm_post_attn = &mf.tensor(lp + "norm_post_attn.weight");
            L.norm_out = &mf.tensor(lp + "norm_out.weight");
            w.layers.push_back(L);
        }
        w.out_proj_w = &mf.tensor(p + "output_proj.weight");
        check_shape(*w.out_proj_w, {a.output_proj_dims, a.hidden});
        w.out_proj_b = &mf.tensor(p + "output_proj.bias");
        return w;
    }

    inline double silu(double x) { return x / (1.0 + fmath::exp(-x)); }

    // torch softplus: x > 20 ? x : log(1 + exp(x))
    inline double softplus(double x) { return x > 20.0 ? x : fmath::log(1.0 + fmath::exp(x)); }

    // LayerNorm with weight but NO bias (elementwise_affine=True, bias=False).
    // dt != F64: one output rounding (internals canonical f64).
    inline void layernorm_nobias_rows(const double *X, const st::Tensor &w, double *Y,
                                      int64_t rows, int64_t dim, double eps,
                                      prec::Dtype dt = prec::Dtype::F64)
    {
        std::vector<double> ww(static_cast<size_t>(dim));
        load_vec(w, 0, dim, ww.data(), dt);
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
                y[i] = prec::round_act(dt, (x[i] - mean) * rstd * ww[size_t(i)]);
        }
    }

    // Conv2d 3x3 stride 2 pad 1, no bias: in [Cin, H, W] -> out [Cout, ceil(H/2), ceil(W/2)].
    // dt != F64: weights at storage dtype; one output rounding per element (exact acc).
    inline void conv2d_s2(const st::Tensor &W, const std::vector<double> &in, int64_t Cin,
                          int64_t H, int64_t Wd, std::vector<double> &out, int64_t Cout,
                          int64_t &Ho, int64_t &Wo, prec::Dtype dt = prec::Dtype::F64)
    {
        Ho = (H + 1) / 2;
        Wo = (Wd + 1) / 2;
        out.assign(size_t(Cout * Ho * Wo), 0.0);
        std::vector<double> wf(size_t(Cout * Cin * 9));
        load_vec(W, 0, Cout * Cin * 9, wf.data(), dt);
#pragma omp parallel for schedule(static) collapse(2)
        for (int64_t co = 0; co < Cout; ++co)
            for (int64_t oy = 0; oy < Ho; ++oy)
                for (int64_t ox = 0; ox < Wo; ++ox)
                {
                    double acc = 0;
                    for (int64_t ci = 0; ci < Cin; ++ci)
                        for (int64_t ky = 0; ky < 3; ++ky)
                            for (int64_t kx = 0; kx < 3; ++kx)
                            {
                                const int64_t iy = oy * 2 + ky - 1, ix = ox * 2 + kx - 1;
                                if (iy < 0 || iy >= H || ix < 0 || ix >= Wd)
                                    continue;
                                acc += wf[size_t(((co * Cin + ci) * 3 + ky) * 3 + kx)] *
                                       in[size_t((ci * H + iy) * Wd + ix)];
                            }
                    out[size_t((co * Ho + oy) * Wo + ox)] = prec::round_act(dt, acc);
                }
    }

    // Full conformer: input_features [F, mel] (+valid frame count) -> soft tokens
    // [n_soft, text_hidden]. Batch=1; the frame mask is a prefix mask (valid_frames).
    inline void audio_forward(const AudioConfig &a, AudioWeights &w,
                              const std::vector<double> &feats, int64_t F, int64_t mel,
                              int64_t valid_frames, std::vector<double> &soft_out,
                              int64_t &n_soft, bool compat,
                              prec::Dtype dt = prec::Dtype::F64)
    {
        const bool lp = dt != prec::Dtype::F64;
        auto rnd = [dt](double x)
        { return prec::round_act(dt, x); };
        const int64_t Ht = a.text_hidden;
        if (a.unified)
        {
            if (mel != a.output_proj_dims && mel != a.audio_embed_dim)
                throw std::runtime_error("unified audio: unexpected frame dim");
            std::vector<double> h(feats.begin(), feats.begin() + valid_frames * mel);
            if (lp) // raw f32 frames cast to storage dtype at the embedder (L873-874)
                for (auto &v : h)
                    v = rnd(v);
            rmsnorm_rows(h.data(), nullptr, a.rms_eps, h.data(), valid_frames, mel, compat, dt);
            soft_out.assign(size_t(valid_frames * Ht), 0.0);
            gemm(*w.embed_proj, h.data(), soft_out.data(), valid_frames, mel, Ht, dt);
            n_soft = valid_frames;
            return;
        }
        if (mel != a.conv_ch0)
            throw std::runtime_error("audio: mel bins must equal subsampling_conv_channels[0]");

        // ---- SSCP. The mask zeroes invalid frames before each conv (L372-374);
        // the conv input casts to the storage dtype (`.to(conv.weight.dtype)`, L376).
        std::vector<double> x(feats); // [1, F, mel] as [Cin=1][H=F][W=mel]
        for (int64_t t = valid_frames; t < F; ++t)
            for (int64_t j = 0; j < mel; ++j)
                x[size_t(t * mel + j)] = 0.0;
        if (lp)
            for (auto &v : x)
                v = rnd(v);
        int64_t H1, W1, H2, W2;
        std::vector<double> c0, c1;
        conv2d_s2(*w.conv0, x, 1, F, mel, c0, a.conv_ch0, H1, W1, dt);
        // LayerNorm over channels: permute to [H, W, C] rows
        {
            std::vector<double> tmp(size_t(H1 * W1 * a.conv_ch0));
            for (int64_t c = 0; c < a.conv_ch0; ++c)
                for (int64_t y = 0; y < H1; ++y)
                    for (int64_t z = 0; z < W1; ++z)
                        tmp[size_t((y * W1 + z) * a.conv_ch0 + c)] = c0[size_t((c * H1 + y) * W1 + z)];
            layernorm_nobias_rows(tmp.data(), *w.conv0_ln, tmp.data(), H1 * W1, a.conv_ch0,
                                  a.rms_eps, dt);
            for (int64_t c = 0; c < a.conv_ch0; ++c)
                for (int64_t y = 0; y < H1; ++y)
                    for (int64_t z = 0; z < W1; ++z)
                        c0[size_t((c * H1 + y) * W1 + z)] =
                            std::max(0.0, tmp[size_t((y * W1 + z) * a.conv_ch0 + c)]);
        }
        int64_t valid1 = (valid_frames + 1) / 2; // mask[:, ::2]
        // zero invalid rows before conv1 (mask multiply, L372-374)
        for (int64_t c = 0; c < a.conv_ch0; ++c)
            for (int64_t y = valid1; y < H1; ++y)
                for (int64_t z = 0; z < W1; ++z)
                    c0[size_t((c * H1 + y) * W1 + z)] = 0.0;
        conv2d_s2(*w.conv1, c0, a.conv_ch0, H1, W1, c1, a.conv_ch1, H2, W2, dt);
        {
            std::vector<double> tmp(size_t(H2 * W2 * a.conv_ch1));
            for (int64_t c = 0; c < a.conv_ch1; ++c)
                for (int64_t y = 0; y < H2; ++y)
                    for (int64_t z = 0; z < W2; ++z)
                        tmp[size_t((y * W2 + z) * a.conv_ch1 + c)] = c1[size_t((c * H2 + y) * W2 + z)];
            layernorm_nobias_rows(tmp.data(), *w.conv1_ln, tmp.data(), H2 * W2, a.conv_ch1,
                                  a.rms_eps, dt);
            for (int64_t c = 0; c < a.conv_ch1; ++c)
                for (int64_t y = 0; y < H2; ++y)
                    for (int64_t z = 0; z < W2; ++z)
                        c1[size_t((c * H2 + y) * W2 + z)] =
                            std::max(0.0, tmp[size_t((y * W2 + z) * a.conv_ch1 + c)]);
        }
        const int64_t T = H2, valid2 = (valid1 + 1) / 2;
        // permute(0,2,3,1) reshape: [T, W2*C1] with feature index = z * C1 + c
        const int64_t feat_dim = W2 * a.conv_ch1;
        std::vector<double> seq(size_t(T * feat_dim));
        for (int64_t y = 0; y < T; ++y)
            for (int64_t z = 0; z < W2; ++z)
                for (int64_t c = 0; c < a.conv_ch1; ++c)
                    seq[size_t(y * feat_dim + z * a.conv_ch1 + c)] = c1[size_t((c * H2 + y) * W2 + z)];
        std::vector<double> h(size_t(T * a.hidden));
        gemm(*w.input_proj, seq.data(), h.data(), T, feat_dim, a.hidden, dt);
        const char *dbg = getenv("GEMMA4_AUDIO_DEBUG");
        auto dump_stage = [&](const std::string &name, const std::vector<double> &v)
        {
            if (!dbg)
                return;
            std::ofstream f(std::string(dbg) + "/" + name + ".bin", std::ios::binary);
            f.write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size() * 8));
        };
        dump_stage("sscp", h);

        // ---- relative position encoding (13 rows, position values left-1 .. 0)
        const int64_t n_rel = (a.chunk + a.left - 1 + a.right) / 2 + 1;
        const int64_t half = a.hidden / 2;
        std::vector<double> rel_emb(size_t(n_rel * a.hidden));
        {
            const double inc = fmath::log(10000.0) / double(std::max<int64_t>(half - 1, 1));
            for (int64_t p = 0; p < n_rel; ++p)
            {
                const double posv = double(n_rel - 1 - p); // arange(context//2, -1, -1)
                for (int64_t j = 0; j < half; ++j)
                {
                    double t = posv * fmath::exp(double(j) * -inc);
                    if (lp)
                    {
                        // inv_timescales buffer: instantiated at storage dtype, values
                        // computed in f32 by _init_weights then cast (measured chain,
                        // py/probe_bf16.py): rnd16(rnd32(exp(rnd32(j * f32(-inc)))))
                        const float arg = float(j) * float(-inc);
                        const double it =
                            rnd(double(float(fmath::exp(double(arg)))));
                        // scaled_time = position * inv_timescales (int64 x storage
                        // tensor -> storage), then sin/cos round at materialization
                        const double st = rnd(posv * it);
                        rel_emb[size_t(p * a.hidden + j)] = rnd(fmath::sin(st));
                        rel_emb[size_t(p * a.hidden + half + j)] = rnd(fmath::cos(st));
                    }
                    else if (compat)
                    { // stock: f32 inv_timescales buffer + f32 product
                        float t32 = float(posv) * float(fmath::exp(double(j) * -inc));
                        rel_emb[size_t(p * a.hidden + j)] = double(float(fmath::sin(double(t32))));
                        rel_emb[size_t(p * a.hidden + half + j)] = double(float(fmath::cos(double(t32))));
                    }
                    else
                    {
                        rel_emb[size_t(p * a.hidden + j)] = fmath::sin(t);
                        rel_emb[size_t(p * a.hidden + half + j)] = fmath::cos(t);
                    }
                }
            }
        }

        const int64_t nh = a.heads, D = a.head_dim, win = a.left - 1; // past incl self
        const double q_scale_f64 = (1.0 / std::sqrt(double(D))) / fmath::log(2.0);
        const double k_scale_f64 = fmath::log(1.0 + fmath::exp(1.0)) / fmath::log(2.0);
        // python-float scalars enter the f32 region as f32 values
        const double q_scale = lp ? prec::round_f32(q_scale_f64) : q_scale_f64;
        const double k_scale = lp ? prec::round_f32(k_scale_f64) : k_scale_f64;

        std::vector<double> buf1(size_t(T * a.hidden)), buf2(size_t(T * 4 * a.hidden));
        std::vector<double> Q(size_t(T * a.hidden)), K(size_t(T * a.hidden)),
            Vv(size_t(T * a.hidden)), O(size_t(T * a.hidden));
        std::vector<double> relk(size_t(n_rel * a.hidden));
        std::vector<double> nw(static_cast<size_t>(a.hidden)), pds(static_cast<size_t>(D));

        auto rms = [&](const st::Tensor &wt, const double *in, double *out, int64_t rows)
        {
            load_vec(wt, 0, a.hidden, nw.data(), dt);
            rmsnorm_rows(in, nw.data(), a.rms_eps, out, rows, a.hidden, compat, dt);
        };
        auto clamp_all = [&](double *p, int64_t n)
        {
            // torch.clamp on a storage-dtype tensor materializes: a clamped value
            // becomes rnd(bound) (f32(1e10) is exact; its bf16 rounding is not 1e10)
            if (lp)
                for (int64_t i = 0; i < n; ++i)
                    p[i] = rnd(std::min(std::max(p[i], -a.grad_clip), a.grad_clip));
            else
                for (int64_t i = 0; i < n; ++i)
                    p[i] = std::min(std::max(p[i], -a.grad_clip), a.grad_clip);
        };
        auto ffw_block = [&](const AudioFFW &f, std::vector<double> &hh)
        {
            std::vector<double> r(hh);
            clamp_all(hh.data(), T * a.hidden);
            rms(*f.pre_norm, hh.data(), buf1.data(), T);
            clip_gemm(f.l1, buf1, buf2.data(), T, a.hidden, a.hidden * 4, dt);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < T * a.hidden * 4; ++i)
                buf2[size_t(i)] = lp ? rnd(silu(buf2[size_t(i)])) : silu(buf2[size_t(i)]);
            clip_gemm(f.l2, buf2, hh.data(), T, a.hidden * 4, a.hidden, dt);
            clamp_all(hh.data(), T * a.hidden);
            rms(*f.post_norm, hh.data(), hh.data(), T);
            if (lp)
            { // `hidden *= 0.5; hidden += residual` — two materializations (L444-445)
                for (int64_t i = 0; i < T * a.hidden; ++i)
                    hh[size_t(i)] =
                        rnd(rnd(hh[size_t(i)] * a.residual_weight) + r[size_t(i)]);
            }
            else
                for (int64_t i = 0; i < T * a.hidden; ++i)
                    hh[size_t(i)] = hh[size_t(i)] * a.residual_weight + r[size_t(i)];
        };

        for (auto &L : w.layers)
        {
            ffw_block(L.ffw1, h);
            std::vector<double> residual(h);
            clamp_all(h.data(), T * a.hidden);
            rms(*L.norm_pre_attn, h.data(), buf1.data(), T);

            clip_gemm(L.q, buf1, Q.data(), T, a.hidden, a.hidden, dt);
            clip_gemm(L.k, buf1, K.data(), T, a.hidden, a.hidden, dt);
            clip_gemm(L.v, buf1, Vv.data(), T, a.hidden, a.hidden, dt);
            gemm(*L.rel_k, rel_emb.data(), relk.data(), n_rel, a.hidden, a.hidden, dt);
            load_vec(*L.per_dim_scale, 0, D, pds.data(), dt);
            std::vector<double> qmul(static_cast<size_t>(D));
            std::vector<double> spd(static_cast<size_t>(D));
            for (int64_t d = 0; d < D; ++d)
            {
                // F.softplus(per_dim_scale) materializes at storage dtype (L318)
                spd[size_t(d)] = lp ? rnd(softplus(pds[size_t(d)])) : softplus(pds[size_t(d)]);
                qmul[size_t(d)] = q_scale * spd[size_t(d)];
            }
            if (lp)
            { // f32 region (L314-319): q/k/v upcast exactly; q * q_scale and
              // * softplus(...) are two f32 ops; k * k_scale one
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t j = 0; j < a.hidden; ++j)
                    {
                        double &qv = Q[size_t(t * a.hidden + j)];
                        qv = prec::round_f32(
                            prec::round_f32(qv * q_scale) * spd[size_t(j % D)]);
                        double &kv = K[size_t(t * a.hidden + j)];
                        kv = prec::round_f32(kv * k_scale);
                    }
            }
            else if (compat)
            { // stock casts q/k/v to f32 before scaling (L314-319)
                for (int64_t i = 0; i < T * a.hidden; ++i)
                {
                    Q[size_t(i)] = double(float(Q[size_t(i)]));
                    K[size_t(i)] = double(float(K[size_t(i)])) * k_scale;
                    Vv[size_t(i)] = double(float(Vv[size_t(i)]));
                }
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t j = 0; j < a.hidden; ++j)
                        Q[size_t(t * a.hidden + j)] *= qmul[size_t(j % D)];
            }
            else
            {
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t j = 0; j < a.hidden; ++j)
                    {
                        Q[size_t(t * a.hidden + j)] *= qmul[size_t(j % D)];
                        K[size_t(t * a.hidden + j)] *= k_scale;
                    }
            }

#pragma omp parallel for schedule(static) collapse(2)
            for (int64_t hh2 = 0; hh2 < nh; ++hh2)
                for (int64_t tq = 0; tq < T; ++tq)
                {
                    const double *q = &Q[size_t(tq * a.hidden + hh2 * D)];
                    const int64_t lo = std::max<int64_t>(0, tq - (win - 1));
                    // valid keys: window AND frame validity (invalid → excluded,
                    // matching masked_fill(-1e9) + softmax)
                    const int64_t hi = std::min<int64_t>(tq, valid2 - 1);
                    double *o = &O[size_t(tq * a.hidden + hh2 * D)];
                    for (int64_t d = 0; d < D; ++d)
                        o[d] = 0.0;
                    if (tq >= valid2 || lo > hi)
                        continue; // fully masked query row (output stripped later)
                    std::vector<double> sc(size_t(hi - lo + 1));
                    double mx = -HUGE_VAL;
                    for (int64_t tk = lo; tk <= hi; ++tk)
                    {
                        const double *k = &K[size_t(tk * a.hidden + hh2 * D)];
                        const double *rk = &relk[size_t((n_rel - 1 - (tq - tk)) * a.hidden + hh2 * D)];
                        double ac = 0, bd = 0;
                        for (int64_t d = 0; d < D; ++d)
                        {
                            ac += q[d] * k[d];
                            bd += q[d] * rk[d];
                        }
                        double s;
                        if (lp)
                        { // f32 region: matrix_ac / matrix_bd are separate f32
                          // matmuls, then +, /cap, tanh, *cap each materialize f32
                          // (L331-341); cap is the storage-dtype softcap buffer (50)
                            ac = prec::round_f32(ac);
                            bd = prec::round_f32(bd);
                            s = prec::round_f32(ac + bd);
                            s = prec::round_f32(s / a.logit_cap);
                            s = prec::round_f32(fmath::tanh(s));
                            s = prec::round_f32(s * a.logit_cap);
                        }
                        else
                        {
                            s = ac + bd;
                            s = fmath::tanh(s / a.logit_cap) * a.logit_cap;
                        }
                        sc[size_t(tk - lo)] = s;
                        mx = std::max(mx, s);
                    }
                    if (compat)
                    {
                        float m32 = -HUGE_VALF, sum32 = 0;
                        for (auto &s : sc)
                            m32 = std::max(m32, float(s));
                        for (auto &s : sc)
                        {
                            float e = float(fmath::exp(double(float(s) - m32)));
                            s = e;
                            sum32 += e;
                        }
                        for (auto &s : sc)
                            s = double(float(s) / sum32);
                    }
                    else
                    {
                        double sum = 0;
                        for (auto &s : sc)
                        {
                            s = fmath::exp(s - mx);
                            sum += s;
                        }
                        if (lp) // softmax(dtype=f32).to(value.dtype) — value is f32
                            for (auto &s : sc)
                                s = prec::round_f32(s / sum);
                        else
                            for (auto &s : sc)
                                s /= sum;
                    }
                    for (int64_t tk = lo; tk <= hi; ++tk)
                    {
                        const double p = sc[size_t(tk - lo)];
                        const double *v = &Vv[size_t(tk * a.hidden + hh2 * D)];
                        for (int64_t d = 0; d < D; ++d)
                            o[d] += p * v[d];
                    }
                    if (lp)
                    { // P @ V is an f32 matmul; `.to(hidden.dtype)` rounds to storage
                        for (int64_t d = 0; d < D; ++d)
                            o[d] = rnd(prec::round_f32(o[d]));
                    }
                }
            clip_gemm(L.post, O, buf1.data(), T, a.hidden, a.hidden, dt);
            clamp_all(buf1.data(), T * a.hidden);
            rms(*L.norm_post_attn, buf1.data(), buf1.data(), T);
            if (lp)
                for (int64_t i = 0; i < T * a.hidden; ++i)
                    h[size_t(i)] = rnd(buf1[size_t(i)] + residual[size_t(i)]);
            else
                for (int64_t i = 0; i < T * a.hidden; ++i)
                    h[size_t(i)] = buf1[size_t(i)] + residual[size_t(i)];

            // lconv1d
            {
                std::vector<double> r(h);
                rms(*L.lconv_pre_norm, h.data(), buf1.data(), T);
                std::vector<double> g2(size_t(T * a.hidden * 2));
                clip_gemm(L.lconv_start, buf1, g2.data(), T, a.hidden, a.hidden * 2, dt);
                // GLU(dim=-1): first half * sigmoid(second half) — one materialization
                std::vector<double> gl(size_t(T * a.hidden));
#pragma omp parallel for schedule(static)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t j = 0; j < a.hidden; ++j)
                    {
                        const double x1 = g2[size_t(t * 2 * a.hidden + j)];
                        const double x2 = g2[size_t(t * 2 * a.hidden + a.hidden + j)];
                        const double v = x1 * (1.0 / (1.0 + fmath::exp(-x2)));
                        gl[size_t(t * a.hidden + j)] = lp ? rnd(v) : v;
                    }
                // depthwise causal conv1d, kernel k, left pad k-1, no bias
                std::vector<double> kw(size_t(a.hidden * a.conv_kernel));
                load_vec(*L.lconv_dw, 0, a.hidden * a.conv_kernel, kw.data(), dt);
                std::vector<double> cv(size_t(T * a.hidden), 0.0);
#pragma omp parallel for schedule(static)
                for (int64_t j = 0; j < a.hidden; ++j)
                    for (int64_t t = 0; t < T; ++t)
                    {
                        double acc = 0;
                        for (int64_t kk = 0; kk < a.conv_kernel; ++kk)
                        {
                            const int64_t src = t - (a.conv_kernel - 1) + kk;
                            if (src >= 0)
                                acc += kw[size_t(j * a.conv_kernel + kk)] * gl[size_t(src * a.hidden + j)];
                        }
                        cv[size_t(t * a.hidden + j)] = lp ? rnd(acc) : acc;
                    }
                clamp_all(cv.data(), T * a.hidden);
                rms(*L.lconv_conv_norm, cv.data(), cv.data(), T);
#pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < T * a.hidden; ++i)
                    cv[size_t(i)] = lp ? rnd(silu(cv[size_t(i)])) : silu(cv[size_t(i)]);
                clip_gemm(L.lconv_end, cv, h.data(), T, a.hidden, a.hidden, dt);
                if (lp)
                    for (int64_t i = 0; i < T * a.hidden; ++i)
                        h[size_t(i)] = rnd(h[size_t(i)] + r[size_t(i)]);
                else
                    for (int64_t i = 0; i < T * a.hidden; ++i)
                        h[size_t(i)] += r[size_t(i)];
            }

            ffw_block(L.ffw2, h);
            clamp_all(h.data(), T * a.hidden);
            rms(*L.norm_out, h.data(), h.data(), T);
            dump_stage("layer" + std::to_string(int(&L - &w.layers[0])), h);
        }

        // output_proj (with bias) on valid frames -> embed_audio -> text space
        std::vector<double> proj(size_t(valid2 * a.output_proj_dims));
        gemm(*w.out_proj_w, h.data(), proj.data(), valid2, a.hidden, a.output_proj_dims, dt,
             /*round_out=*/false);
        std::vector<double> ob(static_cast<size_t>(a.output_proj_dims));
        load_vec(*w.out_proj_b, 0, a.output_proj_dims, ob.data(), dt);
        for (int64_t t = 0; t < valid2; ++t)
            for (int64_t j = 0; j < a.output_proj_dims; ++j)
                proj[size_t(t * a.output_proj_dims + j)] = prec::round_act(
                    dt, proj[size_t(t * a.output_proj_dims + j)] + ob[size_t(j)]);
        rmsnorm_rows(proj.data(), nullptr, a.rms_eps, proj.data(), valid2, a.output_proj_dims,
                     compat, dt);
        soft_out.assign(size_t(valid2 * Ht), 0.0);
        gemm(*w.embed_proj, proj.data(), soft_out.data(), valid2, a.output_proj_dims, Ht, dt);
        dump_stage("soft", soft_out);
        dump_stage("proj", proj);
        n_soft = valid2;
    }

} // namespace gemma4
