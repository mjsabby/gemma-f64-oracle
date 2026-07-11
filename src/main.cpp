// gemma4-oracle: float64 CPU reference ("oracle") forward for Gemma 4 text models.
// Input: token ids. Output: logits (f64 [T,V]) + optional per-layer hidden dumps,
// in the same dump format as py/ref_forward.py so py/diff_logits.py can compare.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gemma4.hpp"
#include "hf.hpp"
#include "mtp.hpp"
#include "vision.hpp"
#include "audio.hpp"

namespace
{

    std::vector<int64_t> parse_ids(const std::string &spec)
    {
        std::string text = spec;
        if (hf::is_file(spec))
            text = hf::read_file(spec);
        for (auto &ch : text)
            if (ch == ',' || ch == '\n' || ch == '\t' || ch == '\r')
                ch = ' ';
        std::vector<int64_t> ids;
        std::istringstream ss(text);
        int64_t v;
        while (ss >> v)
            ids.push_back(v);
        return ids;
    }

    void write_bin(const std::string &path, const double *data, size_t n)
    {
        std::ofstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot write " + path);
        f.write(reinterpret_cast<const char *>(data), std::streamsize(n * 8));
        if (!f)
            throw std::runtime_error("short write to " + path);
    }

    struct DumpHooks final : gemma4::ForwardHooks
    {
        std::string dir;
        int64_t T = 0, count = 0;
        void on_hidden(int64_t index, const double *data, int64_t width) override
        {
            char name[64];
            snprintf(name, sizeof name, "/hidden_%02lld.bin", (long long)index);
            write_bin(dir + name, data, size_t(T * width));
            count = std::max(count, index + 1);
        }
    };

    void usage()
    {
        fprintf(stderr,
                "usage: gemma4-oracle --model <dir|org/repo> --ids <list|file> --out <dir>\n"
                "                     [--revision main] [--dump-hidden] [--threads N] [--top K]\n"
                "                     [--hf-f32-compat]  (replicate stock HF's three f32 sites)\n"
                "                     [--dtype f64|bf16|f16]  (storage dtype; default f64)\n"
                "                     [--attn eager|flash]    (dtype!=f64: S/P materialization)\n"
                "  --model     snapshot directory, or repo id resolved via the local HF cache\n"
                "  --ids       comma/space separated token ids, or a file containing them\n"
                "  --out       output dir: logits.bin (f64 [T,V]) + meta.json (+ hidden_XX.bin)\n");
    }

} // namespace

int main(int argc, char **argv)
{
    std::string model, ids_spec, out_dir, revision = "main", mtp_repo, mm_dir, audio_dir;
    std::string dtype_s = "f64", attn_s = "eager";
    bool dump_hidden = false, hf_f32_compat = false;
    int threads = 0, topk = 5;
    int64_t n_draft = 8;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        auto next = [&]() -> std::string
        {
            if (i + 1 >= argc)
            {
                usage();
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--model")
            model = next();
        else if (a == "--ids")
            ids_spec = next();
        else if (a == "--out")
            out_dir = next();
        else if (a == "--revision")
            revision = next();
        else if (a == "--dump-hidden")
            dump_hidden = true;
        else if (a == "--hf-f32-compat")
            hf_f32_compat = true;
        else if (a == "--mtp")
            mtp_repo = next();
        else if (a == "--mm-inputs")
            mm_dir = next();
        else if (a == "--audio-inputs")
            audio_dir = next();
        else if (a == "--draft")
            n_draft = atoll(next().c_str());
        else if (a == "--threads")
            threads = atoi(next().c_str());
        else if (a == "--top")
            topk = atoi(next().c_str());
        else if (a == "--dtype")
            dtype_s = next();
        else if (a == "--attn")
            attn_s = next();
        else
        {
            fprintf(stderr, "unknown arg: %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (model.empty() || ids_spec.empty() || out_dir.empty())
    {
        usage();
        return 2;
    }
#ifdef _OPENMP
    if (threads > 0)
        omp_set_num_threads(threads);
#endif

    try
    {
        auto t0 = std::chrono::steady_clock::now();
        std::string snap = hf::resolve_model(model, revision);
        hf::ModelFiles mf(snap);
        gemma4::Config cfg = gemma4::parse_config(*mf.config);
        gemma4::Weights w = gemma4::bind_weights(mf, cfg);
        auto t1 = std::chrono::steady_clock::now();

        std::vector<int64_t> ids = parse_ids(ids_spec);
        fprintf(stderr,
                "model: %s\n  prefix '%s', %lld layers, hidden %lld, vocab %lld, T=%zu\n",
                snap.c_str(), w.prefix.c_str(), (long long)cfg.num_hidden_layers,
                (long long)cfg.hidden_size, (long long)cfg.vocab_size, ids.size());

        std::string mk = "mkdir -p '" + out_dir + "'";
        if (system(mk.c_str()) != 0)
            throw std::runtime_error("cannot create " + out_dir);

        DumpHooks hooks;
        hooks.dir = out_dir;
        hooks.T = int64_t(ids.size());
        gemma4::ForwardOptions fopt;
        fopt.hooks = dump_hidden ? &hooks : nullptr;
        fopt.hf_f32_compat = hf_f32_compat;
        fopt.dtype = prec::parse_dtype(dtype_s);
        if (attn_s == "flash")
            fopt.attn_flash = true;
        else if (attn_s != "eager")
            throw std::runtime_error("unknown --attn: " + attn_s + " (want eager|flash)");
        gemma4::MtpCapture cap;
        if (!mtp_repo.empty())
            fopt.mtp_capture = &cap;

        // multimodal inputs: processor dumps (pixel_values f32, positions i64, types)
        std::vector<double> soft;
        std::vector<int> mm_types;
        if (!mm_dir.empty())
        {
            auto meta = minijson::parse(hf::read_file(mm_dir + "/meta.json"));
            gemma4::VisionConfig vcfg = gemma4::parse_vision_config(*mf.config, cfg.hidden_size);
            gemma4::VisionWeights vw = gemma4::bind_vision_weights(mf, vcfg);
            const auto &types = meta->at("mm_token_type_ids");
            for (size_t i = 0; i < types.size(); ++i)
                mm_types.push_back(int(types[i].as_int()));
            const auto &imgs = meta->at("images");
            std::ifstream pv(mm_dir + "/pixel_values.bin", std::ios::binary);
            std::ifstream pp(mm_dir + "/image_position_ids.bin", std::ios::binary);
            if (!pv || !pp)
                throw std::runtime_error("missing pixel_values.bin / image_position_ids.bin");
            for (size_t im = 0; im < imgs.size(); ++im)
            {
                const int64_t P = imgs[im].at("n_patches").as_int();
                const int64_t pd = imgs[im].at("patch_dim").as_int();
                std::vector<float> raw(size_t(P * pd));
                pv.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size() * 4));
                std::vector<double> pixels(raw.begin(), raw.end());
                std::vector<int64_t> pos(size_t(P * 2));
                pp.read(reinterpret_cast<char *>(pos.data()), std::streamsize(pos.size() * 8));
                if (!pv || !pp)
                    throw std::runtime_error("short read on mm inputs");
                std::vector<double> s1;
                int64_t n1 = 0;
                gemma4::vision_forward(vcfg, vw, pixels, pos, P, s1, n1, hf_f32_compat,
                                       fopt.dtype, fopt.attn_flash);
                soft.insert(soft.end(), s1.begin(), s1.end());
                fprintf(stderr, "image %zu: %lld patches -> %lld soft tokens\n", im,
                        (long long)P, (long long)n1);
            }
            fopt.mm_soft = &soft;
            fopt.mm_types = &mm_types;
        }

        std::vector<double> audio_soft;
        std::vector<int> audio_types;
        if (!audio_dir.empty())
        {
            auto ameta = minijson::parse(hf::read_file(audio_dir + "/meta.json"));
            gemma4::AudioConfig acfg2 = gemma4::parse_audio_config(*mf.config, cfg.hidden_size);
            gemma4::AudioWeights aw2 = gemma4::bind_audio_weights(mf, acfg2);
            const auto &types = ameta->at("mm_token_type_ids");
            audio_types.clear();
            for (size_t i = 0; i < types.size(); ++i)
                audio_types.push_back(int(types[i].as_int()));
            const auto &clips = ameta->at("audios");
            std::ifstream fin(audio_dir + "/input_features.bin", std::ios::binary);
            if (!fin)
                throw std::runtime_error("missing input_features.bin");
            for (size_t ci = 0; ci < clips.size(); ++ci)
            {
                const int64_t F = clips[ci].at("frames").as_int();
                const int64_t mel = clips[ci].at("dim").as_int();
                const int64_t valid = clips[ci].at("valid_frames").as_int();
                std::vector<float> raw(size_t(F * mel));
                fin.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size() * 4));
                if (!fin)
                    throw std::runtime_error("short read on input_features.bin");
                std::vector<double> feats(raw.begin(), raw.end());
                std::vector<double> s1;
                int64_t n1 = 0;
                gemma4::audio_forward(acfg2, aw2, feats, F, mel, valid, s1, n1, hf_f32_compat,
                                      fopt.dtype);
                audio_soft.insert(audio_soft.end(), s1.begin(), s1.end());
                fprintf(stderr, "audio %zu: %lld frames (%lld valid) -> %lld soft tokens\n", ci,
                        (long long)F, (long long)valid, (long long)n1);
            }
            fopt.audio_soft = &audio_soft;
            if (!fopt.mm_types)
                fopt.mm_types = &audio_types;
        }

        std::vector<double> logits = gemma4::forward(cfg, w, mf, ids, fopt);
        auto t2 = std::chrono::steady_clock::now();

        if (!mtp_repo.empty())
        {
            hf::ModelFiles amf(hf::resolve_model(mtp_repo, "main"));
            gemma4::AssistantConfig acfg = gemma4::parse_assistant_config(*amf.config);
            gemma4::AssistantWeights aw = gemma4::bind_assistant_weights(amf, acfg);
            gemma4::MtpResult mtp = gemma4::mtp_draft(cfg, w, acfg, aw, cap, ids.back(), n_draft,
                                                      hf_f32_compat, fopt.dtype, fopt.attn_flash);
            std::string mdir = out_dir + "/mtp";
            if (system(("mkdir -p '" + mdir + "'").c_str()) != 0)
                throw std::runtime_error("cannot create " + mdir);
            write_bin(mdir + "/logits.bin", mtp.logits.data(), mtp.logits.size());
            std::ostringstream mm;
            mm << "{\n \"kind\": \"cpp_oracle_mtp\",\n \"assistant\": \"" << mtp_repo
               << "\",\n \"ids\": [";
            for (size_t i = 0; i < ids.size(); ++i)
                mm << (i ? "," : "") << ids[i];
            mm << "],\n \"T\": " << n_draft << ",\n \"V\": " << acfg.text.vocab_size
               << ",\n \"draft_tokens\": [";
            for (size_t i = 0; i < mtp.tokens.size(); ++i)
                mm << (i ? "," : "") << mtp.tokens[i];
            mm << "],\n \"n_hidden\": 0\n}\n";
            std::ofstream(mdir + "/meta.json") << mm.str();
            printf("mtp drafted tokens:");
            for (int64_t t : mtp.tokens)
                printf(" %lld", (long long)t);
            printf("\n");
        }

        const int64_t T = int64_t(ids.size()), V = cfg.vocab_size;
        write_bin(out_dir + "/logits.bin", logits.data(), size_t(T * V));

        std::ostringstream meta;
        meta << "{\n \"kind\": \"cpp_oracle\",\n \"model\": \"" << snap << "\",\n \"ids\": [";
        for (size_t i = 0; i < ids.size(); ++i)
            meta << (i ? "," : "") << ids[i];
        const char *mode = hf_f32_compat ? "hf_f32_compat"
                           : fopt.dtype != prec::Dtype::F64
                               ? (fopt.attn_flash ? "lp_flash" : "lp_eager")
                               : "pure_f64";
        meta << "],\n \"T\": " << T << ",\n \"V\": " << V << ",\n \"pure\": "
             << (hf_f32_compat ? "false" : "true") << ",\n \"dtype\": \""
             << prec::dtype_name(fopt.dtype) << "\",\n \"mode\": \"" << mode
             << "\",\n \"n_hidden\": " << (dump_hidden ? hooks.count : 0) << "\n}\n";
        std::ofstream(out_dir + "/meta.json") << meta.str();

        // human sanity: top-k of the last position
        const double *last = &logits[size_t((T - 1) * V)];
        std::vector<int64_t> idx(static_cast<size_t>(V));
        for (int64_t i = 0; i < V; ++i)
            idx[size_t(i)] = i;
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int64_t a, int64_t b)
                          { return last[a] > last[b]; });
        printf("last-position top%d:", topk);
        for (int k = 0; k < topk; ++k)
            printf(" (%lld, %.6f)", (long long)idx[size_t(k)], last[idx[size_t(k)]]);
        printf("\n");

        auto ms = [](auto a, auto b)
        {
            return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
        };
        fprintf(stderr, "timing: load %lld ms, forward %lld ms\n", (long long)ms(t0, t1),
                (long long)ms(t1, t2));
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
