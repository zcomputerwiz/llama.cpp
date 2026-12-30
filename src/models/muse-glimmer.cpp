#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

// Check the complete payload before allocating any weight matrices.
static bool adapter_payload_matches(FILE * f, size_t bytes, const char * path) {
    const long start = std::ftell(f);
    if (start < 0 || std::fseek(f, 0, SEEK_END) != 0) {
        return false;
    }
    const long end = std::ftell(f);
    if (end < start || (size_t) (end - start) != bytes || std::fseek(f, start, SEEK_SET) != 0) {
        LLAMA_LOG_WARN("%s: invalid adapter payload size in %s\n", __func__, path);
        return false;
    }
    return true;
}

struct mkvs_adapter {
    bool    attempted = false;
    bool    loaded    = false;
    int32_t version   = 0;
    int32_t cut_layer = 0;
    int32_t n_layers  = 0;
    int32_t n_embd    = 0;
    int32_t n_kv      = 0;
    int32_t hidden    = 0;

    std::vector<int32_t> full_layers;
    std::vector<float>   fc1_w_host;
    std::vector<float>   fc1_b_host;
    std::vector<float>   wk_host;
    std::vector<float>   wv_host;
    std::vector<float>   fc2_wk_host;
    std::vector<float>   fc2_bk_host;
    std::vector<float>   fc2_wv_host;
    std::vector<float>   fc2_bv_host;

    struct dev_cache {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * fc1_w = nullptr;
        ggml_tensor * fc1_b = nullptr;
        std::vector<ggml_tensor *> wk;
        std::vector<ggml_tensor *> wv;
        std::vector<ggml_tensor *> fc2_wk;
        std::vector<ggml_tensor *> fc2_bk;
        std::vector<ggml_tensor *> fc2_wv;
        std::vector<ggml_tensor *> fc2_bv;
    };
    std::unique_ptr<dev_cache> device;
    std::mutex mtx;

    void load_host_once(const llama_hparams & hp) {
        std::lock_guard<std::mutex> lock(mtx);
        if (attempted) {
            return;
        }
        attempted = true;
        const char * path = std::getenv("LLAMA_MUSE_KV_SKIP_ADAPTER");
        if (!path || !path[0]) {
            return;
        }
        std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"), &std::fclose);
        FILE * f = file.get();
        if (!f) {
            LLAMA_LOG_WARN("%s: failed to open adapter %s\n", __func__, path);
            return;
        }
        char magic[4] = {};
        int32_t hdr[5] = {};
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "MKVS", 4) != 0 ||
            std::fread(hdr, sizeof(int32_t), 5, f) != 5 || (hdr[0] != 1 && hdr[0] != 2)) {
            LLAMA_LOG_WARN("%s: invalid adapter header %s\n", __func__, path);
            return;
        }
        version   = hdr[0];
        cut_layer = hdr[1];
        n_layers  = hdr[2];
        n_embd    = hdr[3];
        n_kv      = hdr[4];
        if (n_layers != (int32_t) hp.n_layer() || cut_layer <= 0 || cut_layer >= n_layers ||
                n_embd != (int32_t) hp.n_embd || n_kv != (int32_t) hp.n_embd_k_gqa()) {
            LLAMA_LOG_WARN("%s: incompatible MKVS dimensions %s\n", __func__, path);
            return;
        }
        const int32_t n_upper = n_layers - cut_layer;
        const size_t mat_elems = (size_t) n_embd * n_kv;
        if (version == 1) {
            if (!adapter_payload_matches(f, 2*n_upper*mat_elems*sizeof(float), path)) {
                return;
            }
            wk_host.resize((size_t) n_upper * mat_elems);
            wv_host.resize((size_t) n_upper * mat_elems);
            for (int32_t l = 0; l < n_upper; ++l) {
                if (std::fread(wk_host.data() + (size_t) l * mat_elems, sizeof(float), mat_elems, f) != mat_elems ||
                    std::fread(wv_host.data() + (size_t) l * mat_elems, sizeof(float), mat_elems, f) != mat_elems) {
                    wk_host.clear();
                    wv_host.clear();
                    LLAMA_LOG_WARN("%s: truncated adapter %s\n", __func__, path);
                    return;
                }
            }
        } else {
            int32_t ext[2] = {};
            if (std::fread(ext, sizeof(int32_t), 2, f) != 2 || ext[0] <= 0 || ext[0] > 2*n_embd || ext[1] <= 0 || ext[1] > n_upper) {
                LLAMA_LOG_WARN("%s: invalid MKVS v2 header %s\n", __func__, path);
                return;
            }
            hidden = ext[0];
            const int32_t n_full = ext[1];
            full_layers.resize(n_full);
            std::vector<bool> present(n_layers);
            bool valid = std::fread(full_layers.data(), sizeof(int32_t), n_full, f) == (size_t) n_full;
            for (int32_t il : full_layers) {
                if (il < cut_layer || il >= n_layers || present[il]) {
                    valid = false;
                    break;
                }
                present[il] = true;
            }
            for (int32_t il = cut_layer; il < n_layers; ++il) {
                if (!hp.is_swa(il) && !present[il]) {
                    valid = false;
                }
            }
            if (!valid) {
                LLAMA_LOG_WARN("%s: duplicate, missing or invalid MKVS layer in %s\n", __func__, path);
                return;
            }
            const size_t fc1_elems = (size_t) n_embd * hidden;
            const size_t fc2_elems = (size_t) hidden * n_kv;
            const size_t elements = fc1_elems + hidden + 2*n_full*(mat_elems + fc2_elems + n_kv);
            if (!adapter_payload_matches(f, elements*sizeof(float), path)) {
                return;
            }
            fc1_w_host.resize(fc1_elems);
            fc1_b_host.resize(hidden);
            wk_host.resize((size_t) n_full * mat_elems);
            wv_host.resize((size_t) n_full * mat_elems);
            fc2_wk_host.resize((size_t) n_full * fc2_elems);
            fc2_bk_host.resize((size_t) n_full * n_kv);
            fc2_wv_host.resize((size_t) n_full * fc2_elems);
            fc2_bv_host.resize((size_t) n_full * n_kv);
            bool ok = std::fread(fc1_w_host.data(), sizeof(float), fc1_elems, f) == fc1_elems &&
                      std::fread(fc1_b_host.data(), sizeof(float), hidden, f) == (size_t) hidden;
            for (int32_t j = 0; ok && j < n_full; ++j) {
                ok = std::fread(wk_host.data() + (size_t) j * mat_elems, sizeof(float), mat_elems, f) == mat_elems &&
                     std::fread(wv_host.data() + (size_t) j * mat_elems, sizeof(float), mat_elems, f) == mat_elems &&
                     std::fread(fc2_wk_host.data() + (size_t) j * fc2_elems, sizeof(float), fc2_elems, f) == fc2_elems &&
                     std::fread(fc2_bk_host.data() + (size_t) j * n_kv, sizeof(float), n_kv, f) == (size_t) n_kv &&
                     std::fread(fc2_wv_host.data() + (size_t) j * fc2_elems, sizeof(float), fc2_elems, f) == fc2_elems &&
                     std::fread(fc2_bv_host.data() + (size_t) j * n_kv, sizeof(float), n_kv, f) == (size_t) n_kv;
            }
            if (!ok) {
                LLAMA_LOG_WARN("%s: truncated MKVS v2 adapter %s\n", __func__, path);
                return;
            }
        }
        loaded = true;
        LLAMA_LOG_INFO("%s: loaded MKVS v%d adapter %s (cut=%d, n_layers=%d, n_embd=%d, n_kv=%d, hidden=%d)\n",
                __func__, version, path, cut_layer, n_layers, n_embd, n_kv, hidden);
    }

    dev_cache * get_for_device(ggml_backend_dev_t dev) {
        if (!dev) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mtx);
        if (device) {
            return device.get();
        }
        dev_cache dc;
        const int32_t n_upper = n_layers - cut_layer;
        const int32_t n_t = version == 1 ? (2 * n_upper + 4) : (6 * (int32_t) full_layers.size() + 6);
        struct ggml_init_params p = {
            /*.mem_size   =*/ (size_t) n_t * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        dc.ctx.reset(ggml_init(p));
        if (!dc.ctx) {
            return nullptr;
        }
        dc.wk.resize(n_layers, nullptr);
        dc.wv.resize(n_layers, nullptr);
        if (version == 1) {
            for (int32_t il = cut_layer; il < n_layers; ++il) {
                dc.wk[il] = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, n_kv);
                dc.wv[il] = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, n_kv);
            }
        } else {
            dc.fc2_wk.resize(n_layers, nullptr);
            dc.fc2_bk.resize(n_layers, nullptr);
            dc.fc2_wv.resize(n_layers, nullptr);
            dc.fc2_bv.resize(n_layers, nullptr);
            dc.fc1_w = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, hidden);
            dc.fc1_b = ggml_new_tensor_1d(dc.ctx.get(), GGML_TYPE_F32, hidden);
            for (int32_t il : full_layers) {
                dc.wk[il]     = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, n_kv);
                dc.wv[il]     = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, n_kv);
                dc.fc2_wk[il] = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, hidden, n_kv);
                dc.fc2_bk[il] = ggml_new_tensor_1d(dc.ctx.get(), GGML_TYPE_F32, n_kv);
                dc.fc2_wv[il] = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, hidden, n_kv);
                dc.fc2_bv[il] = ggml_new_tensor_1d(dc.ctx.get(), GGML_TYPE_F32, n_kv);
            }
        }
        dc.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(dc.ctx.get(), ggml_backend_dev_buffer_type(dev)));
        if (!dc.buf) {
            LLAMA_LOG_WARN("%s: failed to allocate Muse adapter weights, using full depth\n", __func__);
            return nullptr;
        }
        ggml_backend_buffer_set_usage(dc.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto set_f32_as_f16 = [](ggml_tensor * t, const float * src, size_t n) {
            std::vector<ggml_fp16_t> tmp(n);
            ggml_fp32_to_fp16_row(src, tmp.data(), (int64_t) n);
            ggml_backend_tensor_set(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        };
        const size_t mat_elems = (size_t) n_embd * n_kv;
        if (version == 1) {
            for (int32_t il = cut_layer; il < n_layers; ++il) {
                const int32_t l = il - cut_layer;
                set_f32_as_f16(dc.wk[il], wk_host.data() + (size_t) l * mat_elems, mat_elems);
                set_f32_as_f16(dc.wv[il], wv_host.data() + (size_t) l * mat_elems, mat_elems);
            }
        } else {
            const size_t fc1_elems = (size_t) n_embd * hidden;
            const size_t fc2_elems = (size_t) hidden * n_kv;
            set_f32_as_f16(dc.fc1_w, fc1_w_host.data(), fc1_elems);
            ggml_backend_tensor_set(dc.fc1_b, fc1_b_host.data(), 0, (size_t) hidden * sizeof(float));
            for (size_t j = 0; j < full_layers.size(); ++j) {
                const int32_t il = full_layers[j];
                set_f32_as_f16(dc.wk[il],     wk_host.data() + j * mat_elems,     mat_elems);
                set_f32_as_f16(dc.wv[il],     wv_host.data() + j * mat_elems,     mat_elems);
                set_f32_as_f16(dc.fc2_wk[il], fc2_wk_host.data() + j * fc2_elems, fc2_elems);
                ggml_backend_tensor_set(dc.fc2_bk[il], fc2_bk_host.data() + j * n_kv,      0, (size_t) n_kv * sizeof(float));
                set_f32_as_f16(dc.fc2_wv[il], fc2_wv_host.data() + j * fc2_elems, fc2_elems);
                ggml_backend_tensor_set(dc.fc2_bv[il], fc2_bv_host.data() + j * n_kv,      0, (size_t) n_kv * sizeof(float));
            }
        }
        device = std::make_unique<dev_cache>(std::move(dc));
        return device.get();
    }
};

struct dfpf_adapter {
    bool    attempted = false;
    bool    loaded    = false;
    int32_t version   = 0;
    int32_t cut_layer = 0;
    int32_t n_embd    = 0;
    int32_t hidden    = 0;
    std::vector<int32_t>  target_layers;
    std::vector<std::vector<uint16_t>> w_bf16_host;
    std::vector<uint16_t> fc1_w_host;
    std::vector<float>    fc1_b_host;
    std::vector<uint16_t> fc2_w_host;
    std::vector<float>    fc2_b_host;

    struct dev_cache {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        std::vector<ggml_tensor *> w; // indexed by layer id
        ggml_tensor * fc1_w = nullptr;
        ggml_tensor * fc1_b = nullptr;
        ggml_tensor * fc2_w = nullptr;
        ggml_tensor * fc2_b = nullptr;
    };
    std::unique_ptr<dev_cache> device;
    std::mutex mtx;

    void load_host_once(const llama_hparams & hp) {
        std::lock_guard<std::mutex> lock(mtx);
        if (attempted) {
            return;
        }
        attempted = true;
        const char * path = std::getenv("LLAMA_MUSE_DFLASH_PRED");
        if (!path || !path[0]) {
            return;
        }
        std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"), &std::fclose);
        FILE * f = file.get();
        if (!f) {
            LLAMA_LOG_WARN("%s: failed to open DFPF %s\n", __func__, path);
            return;
        }
        char magic[4] = {};
        int32_t hdr[4] = {};
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "DFPF", 4) != 0 ||
            std::fread(hdr, sizeof(int32_t), 4, f) != 4 || (hdr[0] != 1 && hdr[0] != 2)) {
            LLAMA_LOG_WARN("%s: invalid DFPF header %s\n", __func__, path);
            return;
        }
        version   = hdr[0];
        cut_layer = hdr[1];
        n_embd    = hdr[2];
        if (n_embd != (int32_t) hp.n_embd || cut_layer <= 0 || cut_layer >= (int32_t) hp.n_layer()) {
            return;
        }
        const size_t mat_elems = (size_t) n_embd * n_embd;
        if (version == 1) {
            const int32_t n_ent = hdr[3];
            if (n_ent <= 0 || n_ent > (int32_t) hp.n_layer() - cut_layer ||
                    !adapter_payload_matches(f, n_ent*(sizeof(int32_t) + mat_elems*sizeof(uint16_t)), path)) {
                return;
            }
            std::vector<bool> present(hp.n_layer());
            target_layers.resize(n_ent);
            w_bf16_host.resize(n_ent);
            for (int32_t i = 0; i < n_ent; ++i) {
                if (std::fread(&target_layers[i], sizeof(int32_t), 1, f) != 1 ||
                        target_layers[i] < cut_layer || target_layers[i] >= (int32_t) hp.n_layer() || present[target_layers[i]]) {
                    return;
                }
                present[target_layers[i]] = true;
                w_bf16_host[i].resize(mat_elems);
                if (std::fread(w_bf16_host[i].data(), sizeof(uint16_t), mat_elems, f) != mat_elems) {
                    w_bf16_host.clear();
                    return;
                }
            }
        } else {
            hidden = hdr[3];
            int32_t ext[2] = {};
            if (std::fread(ext, sizeof(int32_t), 2, f) != 2 || hidden <= 0 || hidden > 2*n_embd ||
                    ext[0] != 1 || ext[1] < cut_layer || ext[1] >= (int32_t) hp.n_layer()) {
                LLAMA_LOG_WARN("%s: invalid DFPF v2 header %s\n", __func__, path);
                return;
            }
            target_layers = { ext[1] };
            const size_t fc_elems = (size_t) n_embd * hidden;
            const size_t bytes = (mat_elems + 2*fc_elems)*sizeof(uint16_t) + (hidden + n_embd)*sizeof(float);
            if (!adapter_payload_matches(f, bytes, path)) {
                return;
            }
            w_bf16_host.resize(1);
            w_bf16_host[0].resize(mat_elems);
            fc1_w_host.resize(fc_elems);
            fc1_b_host.resize(hidden);
            fc2_w_host.resize(fc_elems);
            fc2_b_host.resize(n_embd);
            bool ok = std::fread(w_bf16_host[0].data(), sizeof(uint16_t), mat_elems, f) == mat_elems &&
                      std::fread(fc1_w_host.data(), sizeof(uint16_t), fc_elems, f) == fc_elems &&
                      std::fread(fc1_b_host.data(), sizeof(float), hidden, f) == (size_t) hidden &&
                      std::fread(fc2_w_host.data(), sizeof(uint16_t), fc_elems, f) == fc_elems &&
                      std::fread(fc2_b_host.data(), sizeof(float), n_embd, f) == (size_t) n_embd;
            if (!ok) {
                LLAMA_LOG_WARN("%s: truncated DFPF v2 %s\n", __func__, path);
                return;
            }
        }
        loaded = true;
        LLAMA_LOG_INFO("%s: loaded DFPF v%d %s (cut=%d, n_embd=%d, hidden=%d, n_targets=%zu)\n",
                __func__, version, path, cut_layer, n_embd, hidden, target_layers.size());
    }

    dev_cache * get_for_device(ggml_backend_dev_t dev, int32_t n_layers) {
        if (!dev) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mtx);
        if (device) {
            return device.get();
        }
        dev_cache dc;
        const size_t n_ent = target_layers.size();
        struct ggml_init_params p = {
            /*.mem_size   =*/ (n_ent + (version == 2 ? 8 : 4)) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        dc.ctx.reset(ggml_init(p));
        if (!dc.ctx) {
            return nullptr;
        }
        dc.w.resize(n_layers, nullptr);
        for (size_t i = 0; i < n_ent; ++i) {
            dc.w[target_layers[i]] = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, n_embd);
        }
        if (version == 2) {
            dc.fc1_w = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, n_embd, hidden);
            dc.fc1_b = ggml_new_tensor_1d(dc.ctx.get(), GGML_TYPE_F32, hidden);
            dc.fc2_w = ggml_new_tensor_2d(dc.ctx.get(), GGML_TYPE_F16, hidden, n_embd);
            dc.fc2_b = ggml_new_tensor_1d(dc.ctx.get(), GGML_TYPE_F32, n_embd);
        }
        dc.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(dc.ctx.get(), ggml_backend_dev_buffer_type(dev)));
        if (!dc.buf) {
            LLAMA_LOG_WARN("%s: failed to allocate Muse adapter weights, using full depth\n", __func__);
            return nullptr;
        }
        ggml_backend_buffer_set_usage(dc.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto set_bf16_as_f16 = [](ggml_tensor * t, const uint16_t * src, size_t n) {
            std::vector<ggml_fp16_t> tmp(n);
            for (size_t k = 0; k < n; ++k) {
                uint32_t bits = (uint32_t) src[k] << 16;
                float fv = 0.0f;
                std::memcpy(&fv, &bits, 4);
                tmp[k] = ggml_fp32_to_fp16(fv);
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        };
        const size_t mat_elems = (size_t) n_embd * n_embd;
        for (size_t i = 0; i < n_ent; ++i) {
            set_bf16_as_f16(dc.w[target_layers[i]], w_bf16_host[i].data(), mat_elems);
        }
        if (version == 2) {
            const size_t fc_elems = (size_t) n_embd * hidden;
            set_bf16_as_f16(dc.fc1_w, fc1_w_host.data(), fc_elems);
            ggml_backend_tensor_set(dc.fc1_b, fc1_b_host.data(), 0, (size_t) hidden * sizeof(float));
            set_bf16_as_f16(dc.fc2_w, fc2_w_host.data(), fc_elems);
            ggml_backend_tensor_set(dc.fc2_b, fc2_b_host.data(), 0, (size_t) n_embd * sizeof(float));
        }
        device = std::make_unique<dev_cache>(std::move(dc));
        return device.get();
    }
};

static bool mkvs_full_only() {
    const char * s = std::getenv("LLAMA_MUSE_KV_SKIP_FULL_ONLY");
    return !s || std::atoi(s) != 0;
}

} // namespace

struct llama_model_muse_glimmer::adapters {
    mkvs_adapter mkvs;
    dfpf_adapter dfpf;
};

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    prefill_adapters = std::make_shared<adapters>();
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    // with a tensor split the sigmoid of the gate stays behind the attention, where CUDA fuses it
    const bool tensor_split = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;

    auto & adapters = *static_cast<const llama_model_muse_glimmer &>(model).prefill_adapters;
    auto & mkvs = adapters.mkvs;
    auto & dfpf = adapters.dfpf;
    mkvs_adapter::dev_cache * mkvs_dev = nullptr;
    dfpf_adapter::dev_cache * dfpf_dev = nullptr;
    if (ubatch.mkvs_prefix && n_tokens >= 64 && n_outputs == 0 && model.devices.size() == 1 && ubatch.n_seqs_unq == 1) {
        mkvs.load_host_once(hparams);
        if (mkvs.loaded) {
            bool ready = true;
            const auto & requested = cparams.embeddings_layer_inp;
            if (!ubatch.discard_layer_inputs) {
                for (int il = mkvs.cut_layer + 1; il < n_layer && il < (int) requested.size(); ++il) {
                    if (!requested[il]) {
                        continue;
                    }
                    if (!dfpf_dev) {
                        dfpf.load_host_once(hparams);
                        if (dfpf.loaded && dfpf.cut_layer == mkvs.cut_layer) {
                            dfpf_dev = dfpf.get_for_device(model.devices[0].dev, n_layer);
                        }
                    }
                    if (!dfpf_dev || !dfpf_dev->w[il]) {
                        ready = false;
                        break;
                    }
                }
            }
            if (ready) {
                mkvs_dev = mkvs.get_for_device(model.devices[0].dev);
            }
        }
    }
    const int skip_cut = mkvs_dev ? mkvs.cut_layer : n_layer;

    ggml_tensor * inp_out_ids = mkvs_dev ? nullptr : build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        if (il == skip_cut && mkvs_dev) {
            res->t_layer_inp[il] = inpL;

            // project h_cut into upper-layer KV caches and skip remaining blocks
            ggml_tensor * h_cut = ggml_rms_norm(ctx0, inpL, 1e-6f);
            ggml_tensor * h_mlp = nullptr;
            if (mkvs_dev->fc1_w) {
                h_mlp = ggml_mul_mat(ctx0, mkvs_dev->fc1_w, h_cut);
                h_mlp = ggml_add(ctx0, h_mlp, mkvs_dev->fc1_b);
                h_mlp = ggml_silu(ctx0, h_mlp);
            }
            const bool full_only = mkvs_full_only();
            ggml_tensor * empty_swa = nullptr;
            for (int jl = skip_cut; jl < n_layer; ++jl) {
                const bool is_swa = hparams.is_swa(jl);
                if (is_swa && (full_only || !mkvs_dev->wk[jl])) {
                    // Checkpoints and reused cells must never retain another request's data.
                    if (!empty_swa) {
                        empty_swa = ggml_fill(ctx0, ggml_view_3d(ctx0, h_cut, n_embd_head, n_head_kv, n_tokens,
                                n_embd_head*sizeof(float), n_embd_head*n_head_kv*sizeof(float), 0), 0.0f);
                    }
                    res->mkvs_cut = skip_cut;
                    const auto * swa = inp_attn->mctx->get_swa();
                    ggml_build_forward_expand(gf, swa->cpy_k(ctx0, empty_swa, inp_attn->get_k_idxs_swa(), jl));
                    ggml_build_forward_expand(gf, swa->cpy_v(ctx0, empty_swa, inp_attn->get_v_idxs_swa(), jl));
                    continue;
                }
                ggml_tensor * Kcur = ggml_mul_mat(ctx0, mkvs_dev->wk[jl], h_cut);
                ggml_tensor * Vcur = ggml_mul_mat(ctx0, mkvs_dev->wv[jl], h_cut);
                if (h_mlp && mkvs_dev->fc2_wk[jl]) {
                    ggml_tensor * dk = ggml_add(ctx0, ggml_mul_mat(ctx0, mkvs_dev->fc2_wk[jl], h_mlp), mkvs_dev->fc2_bk[jl]);
                    ggml_tensor * dv = ggml_add(ctx0, ggml_mul_mat(ctx0, mkvs_dev->fc2_wv[jl], h_mlp), mkvs_dev->fc2_bv[jl]);
                    Kcur = ggml_add(ctx0, Kcur, dk);
                    Vcur = ggml_add(ctx0, Vcur, dv);
                }
                Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
                Kcur = build_norm(Kcur, model.layers[jl].attn_k_norm, NULL, LLM_NORM_RMS, jl);
                Kcur = build_rope(Kcur, inp_pos, jl);
                auto * k_rot = is_swa ? inp_attn->self_k_rot_swa[jl] : inp_attn->self_k_rot[jl];
                auto * v_rot = is_swa ? inp_attn->self_v_rot_swa[jl] : inp_attn->self_v_rot[jl];
                if (k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
                }
                if (v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
                }
                const auto * kv = is_swa ? inp_attn->mctx->get_swa() : inp_attn->mctx->get_base();
                ggml_tensor * k_idxs = is_swa ? inp_attn->get_k_idxs_swa() : inp_attn->get_k_idxs();
                ggml_tensor * v_idxs = is_swa ? inp_attn->get_v_idxs_swa() : inp_attn->get_v_idxs();
                ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, jl));
                ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, jl));
            }

            // Only predict requested features that the drafter can still attend to.
            if (dfpf_dev) {
                for (int32_t tl : dfpf.target_layers) {
                    if (tl > skip_cut && tl < (int) cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[tl]) {
                        ggml_tensor * pred = ggml_mul_mat(ctx0, dfpf_dev->w[tl], inpL);
                        if (dfpf_dev->fc1_w) {
                            ggml_tensor * h = ggml_silu(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, dfpf_dev->fc1_w, inpL), dfpf_dev->fc1_b));
                            pred = ggml_add(ctx0, pred, ggml_add(ctx0, ggml_mul_mat(ctx0, dfpf_dev->fc2_w, h), dfpf_dev->fc2_b));
                        }
                        res->t_layer_inp[tl] = pred;
                        if (!cparams.embeddings_layer_inp_dev) {
                            ggml_build_forward_expand(gf, pred);
                        }
                    }
                }
            }
            res->t_embd = nullptr;
            res->t_logits = nullptr;
            return;
        }

        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // Small batches: keep the projections of attn_inp together, CUDA can compute them in one launch.
            // The last layer computes the gate only for the output rows.
            ggml_tensor * gate = nullptr;
            if (tensor_split && n_tokens <= 16 && !(il == n_layer - 1 && inp_out_ids)) {
                gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, Vcur);
                ggml_build_forward_expand(gf, gate);
            }

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            // keep each Q/K norm immediately before its RoPE so CUDA can fuse rms_norm+rope
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            if (!tensor_split) {
                // the gate runs together with the Q, K and V projections
                gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
                cb(gate, "attn_gate_proj", il);

                gate = ggml_sigmoid(ctx0, gate);
                cb(gate, "attn_gate_sig", il);
                ggml_build_forward_expand(gf, gate);
            }

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                if (gate) {
                    gate     = ggml_get_rows(ctx0, gate,     inp_out_ids);
                } else {
                    attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                }
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            if (!gate) {
                gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            }
            if (tensor_split) {
                cb(gate, "attn_gate_proj", il);
                gate = ggml_sigmoid(ctx0, gate);
                cb(gate, "attn_gate_sig", il);
            }
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = build_lora_mm(model.output, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
