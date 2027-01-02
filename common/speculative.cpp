#include "speculative.h"
#include "../src/llama-ext.h"

#include "common.h"
#include "ggml-dflash-tree-mlp.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <unordered_map>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature and truncation thresholds: rejection
// weighs q against p, so aligned filtering avoids guaranteed-reject tail draws.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        int32_t top_k,
        float top_p,
        float min_p,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    const int32_t eff_top_k = top_k > 0 ? std::min(top_k, 10) : 10;
    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.top_k == eff_top_k && cur.top_p == top_p && cur.min_p == min_p && cur.seed == seed) {
        return;
    }

    cur.temp  = temp;
    cur.top_k = eff_top_k;
    cur.top_p = top_p;
    cur.min_p = min_p;
    cur.seed  = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = cur.top_k;
    sparams.top_p    = cur.top_p;
    sparams.min_p    = cur.min_p;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
    if (cur.top_p < 1.0f) {
        sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TOP_P);
    }
    if (cur.min_p > 0.0f) {
        sparams.samplers.push_back(COMMON_SAMPLER_TYPE_MIN_P);
    }
    sparams.samplers.push_back(COMMON_SAMPLER_TYPE_TEMPERATURE);

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

// Sliding token-count window matching llama_sampler_penalties for probabilistic draft alignment.
struct spec_penalty_window {
    bool  enabled = false;
    int32_t last_n  = 0;
    float repeat  = 1.0f;
    float freq    = 0.0f;
    float present = 0.0f;
    std::vector<llama_token> ring;
    size_t head = 0;
    size_t sz   = 0;
    std::vector<llama_token> ht_keys;
    std::vector<int32_t>     ht_vals;
    size_t ht_mask = 0;

    static bool is_enabled(const common_speculative_draft_params & dp) {
        return dp.penalty_last_n > 0 &&
            (dp.penalty_repeat != 1.0f || dp.penalty_freq != 0.0f || dp.penalty_present != 0.0f);
    }

    int32_t find_count(llama_token tok) const {
        if (tok == LLAMA_TOKEN_NULL || ht_keys.empty()) {
            return 0;
        }
        size_t slot = ((uint32_t) tok * 2654435761u) & ht_mask;
        while (true) {
            const llama_token k = ht_keys[slot];
            if (k == tok) {
                return ht_vals[slot];
            }
            if (k == LLAMA_TOKEN_NULL) {
                return 0;
            }
            slot = (slot + 1) & ht_mask;
        }
    }

    void add_count(llama_token tok, int32_t delta) {
        if (tok == LLAMA_TOKEN_NULL || ht_keys.empty()) {
            return;
        }
        size_t slot = ((uint32_t) tok * 2654435761u) & ht_mask;
        while (ht_keys[slot] != LLAMA_TOKEN_NULL && ht_keys[slot] != tok) {
            slot = (slot + 1) & ht_mask;
        }
        if (ht_keys[slot] == LLAMA_TOKEN_NULL) {
            ht_keys[slot] = tok;
            ht_vals[slot] = delta;
        } else {
            ht_vals[slot] += delta;
        }
    }

    void init(const common_speculative_draft_params & dp) {
        enabled = is_enabled(dp);
        head = 0;
        sz   = 0;
        if (!enabled) {
            return;
        }
        last_n  = dp.penalty_last_n;
        repeat  = dp.penalty_repeat;
        freq    = dp.penalty_freq;
        present = dp.penalty_present;
        ring.assign((size_t) last_n, LLAMA_TOKEN_NULL);

        size_t cap = 16;
        const size_t min_cap = (size_t) last_n * 2 + 1;
        while (cap < min_cap) {
            cap <<= 1;
        }
        ht_keys.assign(cap, LLAMA_TOKEN_NULL);
        ht_vals.assign(cap, 0);
        ht_mask = cap - 1;

        const size_t n_prompt = dp.prompt ? dp.prompt->size() : 0;
        const size_t n_res    = dp.result ? dp.result->size() : 0;
        const size_t n_extra  = (dp.id_last != LLAMA_TOKEN_NULL ? 1 : 0) + n_res;
        const size_t n_take_p = n_extra < (size_t) last_n ? std::min(n_prompt, (size_t) last_n - n_extra) : 0;

        for (size_t i = n_prompt - n_take_p; i < n_prompt; ++i) {
            push((*dp.prompt)[i]);
        }
        if (dp.id_last != LLAMA_TOKEN_NULL) {
            push(dp.id_last);
        }
        for (size_t i = n_res > (size_t) last_n ? n_res - (size_t) last_n : 0; i < n_res; ++i) {
            push((*dp.result)[i]);
        }
    }

    void push(llama_token tok) {
        if (!enabled || tok == LLAMA_TOKEN_NULL) {
            return;
        }
        add_count(tok, 1);
        if (sz >= (size_t) last_n) {
            add_count(ring[head], -1);
        } else {
            sz++;
        }
        ring[head] = tok;
        head = (head + 1) % (size_t) last_n;
    }

    float adjust(llama_token tok, float logit) const {
        if (!enabled) {
            return logit;
        }
        const int32_t cnt = find_count(tok);
        if (cnt <= 0) {
            return logit;
        }
        if (repeat != 1.0f) {
            logit = logit <= 0.0f ? logit * repeat : logit / repeat;
        }
        return logit - (float) cnt * freq - present;
    }
};

// Filter and sample over small candidate scores (used by both DFlash2 and penalty-aligned MTP).
static int32_t spec_sample_candidates(
        const llama_token * ids,
        const float       * scores,
        int32_t             n_cand,
        const spec_penalty_window & win,
        const common_speculative_draft_params & dp,
        float               p_min,
        bool                sample,
        std::mt19937      & rng,
        std::vector<float>   & probs,
        std::vector<int32_t> & sorted_idx,
        std::vector<llama_token_data> * out_q) {
    probs.resize(n_cand);
    int32_t best_idx = 0;
    for (int32_t k = 0; k < n_cand; ++k) {
        probs[k] = win.adjust(ids[k], scores[k]);
        if (probs[k] > probs[best_idx]) {
            best_idx = k;
        }
    }

    if (p_min <= 0.0f && !sample) {
        return best_idx;
    }

    const float temp = sample ? std::max(dp.temp, 1e-6f) : 1.0f;

    sorted_idx.resize(n_cand);
    for (int32_t k = 0; k < n_cand; ++k) {
        sorted_idx[k] = k;
    }

    // shrink active set to dp.top_k before softmax/top_p/id-sort when n_cand exceeds target top_k
    if (sample && dp.top_k > 0 && dp.top_k < n_cand) {
        std::partial_sort(sorted_idx.begin(), sorted_idx.begin() + dp.top_k, sorted_idx.end(),
                [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
        sorted_idx.resize(dp.top_k);
        best_idx = sorted_idx[0];
    }

    const float max_s = probs[best_idx];
    float sum = 0.0f;
    for (const int32_t k : sorted_idx) {
        probs[k] -= max_s;
        sum += std::exp(probs[k] / temp);
    }
    if (1.0f / sum < p_min) {
        return -1;
    }

    if (!sample) {
        return best_idx;
    }

    // the target never keeps a token outside its top-p and min-p, so to draft one only costs acceptance
    // both come before the temperature, as in the default sampler chain
    if (dp.top_p < 1.0f) {
        std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int32_t a, int32_t b) {
            if (probs[a] != probs[b]) {
                return probs[a] > probs[b];
            }
            return ids[a] < ids[b];
        });
        float rest = 0.0f;
        for (const int32_t k : sorted_idx) {
            rest += std::exp(probs[k]);
        }
        const float cut = (1.0f - dp.top_p) * rest;
        for (const int32_t k : sorted_idx) {
            const float p = std::exp(probs[k]);
            if (k != best_idx && rest <= cut) {
                probs[k] = -INFINITY;
            }
            rest -= p;
        }
    }
    if (dp.min_p > 0.0f) {
        const float s_cut = std::log(dp.min_p);
        for (const int32_t k : sorted_idx) {
            if (k != best_idx && probs[k] < s_cut) {
                probs[k] = -INFINITY;
            }
        }
    }

    sum = 0.0f;
    for (const int32_t k : sorted_idx) {
        probs[k] = std::exp(probs[k] / temp);
        sum += probs[k];
    }
    for (const int32_t k : sorted_idx) {
        probs[k] /= sum;
    }

    // walk candidates by token id so a seed's draft stays independent of unordered top-k order
    std::sort(sorted_idx.begin(), sorted_idx.end(), [ids](int32_t a, int32_t b) { return ids[a] < ids[b]; });

    int32_t picked = best_idx;
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const int32_t k : sorted_idx) {
        if (probs[k] <= 0.0f) {
            continue;
        }
        u -= probs[k];
        if (u < 0.0) {
            picked = k;
            break;
        }
    }

    if (out_q) {
        out_q->clear();
        out_q->reserve(sorted_idx.size());
        for (const int32_t k : sorted_idx) {
            if (probs[k] > 0.0f) {
                out_q->push_back({ ids[k], win.adjust(ids[k], scores[k]), probs[k] });
            }
        }
    }

    return picked;
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"draft-solospec", COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void record_verify_logits(llama_seq_id /*seq_id*/, const int32_t * /*i_batch*/, int32_t /*n_batch*/, uint16_t /*n_accepted*/) {}

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore/reset per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
    virtual void reset_state(llama_seq_id /*seq_id*/) {}

    virtual bool manages_draft_kv() const { return false; }
    virtual void flush(llama_seq_id /*seq_id*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                if (same_width && t.source) {
                    batch.add_embd(*t.source, t.source_row, n_embd, t.pos.data(), t.seq_id, output);
                    continue;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.top_k, dp.top_p, dp.min_p, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }

    void reset_state(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        pending_pos_last[seq_id] = -1;
        std::fill(pending_g_last[seq_id].begin(), pending_g_last[seq_id].end(), 0.0f);
        verify_pos_first[seq_id] = -1;
        verify_g_rows[seq_id]    = 0;
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;
    bool muse_tree = false; // verify a draft tree, set for Muse targets only

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        {
            const char * value = std::getenv("LLAMA_MUSE_DRAFT_TREE");
            char arch[32] = {};
            llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch));
            muse_tree = value && std::atoi(value) != 0 && std::strcmp(arch, "muse-glimmer") == 0;
        }

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            // drafts that also have layers without a window (e.g. for Qwen4) need the features of the whole prompt
            const bool is_swa_bounded = n_swa_dft > 1 &&
                llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft);
            if (is_swa_bounded) {
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
            }
        }

        // Older drafts use the variant's default. Explicit taps apply to all loop passes.
        auto tap_variant = llama_model_dflash_variant(model_dft);
        char tap[32] = {};
        if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0) {
            if (std::strcmp(tap, "layer_input") == 0) {
                tap_variant = LLAMA_DFLASH_VARIANT_NONE;
            } else if (std::strcmp(tap, "attn_input") == 0) {
                char arch[32] = {};
                llama_model_meta_val_str(llama_get_model(ctx_tgt), "general.architecture", arch, sizeof(arch));
                if (std::strcmp(arch, "qwen4exp") != 0) {
                    throw std::runtime_error("DFlash: the target does not expose the attention input");
                }
                tap_variant = LLAMA_DFLASH_VARIANT_DFLASH2;
            } else {
                throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
            }
        }

        // a block is decoded in one batch
        const int32_t n_draft_max = std::max(1, std::min<int32_t>(opt.n_draft_max, (int32_t) llama_n_batch(ctx_dft) - 1));
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d or the batch size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, (int) llama_n_batch(ctx_dft), n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp_for_draft(ctx_tgt, target_layer_ids[k], tap_variant);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process_tree(llama_seq_id seq_id, const int32_t * rows, const llama_pos * pos, int32_t n_rows) {
        if (n_rows <= 0) {
            return true;
        }
        if (!use_dev_features) {
            return false;
        }
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);
            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p = pos[offset + i];
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd_row(rows[offset + i], pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }
            store_context_features(seq_id, n_chunk);
        }
        return true;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
                // the caller can skip whole chunks, so there can be a gap without an offset
                const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (p_last >= 0 && p_first != p_last + 1) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        // the markov context head returns its draft tokens in h_nextn, so its block logits are not sampled
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !has_markov_context);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            } else if (has_markov_context) {
                // greedy drafts: the tokens the graph drew (argmax), read from h_nextn
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    result.push_back((llama_token) draws[(size_t) (beg + i) * n_embd_dec]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;
    std::vector<float>        dflash2_probs;
    std::vector<int32_t>      dflash2_sorted_idx;
    std::vector<llama_token>  dflash2_cand_ids;
    spec_penalty_window       dflash2_pen_win;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });

        if (this->params.n_verify > 0) {
            this->params.n_verify = std::min(this->params.n_verify, this->params.n_max);
            this->params.n_min    = std::min(this->params.n_min,    this->params.n_verify);
            if (this->params.p_long <= 0.0f) {
                this->n_max = this->params.n_verify;
                llama_set_dflash_n_rows(this->params.ctx_dft, this->params.n_verify + 1);
            }
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void reset_state(llama_seq_id seq_id) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            dflash2_seed[seq_id] = -1;
        }
    }

    static bool dflash_gpu_greedy_enabled() {
        static const bool enabled = [] {
            const char * value = std::getenv("LLAMA_DFLASH_GPU_GREEDY");
            return value && std::atoi(value) != 0;
        }();
        return enabled;
    }

    int decode_lattice(int32_t steps, bool sample, llama_token * ids, bool & selected, int32_t * n_selected = nullptr) {
        const bool enabled = dflash_gpu_greedy_enabled();
        selected = false;
        static const bool shadow = [] {
            const char * value = std::getenv("LLAMA_DFLASH_DEVICE_SHADOW");
            return value && std::atoi(value) != 0;
        }();
        if ((enabled || (shadow && steps == 6)) && n_seq == 1 && selector_top_k == 16 && !sample && !has_draft_limits() && params.p_min <= 0.0f && steps > 0 && steps <= 15) {
            const int ret = llama_decode_dflash_greedy_n(params.ctx_dft, batch.get(), steps, ids, selected, n_selected);
            if (selected && !logged_gpu_greedy) {
                SPC_INF("GPU greedy lattice active (%d steps)\n", steps);
                logged_gpu_greedy = true;
            }
            return ret;
        }
        return llama_process(params.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }

    bool logged_gpu_greedy = false;
    uint64_t n_device_updates_early = 0;
    llama_dflash_greedy_pending async_pending = {};
    int32_t async_n_selected = 0;
    bool    async_active     = false;
    bool    async_is_tree    = false;
    bool    async_gpu_tree   = false;
    bool    logged_gpu_tree  = false;
    bool    last_was_ngram   = false;
    float   ngram_ema        = 0.80f;
    uint64_t n_ngram_bypass  = 0;
    uint64_t n_ngram_acc     = 0;
    common_speculative_tree draft_tree = {};

    static bool ngram_bypass_enabled() {
        static const bool enabled = [] {
            const char * value = std::getenv("LLAMA_MUSE_NGRAM_BYPASS");
            return value && std::atoi(value) != 0;
        }();
        return enabled;
    }

    bool try_ngram_bypass(common_speculative_draft_params & dp) {
        last_was_ngram = false;
        if (!dp.prompt || dp.prompt->size() < 4 || params.n_max < 5) {
            return false;
        }
        if (ngram_ema < 0.35f) {
            ngram_ema = std::min(0.80f, ngram_ema + 0.15f);
            return false;
        }
        const auto & hist = *dp.prompt;
        const size_t len = hist.size();
        const llama_token k0 = hist[len - 4];
        const llama_token k1 = hist[len - 3];
        const llama_token k2 = hist[len - 2];
        const llama_token k3 = hist[len - 1];
        const llama_token k4 = dp.id_last;
        // Require at least 5 tokens available to copy after the 5-gram match.
        if (len < 10) {
            return false;
        }
        const size_t max_m = len - 10;
        const size_t min_m = (len > 262144) ? (len - 262144) : 0;
        for (size_t m = max_m + 1; m-- > min_m; ) {
            if (hist[m + 4] == k4 && hist[m + 3] == k3 && hist[m + 2] == k2 && hist[m + 1] == k1 && hist[m] == k0) {
                const size_t copy_beg = m + 5;
                const size_t n_copy = std::min<size_t>((size_t) params.n_max, len - copy_beg);
                if (n_copy < 5) {
                    return false;
                }
                dp.result->clear();
                dp.result->insert(dp.result->end(), hist.begin() + copy_beg, hist.begin() + copy_beg + n_copy);
                conf_rec_valid = false;
                last_was_ngram = true;
                n_ngram_bypass++;
                return true;
            }
        }
        return false;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (last_was_ngram) {
            const float hit = (n_accepted >= 1) ? 1.0f : 0.0f;
            ngram_ema = 0.85f * ngram_ema + 0.15f * hit;
            n_ngram_acc += n_accepted;
            last_was_ngram = false;
        }
        common_speculative_impl_draft_dflash::accept(seq_id, n_accepted, is_other);
    }

    struct conf_record {
        uint32_t magic;
        int32_t  pos0;
        int32_t  n_nodes;
        int32_t  parents[16];
        int32_t  depths[16];
        int32_t  cand_idx[16];
        int32_t  tokens[16];
        int32_t  target_next[16];
        int8_t   node_label[16];
        float    lattice[15 * 272];
    };
    FILE *   conf_rec_file = nullptr;
    bool     conf_rec_init = false;
    bool     conf_rec_valid = false;
    conf_record conf_rec_cur = {};

    FILE * get_conf_rec_file() {
        if (!conf_rec_init) {
            conf_rec_init = true;
            const char * path = std::getenv("LLAMA_DFLASH_RECORD_CONF");
            if (path && path[0] != '\0') {
                conf_rec_file = std::fopen(path, "ab");
                if (conf_rec_file) {
                    LOG_INF("%s: recording DFlash2 confidence data to %s\n", __func__, path);
                } else {
                    LOG_WRN("%s: failed to open LLAMA_DFLASH_RECORD_CONF=%s\n", __func__, path);
                }
            }
        }
        return conf_rec_file;
    }

    void record_tree_result(uint32_t accept_mask, const llama_token * target_next, int32_t n_nodes) {
        if (!conf_rec_valid) {
            return;
        }
        conf_rec_valid = false;
        FILE * f = get_conf_rec_file();
        if (!f || n_nodes != conf_rec_cur.n_nodes) {
            return;
        }
        for (int32_t i = 0; i < 16; ++i) {
            conf_rec_cur.target_next[i] = (i < n_nodes && target_next) ? target_next[i] : -1;
            if (i == 0 || i >= n_nodes) {
                conf_rec_cur.node_label[i] = -1;
            } else {
                const int32_t p = conf_rec_cur.parents[i];
                if (p >= 0 && ((accept_mask >> p) & 1u)) {
                    conf_rec_cur.node_label[i] = ((accept_mask >> i) & 1u) ? 1 : 0;
                } else {
                    conf_rec_cur.node_label[i] = -1;
                }
            }
        }
        std::fwrite(&conf_rec_cur, sizeof(conf_rec_cur), 1, f);
    }

    // the length of the draft depends on the scores, so the host has to walk the lattice
    bool has_draft_limits() const {
        return params.n_verify > 0 || params.p_reach > 0.0f || params.p_long > 0.0f;
    }

    // Models with recurrent state cannot verify a tree, only Muse is tested.
    // The accepted path is copied to the draft context from the device features.
    bool draft_tree_enabled() const {
        return muse_tree && !has_draft_limits() && use_dev_features && n_seq == 1 && params.n_max == 15 && params.p_min <= 0.0f && fits_one_ubatch();
    }

    // the target verifies the block and the draft context decodes it in one ubatch
    bool fits_one_ubatch() const {
        const uint32_t n = params.n_max + 1;
        return llama_n_batch(params.ctx_tgt) >= n && llama_n_ubatch(params.ctx_tgt) >= n &&
               llama_n_batch(params.ctx_dft) >= n && llama_n_ubatch(params.ctx_dft) >= n;
    }

    // Backend penalties count the tokens of the rows before, so they need the final tokens of a linear draft.
    static bool has_penalties(const common_speculative_draft_params & dp) {
        return dp.penalty_last_n != 0 && (dp.penalty_repeat != 1.0f || dp.penalty_freq != 0.0f || dp.penalty_present != 0.0f);
    }

    // a cut tree is not a valid linear draft
    bool use_tree(const common_speculative_draft_params & dp) const {
        return draft_tree_enabled() && !(params.probabilistic && dp.result_q) && (dp.n_max <= 0 || dp.n_max >= params.n_max) &&
               !has_penalties(dp);
    }

    // Best-first probability-maximizing 16-node tree from DFlash2's top-16 x 15 lattice.
    void build_draft_tree_from_lattice(
            const float * lattice,
            int32_t beg,
            int32_t n_block_tokens,
            common_speculative_draft_params & dp) {
        draft_tree.n_nodes = 0;
        const int32_t top_k = selector_top_k;
        const int32_t max_depth = std::min(n_block_tokens - 1, 15);
        if (top_k != 16 || max_depth <= 0) {
            return;
        }

        // Precompute softmax probabilities per (depth, prev_cand) edge lazily on node expansion.
        struct frontier_cand {
            float       score;
            float       raw_reach;
            int32_t     parent;
            int32_t     depth;
            int32_t     cand_idx;
            llama_token tok;
        };

        // Zero-allocation stack frontier: max 15 expansions * 4 children = 60 candidates.
        frontier_cand frontier[64];
        int32_t frontier_n = 0;

        int32_t node_cand_idx[16] = {};
        float   node_reach[16]    = {};
        float   node_conf[16]     = {};

        draft_tree.n_nodes    = 1;
        draft_tree.parents[0] = -1;
        draft_tree.depths[0]  = 0;
        draft_tree.tokens[0]  = dp.id_last;
        node_cand_idx[0]      = 0;
        node_reach[0]         = 1.0f;
        node_conf[0]          = 1.0f;

        auto expand_node = [&](int32_t node_idx) {
            static const bool use_mlp = [] {
                const char * value = std::getenv("LLAMA_MUSE_TREE_MLP");
                return value && std::atoi(value) != 0;
            }();
            static const float tree_inv_temp = [] {
                const char * value = std::getenv("LLAMA_MUSE_TREE_TEMP");
                const float t = value ? std::strtof(value, nullptr) : 1.0f;
                return (t > 0.05f && t < 10.0f) ? 1.0f / t : 1.0f;
            }();
            const int32_t d = draft_tree.depths[node_idx] + 1;
            if (d > max_depth) {
                return;
            }
            const float * row = lattice + (size_t) (beg + d) * n_embd_dec;
            const float * scores = row + top_k + (size_t) node_cand_idx[node_idx] * top_k;
            float max_s = scores[0];
            float sum_s = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                max_s = std::max(max_s, scores[k]);
                sum_s += scores[k];
            }
            const float inv_t = use_mlp ? 1.0f : tree_inv_temp;
            float exps[16];
            float sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                exps[k] = std::exp((scores[k] - max_s) * inv_t);
                sum += exps[k];
            }
            const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
            const float base_r  = node_reach[node_idx];
            const float base_c  = node_conf[node_idx];
            // Only keep top-4 children per expanded node to bound frontier work.
            int32_t order[16];
            for (int32_t k = 0; k < top_k; ++k) {
                order[k] = k;
            }
            std::partial_sort(order, order + 4, order + top_k, [&](int32_t a, int32_t b) {
                return exps[a] > exps[b];
            });
            float margin = 0.0f;
            float ent = 0.0f;
            float s_mean = 0.0f;
            float s_std = 1.0f;
            if (use_mlp) {
                s_mean = sum_s / (float) top_k;
                float var = 0.0f;
                for (int32_t k = 0; k < top_k; ++k) {
                    const float df = scores[k] - s_mean;
                    var += df * df;
                    const float pr = std::max(exps[k] * inv_sum, 1e-12f);
                    ent -= pr * std::log(pr);
                }
                s_std = std::sqrt(var / (float) top_k) + 1e-6f;
                margin = scores[order[0]] - scores[order[1]];
            }
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t k = order[j];
                const float pr = exps[k] * inv_sum;
                float score = base_r * pr;
                if (use_mlp) {
                    const float sc = scores[k];
                    const float feat[12] = {
                        pr,
                        std::log(std::max(pr, 1e-6f)),
                        sc,
                        sc - max_s,
                        (sc - s_mean) / s_std,
                        margin,
                        ent,
                        (float) j / 15.0f,
                        (float) d / 15.0f,
                        base_r,
                        std::log(std::max(base_r, 1e-6f)),
                        s_std,
                    };
                    score = base_c * dflash_tree_mlp::eval(feat);
                }
                if (frontier_n < 64) {
                    frontier[frontier_n++] = {
                        score,
                        base_r * pr,
                        node_idx,
                        d,
                        k,
                        (llama_token) row[k],
                    };
                }
            }
        };

        expand_node(0);

        while (draft_tree.n_nodes < 16 && frontier_n > 0) {
            int32_t best_i = 0;
            for (int32_t i = 1; i < frontier_n; ++i) {
                if (frontier[i].score > frontier[best_i].score) {
                    best_i = i;
                }
            }
            const frontier_cand pick = frontier[best_i];
            frontier[best_i] = frontier[--frontier_n];

            const int32_t idx = draft_tree.n_nodes++;
            draft_tree.parents[idx] = pick.parent;
            draft_tree.depths[idx]  = pick.depth;
            draft_tree.tokens[idx]  = pick.tok;
            node_cand_idx[idx]      = pick.cand_idx;
            node_reach[idx]         = pick.raw_reach;
            node_conf[idx]          = pick.score;

            if (draft_tree.n_nodes < 16) {
                expand_node(idx);
            }
        }

        // Reorder nodes 1..n_nodes-1 by depth (BFS order) so sequence positions are non-decreasing
        // and every parent index remains strictly less than its child index.
        const int32_t n = draft_tree.n_nodes;
        if (n > 2) {
            int32_t order[16];
            int32_t inv[16];
            for (int32_t i = 0; i < n; ++i) {
                order[i] = i;
            }
            std::stable_sort(order + 1, order + n, [&](int32_t a, int32_t b) {
                return draft_tree.depths[a] < draft_tree.depths[b];
            });
            for (int32_t i = 0; i < n; ++i) {
                inv[order[i]] = i;
            }
            common_speculative_tree sorted;
            int32_t sorted_cand[16] = {};
            sorted.n_nodes = n;
            sorted.parents[0] = -1;
            sorted.depths[0]  = 0;
            sorted.tokens[0]  = draft_tree.tokens[0];
            sorted_cand[0]    = node_cand_idx[0];
            dp.result->clear();
            for (int32_t i = 1; i < n; ++i) {
                const int32_t old = order[i];
                sorted.parents[i] = inv[draft_tree.parents[old]];
                sorted.depths[i]  = draft_tree.depths[old];
                sorted.tokens[i]  = draft_tree.tokens[old];
                sorted_cand[i]    = node_cand_idx[old];
                dp.result->push_back(sorted.tokens[i]);
            }
            draft_tree = sorted;
            std::memcpy(node_cand_idx, sorted_cand, sizeof(node_cand_idx));
        } else {
            dp.result->clear();
            for (int32_t i = 1; i < n; ++i) {
                dp.result->push_back(draft_tree.tokens[i]);
            }
        }

        if (get_conf_rec_file() && n > 1 && max_depth == 15) {
            conf_rec_cur = {};
            conf_rec_cur.magic   = 0x44464331u;
            conf_rec_cur.pos0    = (int32_t) dp.pos0;
            conf_rec_cur.n_nodes = n;
            for (int32_t i = 0; i < n; ++i) {
                conf_rec_cur.parents[i]  = draft_tree.parents[i];
                conf_rec_cur.depths[i]   = draft_tree.depths[i];
                conf_rec_cur.cand_idx[i] = node_cand_idx[i];
                conf_rec_cur.tokens[i]   = draft_tree.tokens[i];
            }
            for (int32_t d = 1; d <= 15; ++d) {
                const float * row = lattice + (size_t) (beg + d) * n_embd_dec;
                std::memcpy(conf_rec_cur.lattice + (size_t) (d - 1) * 272, row, 272 * sizeof(float));
            }
            conf_rec_valid = true;
        } else {
            conf_rec_valid = false;
        }
    }

    ~common_speculative_impl_draft_dflash2() override {
        if (conf_rec_file) {
            std::fclose(conf_rec_file);
            conf_rec_file = nullptr;
        }
        if (n_device_updates_early > 0) {
            LOG_INF("%s: DFlash2 queued %llu early device state updates\n", __func__, (unsigned long long) n_device_updates_early);
        }
        if (n_ngram_bypass > 0) {
            LOG_INF("%s: DFlash2 5-gram bypasses=%llu, accepted=%llu (mean %.2f tok)\n",
                    __func__, (unsigned long long) n_ngram_bypass, (unsigned long long) n_ngram_acc,
                    (double) n_ngram_acc / (double) n_ngram_bypass);
        }
    }

    std::optional<bool> queue_device_state(const common_batch & batch_in) {
        if (draft_tree_enabled() || n_seq != 1 || !use_dev_features || !batch_in.has_token() || batch_in.has_embd() ||
                batch_in.size() > 16 || batch_in.size() > (int32_t) llama_n_ubatch(params.ctx_dft)) {
            return std::nullopt;
        }
        for (const auto & token : batch_in.tokens) {
            if (token.seq_id != 0 || !token.seq_ids_extra.empty() || !token.output || token.id == LLAMA_TOKEN_NULL) {
                return std::nullopt;
            }
        }

        if (n_device_updates_early++ == 0) {
            LOG_INF("%s: DFlash2 early device state update active\n", __func__);
        }
        return common_speculative_impl_draft_dflash2::process(batch_in);
    }

    virtual bool finish_device_state(const common_batch & /*batch_in*/) {
        return true;
    }

    void walk_lattice(
            llama_seq_id seq_id,
            const float * lattice,
            int32_t beg,
            int32_t i_start,
            int32_t i_end,
            int32_t initial_predecessor,
            common_speculative_draft_params & dp) {
        auto & result = *dp.result;

        // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
        const bool sample = params.probabilistic && dp.result_q;

        if (sample && dflash2_seed[seq_id] != dp.seed) {
            dflash2_seed[seq_id] = dp.seed;
            // the default seed means random; mixed so it differs from the target's, as in spec_retune
            dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
        }

        if (sample) {
            dflash2_pen_win.init(dp);
        } else {
            dflash2_pen_win.enabled = false;
        }

        // the block keeps its size, a shorter one changes what the draft model sees
        const int32_t n_short = params.n_verify > 0 ? std::min(i_end, params.n_verify + 1) : i_end;
        const int32_t n_walk  = params.p_long > 0.0f ? i_end : n_short;

        // chance that the target accepts all tokens before position i
        float reach = 1.0f;

        int32_t predecessor = initial_predecessor;
        for (int32_t i = i_start; i < n_walk; ++i) {
            const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
            const int32_t top_k = selector_top_k;
            const float * scores = row + top_k + (size_t) predecessor * top_k;

            if (params.p_reach > 0.0f || n_walk > n_short) {
                // greedy keeps temperature 1, sampling uses the target's
                const float temp  = sample ? std::max(dp.temp, 1e-6f) : 1.0f;
                const float s_max = *std::max_element(scores, scores + top_k);
                float sum  = 0.0f;
                float sum2 = 0.0f;
                for (int32_t k = 0; k < top_k; ++k) {
                    const float p = std::exp((scores[k] - s_max) / temp);
                    sum  += p;
                    sum2 += p*p;
                }
                // must not depend on the token drawn below, that would bias the sampled output
                reach *= sum2 / (sum*sum);
                // the first token of a longer verify batch costs the most, so past n_verify it is all or nothing
                if (i <= n_short && reach < (i < n_short ? params.p_reach : std::max(params.p_reach, params.p_long))) {
                    break;
                }
            }

            dflash2_cand_ids.resize(top_k);
            for (int32_t k = 0; k < top_k; ++k) {
                dflash2_cand_ids[k] = (llama_token) row[k];
            }

            std::vector<llama_token_data> * out_q = sample ? &dp.result_q->emplace_back() : nullptr;
            predecessor = spec_sample_candidates(
                    dflash2_cand_ids.data(), scores, top_k, dflash2_pen_win, dp, params.p_min, sample,
                    dflash2_rng[seq_id], dflash2_probs, dflash2_sorted_idx, out_q);
            if (predecessor < 0) {
                if (sample) {
                    dp.result_q->pop_back();
                }
                break;
            }
            const llama_token tok = dflash2_cand_ids[predecessor];
            result.push_back(tok);
            dflash2_pen_win.push(tok);
        }
    }

    void build_draft_batch(
            const common_speculative_draft_params_vec & dparams,
            std::vector<int32_t> & i_block_beg,
            std::vector<int32_t> & n_block) {
        batch.clear();
        i_block_beg.assign(n_seq, -1);
        n_block.assign(n_seq, 0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;
            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }
    }

    void finish_draft_block(
            llama_seq_id seq_id,
            int32_t beg,
            int32_t n_block_tokens,
            bool selected,
            const llama_token * ids,
            int32_t n_selected,
            common_speculative_draft_params & dp) {
        const int32_t n_tok = std::min(n_block_tokens, n_selected + 1);
        auto & result = *dp.result;
        const bool sample = params.probabilistic && dp.result_q;

        if (selected) {
            result.insert(result.end(), ids, ids + n_selected);
        } else {
            const float * lattice = llama_get_embeddings_nextn(params.ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");
            if (use_tree(dp)) {
                build_draft_tree_from_lattice(lattice, beg, n_block_tokens, dp);
            } else {
                walk_lattice(seq_id, lattice, beg, 1, n_tok, 0, dp);
            }
        }

        // the length of a sampled draft depends on its tokens, so dropping short ones would bias the output
        if (!sample && result.size() < (size_t) params.n_min) {
            result.clear();
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        std::vector<int32_t> i_block_beg;
        std::vector<int32_t> n_block;
        build_draft_batch(dparams, i_block_beg, n_block);

        if (batch.size() == 0) {
            return;
        }

        llama_token ids[15];
        bool selected;
        int32_t n_selected = params.n_max;
        const bool sample_dft = params.probabilistic && dparams[0].result_q;
        const bool tree = use_tree(dparams[0]);
        draft_tree.n_nodes = 0;
        const int ret = decode_lattice(params.n_max, sample_dft || tree, ids, selected,
                params.n_min <= 7 ? &n_selected : nullptr);
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            finish_draft_block(seq_id, i_block_beg[seq_id], n_block[seq_id], selected, ids, n_selected, dparams[seq_id]);
        }
    }

    common_speculative_draft_async_status draft_async_start(
            common_speculative_draft_params_vec & dparams,
            int32_t & n_draft_expected) {
        n_draft_expected = 0;
        async_active = false;
        async_is_tree = false;
        draft_tree.n_nodes = 0;
        const bool sample_dft = params.probabilistic && dparams[0].result_q;
        if (type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || n_seq != 1 || !dparams[0].drafting ||
                (dparams[0].n_max > 0 && dparams[0].n_max < params.n_max) ||
                selector_top_k != 16 || params.p_min > 0.0f || has_draft_limits() ||
                params.n_max <= 0 || params.n_max > 15 || sample_dft || has_penalties(dparams[0]) || !fits_one_ubatch()) {
            return COMMON_SPECULATIVE_DRAFT_ASYNC_UNSUPPORTED;
        }
        const bool tree = use_tree(dparams[0]);
        if (!tree && !dflash_gpu_greedy_enabled()) {
            return COMMON_SPECULATIVE_DRAFT_ASYNC_UNSUPPORTED;
        }

        if (ngram_bypass_enabled() && try_ngram_bypass(dparams[0])) {
            return COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED;
        }

        std::vector<int32_t> i_block_beg;
        std::vector<int32_t> n_block;
        build_draft_batch(dparams, i_block_beg, n_block);
        if (batch.size() == 0) {
            return COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED;
        }

        if (tree) {
            static const bool gpu_tree = [] {
                const auto * enabled = std::getenv("LLAMA_MUSE_GPU_TREE");
                const auto * mlp = std::getenv("LLAMA_MUSE_TREE_MLP");
                return enabled && std::atoi(enabled) && mlp && std::atoi(mlp);
            }();
            async_gpu_tree = false;
            const int32_t ret = gpu_tree && !get_conf_rec_file() ?
                    llama_decode_dflash_tree_start(params.ctx_dft, batch.get(), &async_gpu_tree) :
                    llama_decode_dflash_lattice_start(params.ctx_dft, batch.get());
            if (ret != 0) {
                LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
                return COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED;
            }
            async_active = true;
            async_is_tree = true;
            async_n_selected = 15;
            n_draft_expected = 15;
            return COMMON_SPECULATIVE_DRAFT_ASYNC_LAUNCHED;
        }

        async_n_selected = params.n_max;
        int32_t * n_sel_ptr = params.n_min <= 7 ? &async_n_selected : nullptr;
        const int32_t ret = llama_decode_dflash_greedy_n_start(params.ctx_dft, batch.get(), params.n_max, &async_pending, n_sel_ptr);
        if (ret == 0 && async_pending.selected && !logged_gpu_greedy) {
            SPC_INF("GPU greedy lattice active (%d steps)\n", params.n_max);
            logged_gpu_greedy = true;
        }
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED;
        }
        if (!async_pending.selected) {
            llama_token ids[15];
            finish_draft_block(0, i_block_beg[0], n_block[0], false, ids, async_n_selected, dparams[0]);
            return COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED;
        }
        if (async_pending.adaptive || (n_sel_ptr && async_n_selected < params.n_min)) {
            async_active = true;
            draft_async_finish(dparams);
            return COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED;
        }

        async_active = true;
        n_draft_expected = n_sel_ptr ? async_n_selected : params.n_max;
        return COMMON_SPECULATIVE_DRAFT_ASYNC_LAUNCHED;
    }

    void draft_async_finish(common_speculative_draft_params_vec & dparams) {
        if (!async_active) {
            return;
        }
        async_active = false;
        if (async_is_tree) {
            async_is_tree = false;
            dparams[0].result->clear();
            // The embedding getter synchronizes the draft context.
            const float * lattice = llama_get_embeddings_nextn(params.ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");
            if (async_gpu_tree) {
                draft_tree.n_nodes = 16;
                std::memcpy(draft_tree.parents, lattice, sizeof(draft_tree.parents));
                std::memcpy(draft_tree.depths, lattice + 16, sizeof(draft_tree.depths));
                std::memcpy(draft_tree.tokens, lattice + 32, sizeof(draft_tree.tokens));
                draft_tree.tokens[0] = dparams[0].id_last;
                dparams[0].result->assign(draft_tree.tokens + 1, draft_tree.tokens + 16);
                conf_rec_valid = false;
                if (!logged_gpu_tree) {
                    SPC_INF("CUDA tree selected (%d nodes)\n", draft_tree.n_nodes);
                    logged_gpu_tree = true;
                }
            } else {
                build_draft_tree_from_lattice(lattice, 0, params.n_max + 1, dparams[0]);
            }
            return;
        }
        dparams[0].result->clear();
        llama_token ids[15];
        int32_t * n_sel_ptr = async_pending.allow_short ? &async_n_selected : nullptr;
        llama_decode_dflash_greedy_n_finish(params.ctx_dft, &async_pending, ids, n_sel_ptr);
        finish_draft_block(0, 0, params.n_max + 1, true, ids, async_n_selected, dparams[0]);
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void reset_state(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
        std::fill(lilicorr_pos.begin() + seq_offset, lilicorr_pos.begin() + seq_offset + lilicorr_rows, -1);
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;
    std::vector<std::mt19937>    mtp_rng;
    std::vector<int64_t>         mtp_seed;
    std::vector<float>           mtp_probs;
    std::vector<int32_t>         mtp_sorted_idx;
    std::vector<llama_token>     mtp_all_ids;
    spec_penalty_window          mtp_pen_win;
    bool                         logged_raw_fallback = false;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    // skip ctx_dft decode during process() when draft() already evaluated anchor pos0; replay only accepted tokens later
    struct dft_row {
        llama_token        id;
        llama_pos          pos;
        std::vector<float> h;
    };
    bool defer_catchup = false;
    std::vector<llama_pos>                                       dft_anchor_pos;
    std::vector<llama_token>                                     dft_anchor_tok;
    std::vector<std::vector<std::pair<llama_token, llama_pos>>>  verify_tokens;
    std::vector<bool>                                            verify_deferred;
    std::vector<std::vector<dft_row>>                            catchup_rows;
    std::vector<float>                                          accept_h;

    bool capture_mtp_head = false;
    bool mtp_head_dev     = false;
    int32_t n_embd_mtp_head = 0;
    std::vector<std::vector<float>> last_t1_hidden;
    std::vector<int32_t>            last_t1_row;
    std::vector<bool>               last_t1_ready;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq, bool capture_mtp_head = false)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, capture_mtp_head ? 1 : params.draft.n_max)
        , params(params.draft)
        , capture_mtp_head(capture_mtp_head)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        if (this->capture_mtp_head) {
            this->params.n_max = 1;
            this->params.n_min = 0;
            this->params.p_min = 0.0f;
            this->n_max = 1;
            n_embd_mtp_head = llama_model_n_embd(llama_get_model(ctx_tgt));
            last_t1_hidden.assign(n_seq, std::vector<float>(n_embd_mtp_head, 0.0f));
            last_t1_row.assign(n_seq, -1);
            last_t1_ready.assign(n_seq, false);
            llama_set_embeddings_mtp_head(ctx_dft, true);
        }

        n_embd = llama_model_n_embd_nextn(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_nextn(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        mtp_rng.resize(n_seq);
        mtp_seed.assign(n_seq, -1);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        defer_catchup = !is_mem_shared && !chain_heads &&
                common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_PART;
        dft_anchor_pos.assign(n_seq, -1);
        dft_anchor_tok.assign(n_seq, LLAMA_TOKEN_NULL);
        verify_tokens.assign(n_seq, {});
        verify_deferred.assign(n_seq, false);
        catchup_rows.assign(n_seq, {});
        SPC_TRC("- target h rows on the device: %s, deferred catch-up: %s\n",
                dev_rows ? "yes" : "no", defer_catchup ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (mtp_head_dev && ctx_dft) {
            llama_set_embeddings_nextn_dev(ctx_dft, false);
        }
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void reset_defer_state(llama_seq_id seq_id) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        dft_anchor_pos[seq_id]  = -1;
        dft_anchor_tok[seq_id]  = LLAMA_TOKEN_NULL;
        verify_tokens[seq_id].clear();
        verify_deferred[seq_id] = false;
        catchup_rows[seq_id].clear();
    }

    bool manages_draft_kv() const override {
        return defer_catchup;
    }

    void flush(llama_seq_id seq_id) override {
        if (!defer_catchup || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);

        if (!catchup_rows[seq_id].empty()) {
            const auto & rows = catchup_rows[seq_id];
            llama_memory_seq_rm(mem_dft, seq_id, rows.front().pos, -1);

            batch.clear();
            for (const auto & row : rows) {
                const int32_t idx = batch.add(row.id, row.pos, seq_id, false);
                batch.set_embd_state(idx, { row.h.data(), 1, (size_t) n_embd });
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) flush failed rc=%d (pos=%d)\n", (int) rc, (int) rows.front().pos);
                reset_defer_state(seq_id);
                return;
            }
            dft_anchor_pos[seq_id] = rows.back().pos;
            dft_anchor_tok[seq_id] = rows.back().id;
            catchup_rows[seq_id].clear();
        } else if (dft_anchor_pos[seq_id] >= 0) {
            // drop approximate draft positions past the exact anchor
            llama_memory_seq_rm(mem_dft, seq_id, dft_anchor_pos[seq_id] + 1, -1);
        }

        verify_deferred[seq_id] = false;
        verify_tokens[seq_id].clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        mtp_seed[seq_id] = -1;
        reset_defer_state(seq_id);

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                        // Position zero has no previous hidden state, even when the slot is reused.
                        if (batch_in.tokens[k].pos[0] == 0) {
                            std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
                        }
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            auto * mem_dft = llama_get_memory(ctx_dft);

            std::vector<bool> seq_defer(n_seq, false);
            if (defer_catchup) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    const int32_t beg = i_batch_beg[seq_id];
                    const int32_t end = i_batch_end[seq_id];
                    if (beg < 0) {
                        continue;
                    }

                    bool can_defer = catchup_rows[seq_id].empty()
                        && dft_anchor_pos[seq_id] >= 0
                        && batch_in.tokens[beg].id == dft_anchor_tok[seq_id]
                        && batch_in.tokens[beg].pos[0] == dft_anchor_pos[seq_id]
                        && llama_memory_seq_pos_max(mem_dft, seq_id) >= dft_anchor_pos[seq_id];
                    if (can_defer) {
                        for (int32_t k = beg; k <= end; ++k) {
                            const auto & t = batch_in.tokens[k];
                            if (t.seq_id != seq_id || t.id == LLAMA_TOKEN_NULL ||
                                    t.pos[0] != dft_anchor_pos[seq_id] + (k - beg)) {
                                can_defer = false;
                                break;
                            }
                        }
                    }

                    if (can_defer) {
                        seq_defer[seq_id] = true;
                        verify_tokens[seq_id].clear();
                        verify_tokens[seq_id].reserve(end - beg + 1);
                        for (int32_t k = beg; k <= end; ++k) {
                            verify_tokens[seq_id].emplace_back(batch_in.tokens[k].id, batch_in.tokens[k].pos[0]);
                        }
                        verify_deferred[seq_id] = true;
                    } else {
                        if (!catchup_rows[seq_id].empty() &&
                                llama_memory_seq_pos_max(mem_dft, seq_id) >= catchup_rows[seq_id].front().pos - 1 &&
                                batch_in.tokens[beg].pos[0] == catchup_rows[seq_id].back().pos + 1) {
                            flush(seq_id);
                        }
                        reset_defer_state(seq_id);
                    }
                }
            }

            batch.clear();

            bool need_dft = false;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0 && !seq_defer[seq_id]) {
                    need_dft = true;
                    break;
                }
            }

            if (need_dft) {
                // pair each token with the tgt embedding shifted right by one position, and
                // the first token of each sequence with the pending embedding from a previous run
                // assumes that the tokens in the batch are sequential for each sequence
                // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
                //                                                       ^--- this is a problem
                // TODO:this is generally true, but would be nice to assert it
                if (dev_rows) {
                    GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] >= 0 && !seq_defer[seq_id]) {
                            llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                        }
                    }
                }

                const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

                for (int k = 0; k < n_tokens; ++k) {
                    const auto & t = batch_in.tokens[k];

                    const llama_seq_id seq_id = t.seq_id;
                    if (seq_defer[seq_id]) {
                        continue;
                    }

                    // vision tokens carry an embedding instead of an id
                    int32_t idx;
                    if (t.id != LLAMA_TOKEN_NULL) {
                        idx = batch.add(t.id, t.pos[0], seq_id, false);
                    } else if (t.source) {
                        idx = batch.add_embd(*t.source, t.source_row, t.embd.n_embd, t.pos.data(), seq_id, false);
                    } else {
                        idx = batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                    }

                    if (dev_rows) {
                        batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                        continue;
                    }

                    const float * h_row = k == i_batch_beg[seq_id]
                        ? pending_h[seq_id].data()
                        : h_tgt + (size_t) (k - 1) * n_embd;

                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                }

                bool ok = true;
                for (int head = 0; head < n_mtp_layers; ++head) {
                    if (chain_heads) {
                        // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            if (i_batch_beg[seq_id] < 0) {
                                continue;
                            }
                            llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                        }
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                        ok = false;
                        break;
                    }
                }

                if (chain_heads) {
                    llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
                }
                if (!ok) {
                    return false;
                }
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        if (capture_mtp_head) {
            std::fill(last_t1_ready.begin(), last_t1_ready.end(), false);
        }

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.top_k, dp.top_p, dp.min_p, dp.seed);
                if (mtp_seed[seq_id] != dp.seed) {
                    mtp_seed[seq_id] = dp.seed;
                    mtp_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            if (defer_catchup) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                if (!catchup_rows[seq_id].empty() && catchup_rows[seq_id].back().pos + 1 != dp.pos0) {
                    catchup_rows[seq_id].clear();
                }
                const llama_pos trim_pos = catchup_rows[seq_id].empty()
                    ? dp.pos0
                    : catchup_rows[seq_id].front().pos;
                llama_memory_seq_rm(mem_dft, seq_id, trim_pos, -1);

                for (const auto & row : catchup_rows[seq_id]) {
                    const int32_t c_idx = batch.add(row.id, row.pos, seq_id, false);
                    batch.set_embd_state(c_idx, { row.h.data(), 1, (size_t) n_embd });
                }
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                if (i == 0 && defer_catchup) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (drafting[seq_id]) {
                            reset_defer_state(seq_id);
                        }
                    }
                }
                break;
            }

            if (i == 0 && defer_catchup) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        catchup_rows[seq_id].clear();
                        dft_anchor_pos[seq_id]  = dparams[seq_id].pos0;
                        dft_anchor_tok[seq_id]  = dparams[seq_id].id_last;
                        verify_deferred[seq_id] = false;
                    }
                }
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto & dp = dparams.at(seq_id);
                auto * smpl = smpls[seq_id].get();
                llama_token id = LLAMA_TOKEN_NULL;
                const float * h_row = (capture_mtp_head && mtp_head_dev)
                    ? nullptr
                    : llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                if (dp.result_q && spec_penalty_window::is_enabled(dp)) {
                    const float * s_logits = llama_get_sampled_logits_ith(ctx_dft, i_last[seq_id]);
                    const llama_token * s_ids = llama_get_sampled_candidates_ith(ctx_dft, i_last[seq_id]);
                    const uint32_t s_n = s_logits ? llama_get_sampled_logits_count_ith(ctx_dft, i_last[seq_id]) : 0;

                    mtp_pen_win.init(dp);
                    common_speculative_draft_params dp_mtp = dp;
                    dp_mtp.top_k = dp.top_k > 0 ? std::min(dp.top_k, 10) : 10;

                    if (s_logits && s_ids && s_n > 0) {
                        auto & q = dp.result_q->emplace_back();
                        const int32_t pick = spec_sample_candidates(
                                s_ids, s_logits, (int32_t) s_n, mtp_pen_win, dp_mtp, params.p_min, true,
                                mtp_rng[seq_id], mtp_probs, mtp_sorted_idx, &q);
                        if (pick < 0) {
                            dp.result_q->pop_back();
                            drafting[seq_id] = false;
                            n_drafting--;
                            continue;
                        }
                        id = s_ids[pick];
                    } else {
                        if (!logged_raw_fallback) {
                            logged_raw_fallback = true;
                            SPC_WRN("MTP penalty draft fell back to raw vocab logits (s_logits=%p s_n=%u)\n",
                                    (const void *) s_logits, s_n);
                        }
                        const float * raw = llama_get_logits_ith(ctx_dft, i_last[seq_id]);
                        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                        if ((int32_t) mtp_all_ids.size() != n_vocab) {
                            mtp_all_ids.resize((size_t) n_vocab);
                            std::iota(mtp_all_ids.begin(), mtp_all_ids.end(), 0);
                        }
                        auto & q = dp.result_q->emplace_back();
                        const int32_t pick = spec_sample_candidates(
                                mtp_all_ids.data(), raw, n_vocab, mtp_pen_win, dp_mtp, params.p_min, true,
                                mtp_rng[seq_id], mtp_probs, mtp_sorted_idx, &q);
                        if (pick < 0) {
                            dp.result_q->pop_back();
                            drafting[seq_id] = false;
                            n_drafting--;
                            continue;
                        }
                        id = mtp_all_ids[pick];
                    }
                    dp.result->push_back(id);
                } else {
                    const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    // add drafted token for each sequence
                    id = dp.result_q ? id_sampled : cur_p->data[0].id;

                    // only collect very high-confidence draft tokens
                    if (cur_p->data[0].p < params.p_min) {
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }

                    common_sampler_accept(smpl, id, true);

                    dp.result->push_back(id);

                    if (dp.result_q) {
                        dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                    }
                }

                if (capture_mtp_head) {
                    if (mtp_head_dev) {
                        last_t1_row[seq_id] = i_last[seq_id];
                    } else {
                        GGML_ASSERT(h_row != nullptr && "MTP head state missing");
                        std::memcpy(last_t1_hidden[seq_id].data(), h_row, (size_t) n_embd_mtp_head * sizeof(float));
                    }
                    last_t1_ready[seq_id] = true;
                }

                auto & result = *dp.result;

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const bool deferred = defer_catchup && verify_deferred[seq_id];
        const int32_t n_keep = deferred
            ? std::min<int32_t>(n_accepted, std::min<int32_t>((int32_t) verify_tokens[seq_id].size() - 1, n_rows))
            : 0;
        const bool fetch_pending = i_h != n_rows - 1;
        const int32_t n_read = std::max(n_keep, fetch_pending ? i_h + 1 : 0);
        static const bool batch_accept_readback = [] {
            const char * value = std::getenv("LLAMA_MTP_BATCH_ACCEPT_READBACK");
            return value == nullptr || (value[0] == '1' && value[1] == '\0');
        }();
        bool batch_rows = false;
        if (batch_accept_readback && capture_mtp_head && n_seq == 1 && dev_rows && n_keep > 0 && n_read > 1) {
            const bool first_read = accept_h.empty();
            const size_t elements = (size_t) n_read * n_embd;
            if (accept_h.size() < elements) {
                accept_h.resize(elements);
            }
            batch_rows = llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id], n_read, accept_h.data());
            if (first_read && batch_rows) {
                SPC_INF("%s\n", "DMTP batched accept readback active");
            }
        }
        if (dev_rows) {
            // process() already fetched the last row
            if (fetch_pending) {
                if (batch_rows) {
                    std::memcpy(pending_h[seq_id].data(), accept_h.data() + (size_t) i_h * n_embd, (size_t) n_embd * sizeof(float));
                } else {
                    llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
                }
            }
        } else {
            const size_t row_bytes = (size_t) n_embd * sizeof(float);
            std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
        }

        if (deferred) {
            verify_deferred[seq_id] = false;
            for (int32_t m = 1; m <= n_keep; ++m) {
                dft_row row;
                row.id  = verify_tokens[seq_id][m].first;
                row.pos = verify_tokens[seq_id][m].second;
                if (dev_rows && !batch_rows) {
                    row.h.resize(n_embd);
                    llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + (m - 1), 1, row.h.data());
                } else {
                    const auto & source = batch_rows ? accept_h : verify_h[seq_id];
                    const float * h = source.data() + (size_t) (m - 1) * n_embd;
                    row.h.assign(h, h + n_embd);
                }
                catchup_rows[seq_id].push_back(std::move(row));
            }
            verify_tokens[seq_id].clear();
        }
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void reset_eval_state(llama_seq_id seq_id) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        reset_defer_state(seq_id);
        i_last[seq_id]        = -1;
        i_batch_beg[seq_id]   = -1;
        i_batch_end[seq_id]   = -1;
        verify_h_rows[seq_id] = 0;
        verify_row0[seq_id]   = -1;
        if (capture_mtp_head) {
            last_t1_ready[seq_id] = false;
            last_t1_row[seq_id]   = -1;
        }
        if (chain_heads) {
            chain_h[seq_id].clear();
        }
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        reset_eval_state(seq_id);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }

    void reset_state(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        reset_eval_state(seq_id);
        std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
        mtp_seed[seq_id] = -1;
    }

    bool enable_t1_hidden_dev(llama_context * ctx_consumer) {
        if (!capture_mtp_head || !ctx_consumer) {
            return false;
        }
        auto * ctx_mtp = this->params.ctx_dft;
        mtp_head_dev = llama_set_embeddings_nextn_dev(ctx_mtp, true) && llama_set_ctx_state_src(ctx_consumer, ctx_mtp);
        if (!mtp_head_dev) {
            llama_set_ctx_state_src(ctx_consumer, nullptr);
            llama_set_embeddings_nextn_dev(ctx_mtp, false);
        }
        return mtp_head_dev;
    }

    int32_t get_t1_hidden_row(llama_seq_id seq_id) const {
        if (!capture_mtp_head || !mtp_head_dev || seq_id < 0 || seq_id >= (llama_seq_id) n_seq || !last_t1_ready[seq_id]) {
            return -1;
        }
        return last_t1_row[seq_id];
    }

    const float * get_t1_hidden(llama_seq_id seq_id) const {
        if (!capture_mtp_head || seq_id < 0 || seq_id >= (llama_seq_id) n_seq || !last_t1_ready[seq_id]) {
            return nullptr;
        }
        return last_t1_hidden[seq_id].data();
    }
};

// DMTP: 2-stage drafter combining built-in MTP Stage-1 (T1 + head_mix state) with HC DFlash2 Stage-2
struct common_speculative_impl_draft_dmtp final : public common_speculative_impl_draft_dflash2 {
    std::unique_ptr<common_speculative_impl_draft_mtp> mtp;

    bool     mask_consecutive = false;
    bool     t1_hidden_dev    = false;
    uint32_t tail_slots       = 0;

    std::vector<float> block_state;

    static common_params_speculative make_mtp_params(const common_params_speculative & in) {
        common_params_speculative out = in;
        out.draft.ctx_dft = in.draft.ctx_mtp;
        out.draft.n_max   = 1;
        out.draft.n_min   = 0;
        out.draft.p_min   = 0.0f;
        return out;
    }

    common_speculative_impl_draft_dmtp(const common_params_speculative & params_in, uint32_t n_seq)
        : common_speculative_impl_draft_dflash2(params_in, n_seq)
    {
        GGML_ASSERT(params_in.draft.ctx_mtp != nullptr && "DMTP requires ctx_mtp to be set");

        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);
        mask_consecutive = llama_model_dflash_mask_consecutive(model_dft);
        tail_slots       = llama_model_dflash_tail_slots(model_dft);
        if (tail_slots == 0) {
            tail_slots = (uint32_t) std::max(1, block_size - 2);
        }

        const int32_t max_dmtp = std::min<int32_t>(block_size - 1, 1 + (int32_t) tail_slots);
        this->params.n_max = std::min(this->params.n_max, max_dmtp);
        if (this->params.n_verify > 0) {
            // the block keeps its size here, only fewer tail slots are scored
            this->params.n_max    = std::min(this->params.n_max, this->params.n_verify);
            this->params.n_verify = 0;
            llama_set_dflash_n_rows(this->params.ctx_dft, 0);
        }
        this->params.p_long = 0.0f;
        this->params.n_min = std::min(this->params.n_min, this->params.n_max);
        this->n_max        = this->params.n_max;

        const int32_t n_tail_max = std::min<int32_t>((int32_t) tail_slots, std::max<int32_t>(0, this->params.n_max - 1));
        llama_set_dflash_max_tail(this->params.ctx_dft, n_tail_max);

        mtp = std::make_unique<common_speculative_impl_draft_mtp>(make_mtp_params(params_in), n_seq, /*capture_mtp_head=*/ true);
        GGML_ASSERT(n_embd_dec == mtp->n_embd_mtp_head && "DMTP conditioner width mismatch");

        t1_hidden_dev = mtp->enable_t1_hidden_dev(this->params.ctx_dft);

        block_state.reserve((size_t) n_seq * block_size * n_embd_dec);

        LOG_INF("%s: DMTP 2-stage drafter active (block_size=%d, tail_slots=%u, consecutive_mask=%s, n_max=%d, t1_hidden_dev=%s)\n",
                __func__, block_size, tail_slots, mask_consecutive ? "true" : "false", this->n_max, t1_hidden_dev ? "yes" : "no");
    }

    ~common_speculative_impl_draft_dmtp() override {
        llama_set_dflash_max_tail(this->params.ctx_dft, 0);
        if (t1_hidden_dev) {
            llama_set_ctx_state_src(this->params.ctx_dft, nullptr);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        mtp->begin(seq_id, prompt);
        common_speculative_impl_draft_dflash2::begin(seq_id, prompt);
    }

    bool process(const common_batch & batch_in) override {
        if (!mtp->process(batch_in)) {
            return false;
        }
        return common_speculative_impl_draft_dflash2::process(batch_in);
    }

    bool finish_device_state(const common_batch & batch_in) override {
        // The MTP update can read the pending verifier row back to the host.
        return mtp->process(batch_in);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        mtp->accept(seq_id, n_accepted, is_other);
        common_speculative_impl_draft_dflash2::accept(seq_id, n_accepted, is_other);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        return mtp->get_state(seq_id, data);
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        mtp->set_state(seq_id, data);
    }

    void reset_state(llama_seq_id seq_id) override {
        mtp->reset_state(seq_id);
        common_speculative_impl_draft_dflash2::reset_state(seq_id);
    }

    // ctx_dft uses temporary block K/V trimmed by caller; ctx_mtp manages its own deferred KV via mtp->flush()
    bool manages_draft_kv() const override {
        return false;
    }

    void flush(llama_seq_id seq_id) override {
        mtp->flush(seq_id);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = params.ctx_dft;

        // Stage 1: draft T1 + capture MTP head_mix state
        common_speculative_draft_params_vec dparams_mtp(n_seq);
        std::vector<llama_tokens> res_mtp(n_seq);
        std::vector<std::vector<std::vector<llama_token_data>>> res_q_mtp(n_seq);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            dparams_mtp[seq_id] = dp;
            dparams_mtp[seq_id].n_max    = 1;
            dparams_mtp[seq_id].result   = &res_mtp[seq_id];
            dparams_mtp[seq_id].result_q = (params.probabilistic && dp.result_q) ? &res_q_mtp[seq_id] : nullptr;
        }

        mtp->draft(dparams_mtp);

        // Stage 2: run DFlash2 block [A, T1, MASK...] with T1 conditioned on mtp head_mix state
        batch.clear();
        block_state.clear();

        std::vector<int32_t> i_block_beg(n_seq, -1);
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || res_mtp[seq_id].empty()) {
                continue;
            }
            const int32_t t1_row    = t1_hidden_dev ? mtp->get_t1_hidden_row(seq_id) : -1;
            const float * t1_hidden = t1_hidden_dev ? nullptr : mtp->get_t1_hidden(seq_id);
            if (t1_hidden_dev ? t1_row < 0 : t1_hidden == nullptr) {
                continue;
            }
            if (batch.size() + block_size > n_ubatch_dft || (uint64_t) dp.pos0 + block_size > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            const llama_token t1 = res_mtp[seq_id][0];
            i_block_beg[seq_id] = batch.size();

            const int32_t n = (int32_t) dp.pos0;
            for (int32_t i = 0; i < block_size; ++i) {
                llama_token tok = dp.id_last;
                if (i == 1) {
                    tok = t1;
                } else if (i >= 2) {
                    tok = mask_consecutive ? (mask_token_id + i - 1) : mask_token_id;
                }

                const int32_t idx = batch.add(tok, n + i, seq_id, false);
                if (t1_hidden_dev) {
                    batch.set_embd_state_row(idx, t1_row);
                } else {
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 1) {
                        block_state.insert(block_state.end(), t1_hidden, t1_hidden + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        const int32_t n_tail_max = std::min<int32_t>((int32_t) tail_slots, std::max<int32_t>(0, this->params.n_max - 1));
        llama_token ids[15];
        bool selected;
        const int ret = decode_lattice(n_tail_max, params.probabilistic && dparams[0].result_q, ids, selected);
        if (ret != 0) {
            LOG_WRN("%s: llama_process(ctx_dft) returned %d\n", __func__, ret);
            return;
        }

        const float * lattice = selected ? nullptr : llama_get_embeddings_nextn(ctx_dft);
        GGML_ASSERT(selected || lattice);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_block_beg[seq_id];
            if (beg < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];
            auto & result = *dp.result;
            const bool sample = params.probabilistic && dp.result_q;

            result.push_back(res_mtp[seq_id][0]);
            if (sample && !res_q_mtp[seq_id].empty()) {
                dp.result_q->push_back(std::move(res_q_mtp[seq_id][0]));
            }

            if (selected) {
                result.insert(result.end(), ids, ids + n_tail_max);
            } else {
                walk_lattice(seq_id, lattice, beg, 1, 1 + n_tail_max, 0, dp);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
static llama_token solospec_argmax_suppress_mask(const float * logits, int32_t n_vocab, llama_token mask_id) {
    llama_token best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t id = 0; id < n_vocab; ++id) {
        if ((llama_token) id == mask_id) {
            continue;
        }
        if (logits[id] > best_val) {
            best_val = logits[id];
            best_id = (llama_token) id;
        }
    }
    return best_id;
}

struct solospec_carry_slot {
    std::vector<llama_token> ids;
    std::vector<float>       weights;
};

static void solospec_extract_top_logits(
        const float * logits,
        int32_t n_vocab,
        llama_token mask_id,
        int32_t topk,
        std::vector<std::pair<float, llama_token>> & best) {
    best.clear();
    if (logits == nullptr || n_vocab <= 0 || topk <= 0) {
        return;
    }
    const int32_t k = std::min(topk, n_vocab);
    best.reserve(k);
    for (int32_t id = 0; id < n_vocab; ++id) {
        if ((llama_token) id == mask_id) {
            continue;
        }
        const float v = logits[id];
        if ((int32_t) best.size() < k) {
            best.push_back({ v, (llama_token) id });
            if ((int32_t) best.size() == k) {
                std::make_heap(best.begin(), best.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first;
                });
            }
        } else if (v > best.front().first) {
            std::pop_heap(best.begin(), best.end(), [](const auto & a, const auto & b) {
                return a.first > b.first;
            });
            best.back() = { v, (llama_token) id };
            std::push_heap(best.begin(), best.end(), [](const auto & a, const auto & b) {
                return a.first > b.first;
            });
        }
    }
    std::sort(best.begin(), best.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });
}

static void solospec_extract_carry_topk(
        const float * logits,
        int32_t n_vocab,
        llama_token mask_id,
        int32_t topk,
        solospec_carry_slot & out) {
    out.ids.clear();
    out.weights.clear();
    if (logits == nullptr || n_vocab <= 0 || topk <= 0) {
        return;
    }
    std::vector<std::pair<float, llama_token>> best;
    solospec_extract_top_logits(logits, n_vocab, mask_id, topk, best);
    if (best.empty()) {
        return;
    }
    const float max_v = best[0].first;
    float sum = 0.0f;
    for (const auto & item : best) {
        const float e = std::exp(item.first - max_v);
        out.ids.push_back(item.second);
        out.weights.push_back(e);
        sum += e;
    }
    if (sum <= 0.0f) {
        out.ids.resize(1);
        out.weights.assign(1, 1.0f);
        return;
    }
    const float inv_sum = 1.0f / sum;
    float kept_sum = 0.0f;
    size_t kept = 0;
    for (size_t i = 0; i < out.weights.size(); ++i) {
        const float w = out.weights[i] * inv_sum;
        if (i == 0 || w >= 1e-4f) {
            out.ids[kept] = out.ids[i];
            out.weights[kept] = w;
            kept_sum += w;
            ++kept;
        }
    }
    out.ids.resize(kept);
    out.weights.resize(kept);
    const float renorm = 1.0f / kept_sum;
    for (float & w : out.weights) {
        w *= renorm;
    }
}

static void solospec_extract_carry_slots(
        llama_context * ctx_tgt,
        const int32_t * i_batch,
        int32_t n_batch,
        uint16_t n_accepted,
        int32_t n_vocab,
        llama_token mask_id,
        int32_t topk,
        std::vector<solospec_carry_slot> & out_carry) {
    out_carry.clear();
    if (ctx_tgt == nullptr || i_batch == nullptr || n_batch <= 1) {
        return;
    }
    // match NVlabs/SoloSpec rollout.py: verifier rows after the bonus token seed next draft slots 1..
    for (int32_t j = (int32_t) n_accepted + 1; j < n_batch - 1; ++j) {
        const float * logits = llama_get_logits_ith(ctx_tgt, i_batch[j]);
        if (logits == nullptr) {
            break;
        }
        solospec_carry_slot slot;
        if (topk <= 1) {
            slot.ids.push_back(solospec_argmax_suppress_mask(logits, n_vocab, mask_id));
            slot.weights.push_back(1.0f);
        } else {
            solospec_extract_carry_topk(logits, n_vocab, mask_id, topk, slot);
        }
        if (slot.ids.empty()) {
            break;
        }
        out_carry.push_back(std::move(slot));
    }
}

struct common_speculative_impl_draft_solospec final : public common_speculative_impl {
    common_params_speculative_draft    params_draft;
    common_params_speculative_solospec params_solo;

    llama_adapter_lora * lora = nullptr;
    llama_token mask_token_id = LLAMA_TOKEN_NULL;
    common_batch batch;

    std::vector<std::vector<solospec_carry_slot>> carry_slots;
    std::vector<llama_pos>                        carry_pos0;
    std::vector<llama_pos>                        last_draft_pos0;

    int32_t n_embd_inp = 0;
    bool    use_soft_carry = false;
    std::vector<float> mask_embd;
    std::vector<float> draft_embd_buf;
    std::unordered_map<llama_token, std::vector<float>> embd_cache;

    std::vector<std::mt19937> rngs;
    std::vector<uint32_t>     rng_seeds;
    std::vector<uint8_t>      rng_seeded;
    std::vector<std::pair<float, llama_token>> top_logits_buf;
    std::vector<llama_token>  cand_ids_buf;
    std::vector<float>        cand_scores_buf;
    std::vector<float>        probs_buf;
    std::vector<int32_t>      sorted_idx_buf;
    spec_penalty_window       pen_win;

    static bool parse_meta_bool(const char * s, bool & out) {
        if (std::strcmp(s, "true") == 0 || std::strcmp(s, "1") == 0) {
            out = true;
            return true;
        }
        if (std::strcmp(s, "false") == 0 || std::strcmp(s, "0") == 0) {
            out = false;
            return true;
        }
        return false;
    }

    common_speculative_impl_draft_solospec(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC, n_seq, params.draft.n_max)
        , params_draft(params.draft)
        , params_solo(params.solospec) {
        SPC_TRC("%s", "adding speculative implementation 'draft-solospec'\n");

        llama_context * ctx_tgt = params_draft.ctx_tgt;
        if (ctx_tgt == nullptr) {
            throw std::runtime_error("draft-solospec requires a target context");
        }
        if (params_solo.lora_path.empty()) {
            throw std::runtime_error("draft-solospec requires --solospec-lora");
        }

        const llama_model * model_tgt = llama_get_model(ctx_tgt);
        lora = llama_adapter_lora_init(const_cast<llama_model *>(model_tgt), params_solo.lora_path.c_str());
        if (lora == nullptr) {
            throw std::runtime_error("failed to load SoloSpec LoRA adapter: " + params_solo.lora_path);
        }

        char meta_buf[64] = {};
        if (params_solo.mask_token == LLAMA_TOKEN_NULL &&
                llama_adapter_meta_val_str(lora, "adapter.solospec.mask_token", meta_buf, sizeof(meta_buf)) > 0) {
            params_solo.mask_token = (llama_token) std::atoi(meta_buf);
        }
        if (llama_adapter_meta_val_str(lora, "adapter.solospec.block_size", meta_buf, sizeof(meta_buf)) > 0) {
            const int32_t block_size = std::atoi(meta_buf);
            if (block_size > 1 && n_max > block_size - 1) {
                n_max = block_size - 1;
            }
        }
        if (!params_solo.shifted_logits_set &&
                llama_adapter_meta_val_str(lora, "adapter.solospec.shifted_logits", meta_buf, sizeof(meta_buf)) > 0) {
            parse_meta_bool(meta_buf, params_solo.shifted_logits);
        }
        if (!params_solo.carry_set &&
                llama_adapter_meta_val_str(lora, "adapter.solospec.carry", meta_buf, sizeof(meta_buf)) > 0) {
            parse_meta_bool(meta_buf, params_solo.carry);
        }

        const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
        if (params_solo.mask_token != LLAMA_TOKEN_NULL) {
            mask_token_id = params_solo.mask_token;
        } else if (llama_vocab_mask(vocab) != LLAMA_TOKEN_NULL) {
            mask_token_id = llama_vocab_mask(vocab);
        } else if (llama_vocab_pad(vocab) != LLAMA_TOKEN_NULL) {
            mask_token_id = llama_vocab_pad(vocab);
        } else {
            mask_token_id = llama_vocab_eos(vocab);
        }

        carry_slots.resize(n_seq);
        carry_pos0.assign(n_seq, -1);
        last_draft_pos0.assign(n_seq, -1);
        rngs.resize(n_seq);
        rng_seeds.assign(n_seq, 0);
        rng_seeded.assign(n_seq, 0);

        if (params_solo.carry && params_solo.carry_topk > 1) {
            const int32_t d = llama_model_n_embd_inp(model_tgt);
            if (d > 0) {
                mask_embd.resize((size_t) d);
                if (llama_model_get_tok_embd_rows(model_tgt, &mask_token_id, 1, mask_embd.data()) == (uint32_t) d) {
                    n_embd_inp = d;
                    use_soft_carry = true;
                } else {
                    mask_embd.clear();
                    SPC_WRN("draft-solospec failed to read mask embedding for token %d, falling back to hard carry\n", (int) mask_token_id);
                }
            }
        }

        batch = common_batch(ctx_tgt);
        SPC_INF("SoloSpec initialized: lora='%s' scale=%.3f mask_token=%d shifted_logits=%d carry=%d topk=%d soft=%d n_max=%d\n",
                params_solo.lora_path.c_str(), params_solo.lora_scale,
                (int) mask_token_id, (int) params_solo.shifted_logits, (int) params_solo.carry,
                use_soft_carry ? params_solo.carry_topk : (params_solo.carry ? 1 : 0),
                (int) use_soft_carry, n_max);
    }

    ~common_speculative_impl_draft_solospec() override {
        if (lora != nullptr) {
            llama_adapter_lora_free(lora);
            lora = nullptr;
        }
    }

    void clear_seq_carry(llama_seq_id seq_id) {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            carry_slots[seq_id].clear();
            carry_pos0[seq_id]      = -1;
            last_draft_pos0[seq_id] = -1;
            rng_seeded[seq_id]      = 0;
        }
    }

    const float * get_tok_embd_cached(const llama_model * model_tgt, llama_token tok) {
        if (tok == mask_token_id) {
            return mask_embd.data();
        }
        auto it = embd_cache.find(tok);
        if (it != embd_cache.end()) {
            return it->second.data();
        }
        if (embd_cache.size() >= 4096) {
            embd_cache.clear();
        }
        std::vector<float> row((size_t) n_embd_inp);
        if (llama_model_get_tok_embd_rows(model_tgt, &tok, 1, row.data()) != (uint32_t) n_embd_inp) {
            return mask_embd.data();
        }
        auto [ins, _] = embd_cache.emplace(tok, std::move(row));
        return ins->second.data();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        clear_seq_carry(seq_id);
    }

    void reset_state(llama_seq_id seq_id) override {
        clear_seq_carry(seq_id);
    }

    bool process(const common_batch & /*batch_in*/) override {
        // ctx_tgt owns the committed prefix cache directly
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        llama_context * ctx_tgt = params_draft.ctx_tgt;
        const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx_tgt));
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        struct draft_span {
            llama_seq_id seq_id;
            llama_pos    pos0;
            int32_t      beg;
            int32_t      n_draft;
        };
        std::vector<draft_span> spans;
        batch.clear();

        const llama_model * model_tgt = llama_get_model(ctx_tgt);
        size_t total_soft_rows = 0;
        if (use_soft_carry) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting) {
                    continue;
                }
                const int32_t cur_max = (dp.n_max >= 0) ? std::min(n_max, dp.n_max) : n_max;
                if (cur_max > 0) {
                    total_soft_rows += (size_t) (cur_max + 1);
                }
            }
            draft_embd_buf.resize(total_soft_rows * (size_t) n_embd_inp);
        }

        size_t soft_row_cursor = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const int32_t cur_max = (dp.n_max >= 0) ? std::min(n_max, dp.n_max) : n_max;
            if (cur_max <= 0) {
                continue;
            }
            const bool use_carry = params_solo.carry && carry_pos0[seq_id] == dp.pos0 && !carry_slots[seq_id].empty();
            const int32_t beg = (int32_t) batch.size();
            const int32_t n_block = cur_max + 1;
            for (int32_t i = 0; i < n_block; ++i) {
                const bool want_logits = params_solo.shifted_logits ? (i < cur_max) : (i > 0);
                if (use_soft_carry) {
                    float * dst = draft_embd_buf.data() + soft_row_cursor * (size_t) n_embd_inp;
                    if (i == 0) {
                        const float * e = get_tok_embd_cached(model_tgt, dp.id_last);
                        std::memcpy(dst, e, (size_t) n_embd_inp * sizeof(float));
                    } else if (use_carry && (size_t) (i - 1) < carry_slots[seq_id].size()) {
                        const auto & slot = carry_slots[seq_id][i - 1];
                        std::fill(dst, dst + n_embd_inp, 0.0f);
                        for (size_t k = 0; k < slot.ids.size(); ++k) {
                            const float w = slot.weights[k];
                            const float * e = get_tok_embd_cached(model_tgt, slot.ids[k]);
                            for (int32_t d = 0; d < n_embd_inp; ++d) {
                                dst[d] += w * e[d];
                            }
                        }
                    } else {
                        std::memcpy(dst, mask_embd.data(), (size_t) n_embd_inp * sizeof(float));
                    }
                    const llama_pos pos[4] = { dp.pos0 + i, 0, 0, 0 };
                    batch.add_embd({ dst, 1, (size_t) n_embd_inp }, pos, seq_id, want_logits);
                    ++soft_row_cursor;
                } else {
                    const llama_token tok = (i == 0)
                        ? dp.id_last
                        : ((use_carry && (size_t) (i - 1) < carry_slots[seq_id].size())
                            ? carry_slots[seq_id][i - 1].ids[0]
                            : mask_token_id);
                    batch.add(tok, dp.pos0 + i, seq_id, want_logits);
                }
            }
            carry_slots[seq_id].clear();
            carry_pos0[seq_id]      = -1;
            last_draft_pos0[seq_id] = dp.pos0;
            spans.push_back({ seq_id, dp.pos0, beg, cur_max });
        }

        if (spans.empty()) {
            return;
        }

        const bool prev_causal = llama_get_causal_attn(ctx_tgt);
        float scale = params_solo.lora_scale;
        llama_set_adapters_lora(ctx_tgt, &lora, 1, &scale);
        llama_set_causal_attn(ctx_tgt, false);

        const int ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret == 0) {
            for (const auto & sp : spans) {
                auto & dp = dparams[sp.seq_id];
                auto & result = *dp.result;
                result.clear();
                const bool sample = params_draft.probabilistic && dp.result_q && dp.temp > 0.0f && std::isfinite(dp.temp);
                if (dp.result_q) {
                    dp.result_q->clear();
                }
                if (sample) {
                    if (!rng_seeded[sp.seq_id] || rng_seeds[sp.seq_id] != dp.seed) {
                        rng_seeds[sp.seq_id]  = dp.seed;
                        rng_seeded[sp.seq_id] = 1;
                        // mix the seed so draft draws stay independent of the target sampler
                        rngs[sp.seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x9e3779b9u);
                    }
                    pen_win.init(dp);
                }
                const int32_t k_cand = std::min(n_vocab, std::max(64, dp.top_k > 0 ? std::min(dp.top_k * 2, 256) : 256));
                for (int32_t i = 0; i < sp.n_draft; ++i) {
                    const int32_t row = params_solo.shifted_logits ? (sp.beg + i) : (sp.beg + 1 + i);
                    const float * logits = llama_get_logits_ith(ctx_tgt, row);
                    if (logits == nullptr) {
                        result.clear();
                        if (dp.result_q) {
                            dp.result_q->clear();
                        }
                        break;
                    }
                    if (!sample) {
                        result.push_back(solospec_argmax_suppress_mask(logits, n_vocab, mask_token_id));
                        continue;
                    }
                    solospec_extract_top_logits(logits, n_vocab, mask_token_id, k_cand, top_logits_buf);
                    if (top_logits_buf.empty()) {
                        break;
                    }
                    cand_ids_buf.resize(top_logits_buf.size());
                    cand_scores_buf.resize(top_logits_buf.size());
                    for (size_t k = 0; k < top_logits_buf.size(); ++k) {
                        cand_ids_buf[k]    = top_logits_buf[k].second;
                        cand_scores_buf[k] = top_logits_buf[k].first;
                    }
                    auto & out_q = dp.result_q->emplace_back();
                    const int32_t pick = spec_sample_candidates(
                            cand_ids_buf.data(), cand_scores_buf.data(), (int32_t) cand_ids_buf.size(),
                            pen_win, dp, params_draft.p_min, true, rngs[sp.seq_id],
                            probs_buf, sorted_idx_buf, &out_q);
                    if (pick < 0) {
                        dp.result_q->pop_back();
                        break;
                    }
                    const llama_token tok = cand_ids_buf[pick];
                    result.push_back(tok);
                    pen_win.push(tok);
                }
                if (result.size() < (size_t) params_draft.n_min) {
                    result.clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                }
            }
        } else {
            SPC_WRN("draft-solospec llama_process returned %d\n", ret);
        }

        // always roll back tentative draft KV/recurrent state and restore verifier mode
        llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
        bool rollback_ok = true;
        for (const auto & sp : spans) {
            if (!llama_memory_seq_rm(mem_tgt, sp.seq_id, sp.pos0, -1)) {
                SPC_ERR("draft-solospec failed to roll back tentative state for seq %d from pos %d\n", (int) sp.seq_id, (int) sp.pos0);
                rollback_ok = false;
            }
        }
        llama_set_causal_attn(ctx_tgt, prev_causal);
        llama_set_adapters_lora(ctx_tgt, nullptr, 0, nullptr);
        if (!rollback_ok) {
            throw std::runtime_error("draft-solospec failed to roll back tentative draft state");
        }
    }

    void record_verify_logits(llama_seq_id seq_id, const int32_t * i_batch, int32_t n_batch, uint16_t n_accepted) override {
        if (!params_solo.carry || seq_id < 0 || seq_id >= (llama_seq_id) n_seq ||
                i_batch == nullptr || n_batch <= 1 || last_draft_pos0[seq_id] < 0) {
            return;
        }
        llama_context * ctx_tgt = params_draft.ctx_tgt;
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
        carry_slots[seq_id].clear();
        carry_pos0[seq_id] = -1;
        const int32_t topk = use_soft_carry ? params_solo.carry_topk : 1;
        solospec_extract_carry_slots(ctx_tgt, i_batch, n_batch, n_accepted, n_vocab, mask_token_id, topk, carry_slots[seq_id]);
        if (!carry_slots[seq_id].empty()) {
            carry_pos0[seq_id] = last_draft_pos0[seq_id] + 1 + (llama_pos) n_accepted;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t /*n_accepted*/, bool is_other) override {
        if (is_other) {
            clear_seq_carry(seq_id);
        }
    }

    bool manages_draft_kv() const override {
        return true;
    }
};

struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC: return "draft-solospec";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                n_max = std::max(n_max, std::max(0, spec->draft.n_verify > 0 && spec->draft.p_long <= 0.0f ? std::min(spec->draft.n_max, spec->draft.n_verify) : spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;
        // the mapped K/V file is for the target model (and its MTP head)
        result.kv_offload_dir.clear();

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    } else if (result.split_mode == LLAMA_SPLIT_MODE_TENSOR &&
            std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) != params.speculative.types.end()) {
        constexpr uint32_t dflash2_block_size = 8;
        result.n_ubatch = std::max<uint32_t>(64, params.n_parallel*dflash2_block_size);
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;
    result.moe_cache_fit  = false;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        const char * tp = std::getenv("LLAMA_MUSE_DRAFT_TP");
        const bool draft_tp = tp && (std::strcmp(tp, "ffn") == 0 || std::strcmp(tp, "gather") == 0 || std::strcmp(tp, "full") == 0) && std::all_of(
                params.speculative.types.begin(), params.speculative.types.end(), [](common_speculative_type t) {
                    return t == COMMON_SPECULATIVE_TYPE_NONE || t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
                });
        if (result.split_mode == LLAMA_SPLIT_MODE_TENSOR && !draft_tp) {
            result.split_mode = LLAMA_SPLIT_MODE_NONE;
        }
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
    llama_context_ptr context_mtp;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        if (mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR && std::find(params.speculative.types.begin(),
                params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) != params.speculative.types.end()) {
            char arch[64] = {};
            llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch));
            if (std::strcmp(arch, "muse-glimmer") != 0) {
                LOG_WRN("%s: draft tensor split requires Muse Glimmer, using one device\n", __func__);
                mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
            } else if (const char * mode = std::getenv("LLAMA_MUSE_DRAFT_TP")) {
                LOG_INF("%s: Muse draft tensor split = %s\n", __func__, mode);
            }
        }
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);

        if (llama_model_dflash_has_mtp_prefix(model_dft)) {
            if (llama_model_n_layer_nextn(model_tgt) == 0) {
                LOG_ERR("%s: DMTP draft model requires target model with NextN/MTP layers\n", __func__);
                return;
            }
            LOG_INF("%s: creating DMTP Stage-1 MTP context against the target model '%s'\n", __func__, params.model.path.c_str());
            llama_context_params cparams_mtp = cparams;
            cparams_mtp.ctx_type              = LLAMA_CONTEXT_TYPE_MTP;
            cparams_mtp.n_outputs_max         = params.n_parallel;
            cparams_mtp.n_outputs_max_per_seq = 1;
            llama_context * ctx_mtp = llama_init_from_model(model_tgt, cparams_mtp);
            if (ctx_mtp == nullptr) {
                LOG_ERR("%s: failed to create DMTP Stage-1 MTP context\n", __func__);
                return;
            }
            pimpl->context_mtp.reset(ctx_mtp);
        }
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

llama_context * common_speculative_init_result::context_mtp() {
    return pimpl->context_mtp.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC, params.draft.ctx_tgt != nullptr && !params.solospec.lora_path.empty());
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_solospec>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        if (llama_model_dflash_has_mtp_prefix(llama_get_model(config.params.draft.ctx_dft))) {
                            impls.push_back(std::make_unique<common_speculative_impl_draft_dmtp>(config.params, n_seq));
                        } else {
                            impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        }
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

void common_speculative_warmup(const common_params_speculative & params, llama_context * ctx_tgt, uint32_t n_seq) {
    // the n-gram drafters use no shaders and would remember the dummy tokens
    common_params_speculative params_dft = params;
    params_dft.synth_len = -1.0;
    params_dft.synth_rates.clear();
    params_dft.types.clear();
    for (const auto type : params.types) {
        if (type != COMMON_SPECULATIVE_TYPE_NONE && type < COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE) {
            params_dft.types.push_back(type);
        }
    }
    // draft the full length, whatever the dummy tokens are
    params_dft.draft.n_min   = 0;
    params_dft.draft.p_min   = 0.0f;
    params_dft.draft.p_reach = 0.0f;

    llama_context * ctx_dft = params_dft.types.empty() ? nullptr : params.draft.ctx_dft;

    // only Vulkan compiles its shaders on first use
    bool has_vulkan = false;
    for (const auto * ctx : { ctx_tgt, ctx_dft }) {
        const llama_model * model = ctx ? llama_get_model(ctx) : nullptr;
        for (int32_t i = 0; model && i < llama_model_n_devices(model); ++i) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(llama_model_get_device(model, i));
            has_vulkan = has_vulkan || (reg && std::strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0);
        }
    }
    if (!has_vulkan) {
        return;
    }

    const int32_t n_ctx    = (int32_t) llama_n_ctx_seq(ctx_tgt);
    const int32_t n_prompt = 12;
    if (n_ctx < 128 || llama_n_batch(ctx_tgt) < 64) {
        LOG_WRN("%s: the context is too small, skipping\n", __func__);
        return;
    }

    LOG_INF("%s: compiling shaders for the prompt and draft batch sizes, slow on the first run (--no-warmup to disable)\n", __func__);

    const int64_t t_start_us = ggml_time_us();

    // a temporary drafter, so that the real one does not see the dummy tokens
    common_speculative_ptr spec;

    const llama_seq_id seq_id = 0;

    llama_token id = llama_vocab_bos(llama_model_get_vocab(llama_get_model(ctx_tgt)));
    if (id == LLAMA_TOKEN_NULL) {
        id = 0;
    }

    common_batch batch(ctx_tgt);
    llama_tokens past;

    // like the server, at most this many outputs for one sequence
    const int32_t n_out_max = 1 + common_speculative_n_max(&params);

    const auto eval = [&](int32_t n, int32_t n_out) {
        batch.clear();
        for (int32_t i = 0; i < n; ++i) {
            batch.add(id, (llama_pos) past.size() + i, seq_id, i >= n - n_out);
        }
        return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec.get(), batch);
    };

    const auto clear = [&]() {
        for (auto * ctx : { ctx_tgt, ctx_dft }) {
            if (ctx) {
                llama_synchronize(ctx);
                llama_memory_clear(llama_get_memory(ctx), true);
            }
        }
        past.clear();
    };

    const auto eval_prompt = [&](int32_t n, int32_t n_out) {
        clear();
        const bool ok = eval(n, n_out);
        past.assign(n, id);
        common_speculative_begin(spec.get(), seq_id, past);
        return ok;
    };

    const auto draft_and_verify = [&](int32_t n) {
        const llama_pos pos0 = (llama_pos) past.size();

        if (spec) {
            llama_tokens draft;
            std::vector<std::vector<llama_token_data>> draft_q;

            auto & dp = common_speculative_get_draft_params(spec.get(), seq_id);
            dp = {};
            dp.drafting = true;
            dp.pos0     = pos0;
            dp.id_last  = id;
            dp.prompt   = &past;
            dp.result   = &draft;
            dp.result_q = params.draft.probabilistic ? &draft_q : nullptr;
            common_speculative_draft(spec.get());
            dp = {};
        }

        if (ctx_dft && !llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pos0, -1)) {
            llama_memory_clear(llama_get_memory(ctx_dft), false);
        }

        // verify n - 1 dummy tokens and reject them all
        if (!eval(n, n_out_max)) {
            return false;
        }
        if (spec) {
            common_speculative_accept(spec.get(), seq_id, 0);
        }
        past.push_back(id);

        for (auto * ctx : { ctx_tgt, ctx_dft }) {
            if (ctx && !llama_memory_seq_rm(llama_get_memory(ctx), seq_id, pos0 + 1, -1)) {
                return eval_prompt(n_prompt, 1);
            }
        }
        return true;
    };

    bool ok = true;
    try {
        if (!params_dft.types.empty()) {
            spec.reset(common_speculative_init(params_dft, n_seq));
        }

        // matmul shaders have a variant for up to 16, up to 32, up to 64 and more tokens
        const int32_t n_batch_max = std::min({ (int32_t) llama_n_batch(ctx_tgt), (int32_t) llama_n_ubatch(ctx_tgt), n_ctx / 2 });
        for (const int32_t n : { 128, 64, 24, n_prompt }) {
            ok = ok && eval_prompt(std::min(n, n_batch_max), 1);
        }

        // mat-vec shaders have a variant for each batch size up to 8, the end of a prompt can have any of them
        for (int32_t n = 8; ok && n > 0; --n) {
            ok = draft_and_verify(n);
        }

        // long drafts also use the matmul shaders for the output matrix
        for (const int32_t n : { 128, 64, 24, n_prompt }) {
            ok = ok && (n_out_max <= 8 || eval_prompt(std::min(n, n_batch_max), n_out_max));
        }
    } catch (const std::exception & e) {
        LOG_WRN("%s: %s\n", __func__, e.what());
        ok = false;
    }

    clear();
    for (auto * ctx : { ctx_tgt, ctx_dft }) {
        if (ctx) {
            llama_perf_context_reset(ctx);
        }
    }

    if (ok) {
        LOG_INF("%s: done in %.2f s\n", __func__, (ggml_time_us() - t_start_us) / 1e6);
    } else {
        LOG_WRN("%s: failed, shaders may compile during the first requests\n", __func__);
    }
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

static common_speculative_impl_draft_dflash2 * common_speculative_single_dflash2(common_speculative * spec) {
    return spec && spec->impls.size() == 1
        ? dynamic_cast<common_speculative_impl_draft_dflash2 *>(spec->impls.front().get())
        : nullptr;
}

std::optional<bool> common_speculative_queue_device_state(common_speculative * spec, const common_batch & batch) {
    auto * dflash2 = common_speculative_single_dflash2(spec);
    return dflash2 ? dflash2->queue_device_state(batch) : std::nullopt;
}

bool common_speculative_finish_device_state(common_speculative * spec, const common_batch & batch) {
    auto * dflash2 = common_speculative_single_dflash2(spec);
    GGML_ASSERT(dflash2);
    return dflash2->finish_device_state(batch);
}

static void common_speculative_finalize_draft(
        common_speculative * spec,
        common_speculative_impl * impl,
        llama_seq_id seq_id,
        common_speculative_draft_params & dp) {
    auto & result = *dp.result;
    if (dp.drafting && !result.empty()) {
        dp.drafting = false;
        if (dp.n_max > 0 && (int) result.size() > dp.n_max) {
            SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
            result.resize(dp.n_max);
            if (dp.result_q && !dp.result_q->empty()) {
                dp.result_q->resize(dp.n_max);
            }
        }
        if (!result.empty()) {
            SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                    common_speculative_type_to_str(impl->type).c_str(), dp.prompt->size(),
                    impl->n_call_draft, result.size());
            spec->impl_last[seq_id] = impl;
            impl->n_gen_drafts++;
            impl->n_gen_tokens += result.size();
        }
    }
}

enum common_speculative_draft_async_status common_speculative_draft_async_start(
        common_speculative * spec, int32_t & n_draft_expected) {
    n_draft_expected = 0;
    auto * dflash2 = common_speculative_single_dflash2(spec);
    if (!dflash2) {
        return COMMON_SPECULATIVE_DRAFT_ASYNC_UNSUPPORTED;
    }
    auto & dparams = spec->dparams;
    GGML_ASSERT(!dparams[0].drafting || dparams[0].result->empty());

    const int64_t t_start_us = ggml_time_us();
    const auto status = dflash2->draft_async_start(dparams, n_draft_expected);
    if (status != COMMON_SPECULATIVE_DRAFT_ASYNC_UNSUPPORTED && !dflash2->gen_perf) {
        dflash2->t_draft_us += ggml_time_us() - t_start_us;
    }
    if (status == COMMON_SPECULATIVE_DRAFT_ASYNC_LAUNCHED) {
        dflash2->n_call_draft++;
        return status;
    }
    if (status == COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED) {
        dflash2->n_call_draft++;
        common_speculative_finalize_draft(spec, dflash2, 0, dparams[0]);
        dparams[0].drafting = false;
    }
    return status;
}

bool common_speculative_draft_async_is_tree(const common_speculative * spec) {
    auto * dflash2 = common_speculative_single_dflash2(const_cast<common_speculative *>(spec));
    return dflash2 && dflash2->async_is_tree;
}

void common_speculative_draft_async_finish(common_speculative * spec) {
    auto * dflash2 = common_speculative_single_dflash2(spec);
    GGML_ASSERT(dflash2);
    auto & dparams = spec->dparams;
    {
        common_time_meas tm(dflash2->t_draft_us, !dflash2->gen_perf);
        dflash2->draft_async_finish(dparams);
    }
    common_speculative_finalize_draft(spec, dflash2, 0, dparams[0]);
    dparams[0].drafting = false;
}

const common_speculative_tree * common_speculative_get_draft_tree(const common_speculative * spec) {
    auto * dflash2 = common_speculative_single_dflash2(const_cast<common_speculative *>(spec));
    return (dflash2 && dflash2->draft_tree.n_nodes > 1) ? &dflash2->draft_tree : nullptr;
}

bool common_speculative_process_tree(
        common_speculative * spec,
        llama_seq_id seq_id,
        const int32_t * rows,
        const llama_pos * pos,
        int32_t n_rows) {
    auto * dflash2 = common_speculative_single_dflash2(spec);
    if (!dflash2) {
        return false;
    }
    common_time_meas tm(dflash2->t_accept_us, !dflash2->gen_perf);
    return dflash2->process_tree(seq_id, rows, pos, n_rows);
}

void common_speculative_record_tree_result(
        common_speculative * spec,
        uint32_t accept_mask,
        const llama_token * target_next,
        int32_t n_nodes) {
    auto * dflash2 = common_speculative_single_dflash2(spec);
    if (dflash2) {
        dflash2->record_tree_result(accept_mask, target_next, n_nodes);
    }
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            // a new draft has been sampled
            common_speculative_finalize_draft(spec, impl.get(), seq_id, dp);

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_record_verify_logits(
        common_speculative * spec,
        llama_seq_id seq_id,
        const int32_t * i_batch,
        int32_t n_batch,
        uint16_t n_accepted) {
    if (spec == nullptr || seq_id < 0 || (size_t) seq_id >= spec->impl_last.size()) {
        return;
    }
    common_speculative_impl * impl = spec->impl_last[seq_id];
    if (impl != nullptr) {
        impl->record_verify_logits(seq_id, i_batch, n_batch, n_accepted);
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_reset_state(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->reset_state(seq_id);
    }
}

bool common_speculative_manages_draft_kv(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (const auto & impl : spec->impls) {
        if (impl->manages_draft_kv()) {
            return true;
        }
    }

    return false;
}

void common_speculative_flush(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->flush(seq_id);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
