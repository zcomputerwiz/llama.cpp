#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

struct llama_sampler_vocab_split {
    size_t  n_devs = 0;
    int64_t ne[GGML_BACKEND_META_MAX_DEVICES] = {};
};

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    llama_sampler_vocab_split vocab_split;
    struct ggml_tensor * inp_shard_off = nullptr;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);
bool llama_sampler_chain_supports_vocab_split(
        const llama_sampler * smpl,
        const llama_sampler_vocab_split & split);
void llama_sampler_chain_set_vocab_split(
        llama_sampler * smpl,
        const llama_sampler_vocab_split & split);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
