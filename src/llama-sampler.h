#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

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
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// The backend samplers of a chain only know the input tensors of the graph that was built last.
// To use several graphs in turn, get the inputs after a build and set them before .backend_set_input().
// Returns false if the chain has a sampler with unknown inputs.
using llama_sampler_backend_inputs = std::vector<std::vector<ggml_tensor *>>; // [n_samplers]

bool llama_sampler_backend_get_inputs(const llama_sampler * sampler,       llama_sampler_backend_inputs & inputs);
void llama_sampler_backend_set_inputs(      llama_sampler * sampler, const llama_sampler_backend_inputs & inputs);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
