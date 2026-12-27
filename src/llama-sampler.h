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
    std::vector<llama_token> inp_tokens;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);
bool llama_sampler_backend_can_cache_graph(const llama_sampler * sampler, bool allow_empty = false);
ggml_tensor * llama_sampler_backend_get_shard_input(llama_sampler * sampler);
void llama_sampler_backend_set_graph_input(
        llama_sampler * sampler,
        ggml_tensor * shard_input,
        const llama_token * tokens = nullptr,
        int32_t n_tokens = 0);
bool llama_sampler_chain_supports_vocab_split(
        const llama_sampler * smpl,
        const llama_sampler_vocab_split & split);
void llama_sampler_chain_set_vocab_split(
        llama_sampler * smpl,
        const llama_sampler_vocab_split & split);

// candidates of all output rows, merged across the vocabulary shards
struct llama_sampler_gathered {
    ggml_tensor * sampled    = nullptr; // [1, n_rows], greedy only
    ggml_tensor * logits     = nullptr; // [k, n_rows]
    ggml_tensor * candidates = nullptr; // [k, n_rows]

    explicit operator bool() const { return sampled != nullptr || logits != nullptr; }
};

llama_sampler_gathered llama_sampler_chain_gather_batch(llama_sampler * smpl, ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * logits);
// Run the rest of the chain on all gathered rows at once, with the rows in dim 2 of each output.
// Returns false if a sampler does not support it.
bool llama_sampler_chain_apply_batch(
        llama_sampler * smpl, ggml_context * ctx, ggml_cgraph * gf, llama_sampler_data * data,
        const llama_sampler_gathered & gathered);
void llama_sampler_chain_apply_gathered(
        llama_sampler * smpl, ggml_context * ctx, ggml_cgraph * gf, llama_sampler_data * data,
        const llama_sampler_gathered & gathered, int64_t row);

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
