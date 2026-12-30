#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

// run the target and a temporary drafter at the batch sizes used later, so that Vulkan compiles its shaders now
// clears the memory of both contexts, call before common_speculative_init()
void common_speculative_warmup(const common_params_speculative & params, llama_context * ctx_tgt, uint32_t n_seq);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // target sampling params, read only when the drafter samples probabilistically
    float    temp            = 1.0f;
    uint32_t seed            = LLAMA_DEFAULT_SEED;
    float    top_p           = 1.0f;
    float    min_p           = 0.0f;
    int32_t  top_k           = 0;
    int32_t  penalty_last_n  = 0;
    float    penalty_repeat  = 1.0f;
    float    penalty_freq    = 0.0f;
    float    penalty_present = 0.0f;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// Queue DMTP's device feature update. Empty means the normal processing path is needed.
std::optional<bool> common_speculative_queue_device_state(common_speculative * spec, const common_batch & batch);
bool common_speculative_finish_device_state(common_speculative * spec, const common_batch & batch);

struct common_speculative_tree {
    int32_t n_nodes = 0;
    int32_t parents[16] = {};
    int32_t depths[16] = {};
    llama_token tokens[16] = {};
};

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// returns the active 16-node draft tree if built by the last draft call, else nullptr
const common_speculative_tree * common_speculative_get_draft_tree(const common_speculative * spec);

// injects only the accepted path of a verified draft tree into the draft context
bool common_speculative_process_tree(
        common_speculative * spec,
        llama_seq_id seq_id,
        const int32_t * rows,
        const llama_pos * pos,
        int32_t n_rows);

// records one verified draft tree round when LLAMA_DFLASH_RECORD_CONF is set
void common_speculative_record_tree_result(
        common_speculative * spec,
        uint32_t accept_mask,
        const llama_token * target_next,
        int32_t n_nodes);

enum common_speculative_draft_async_status {
    COMMON_SPECULATIVE_DRAFT_ASYNC_UNSUPPORTED = 0,
    COMMON_SPECULATIVE_DRAFT_ASYNC_LAUNCHED    = 1,
    COMMON_SPECULATIVE_DRAFT_ASYNC_COMPLETED   = 2,
};

// Try to launch single-sequence DFlash2 GPU greedy drafting asynchronously.
enum common_speculative_draft_async_status common_speculative_draft_async_start(
        common_speculative * spec, int32_t & n_draft_expected);

// True if the launched draft will be a tree. Valid until common_speculative_draft_async_finish.
bool common_speculative_draft_async_is_tree(const common_speculative * spec);

// Wait for an asynchronously launched DFlash2 draft and write its tokens into the registered draft vector.
void common_speculative_draft_async_finish(common_speculative * spec);

// capture verifier predictions from rejected verify rows for SoloSpec prediction carry
void common_speculative_record_verify_logits(
        common_speculative * spec,
        llama_seq_id seq_id,
        const int32_t * i_batch,
        int32_t n_batch,
        uint16_t n_accepted);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set/reset internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);
void common_speculative_reset_state(common_speculative * spec, llama_seq_id seq_id);

// returns true if the active drafter keeps its own KV cache coherent across draft/verify rounds
bool common_speculative_manages_draft_kv(const common_speculative * spec);

// flush deferred catch-up work and trim approximate draft KV before reading or copying draft state
void common_speculative_flush(common_speculative * spec, llama_seq_id seq_id);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();
    llama_context * context_mtp();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
