#pragma once

#include "ggml-backend.h"

struct ggml_dflash_shadow_params {
    int32_t n_gram, n_heads, per_gram, eos;
    uint64_t multipliers[8];
    uint32_t vocab[64], offsets[64];
};

// Fixed DMTP block: anchor, MTP token, six lattice choices.
struct ggml_dflash_shadow_api {
    void * (*create)(ggml_backend_t, const ggml_dflash_shadow_params *);
    bool (*queue)(void *, ggml_backend_t, const ggml_tensor *, int32_t anchor, int32_t t1, const int32_t * prev);
    bool (*check)(void *, const int32_t * prev, const int32_t * tokens, const int32_t * rows, bool * ready);
    void (*destroy)(void *);
};

using ggml_dflash_shadow_get_api = const ggml_dflash_shadow_api * (*)();
