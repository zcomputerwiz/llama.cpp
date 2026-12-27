#pragma once

#include "ggml.h"

// Host graph input whose storage persists between runs. Its extra points to the delta.
constexpr int GGML_TENSOR_FLAG_INPUT_DELTA = 32;

struct ggml_backend_input_delta {
    uint64_t version = 0;
    size_t offset = 0;
    size_t size = 0;

    void set(size_t begin, size_t count) {
        if (count != 0) {
            ++version;
            offset = begin;
            size = count;
        }
    }
};
