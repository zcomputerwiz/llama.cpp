#pragma once

#include <stdint.h>

// Single-slot Qwen4 forecast exchange. The server accesses this only between target batches.
struct ggml_cuda_expert_feedback {
    uint32_t prompt[40][256];
    uint8_t ids[40][8][8];
    float hidden[2][2048];
    float forecast[40][256];
};
