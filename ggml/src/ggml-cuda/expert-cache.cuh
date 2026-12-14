#pragma once

#include "common.cuh"

ggml_backend_buffer_t ggml_cuda_place_experts(ggml_context * ctx, ggml_backend_buffer_type_t buft);
void ggml_cuda_expert_cache_stats();

void ggml_cuda_mul_mat_q_few_partial(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

using ggml_cuda_expert_mm = void (*)(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *,
                                     const ggml_tensor *, ggml_tensor *, const ggml_cuda_mm_fusion_args_host *);

bool ggml_cuda_cached_experts(ggml_cuda_expert_mm mm, ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * x, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
