#pragma once

#include "common-context.cuh"

void ggml_cuda_solokv_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_solokv_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_solokv_pv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_solokv_concat_softmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * a,
        const ggml_tensor * b,
        ggml_tensor * dst_a,
        ggml_tensor * dst_b);
void ggml_cuda_solokv_sel_cells(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * top_k,
        const ggml_tensor * score,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * tail_idxs,
        const ggml_tensor * hist_valid,
        ggml_tensor * dst,
        float n_kv_f);

bool ggml_cuda_solokv_supported(const ggml_tensor * op);
