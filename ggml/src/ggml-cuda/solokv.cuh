#pragma once

#include "common-context.cuh"

void ggml_cuda_solokv_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_solokv_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_solokv_pv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_solokv_supported(const ggml_tensor * op);
