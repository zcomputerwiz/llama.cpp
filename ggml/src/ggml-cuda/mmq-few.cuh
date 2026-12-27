#pragma once

#include "common-context.cuh"

#include "mm.cuh"

void ggml_cuda_hc_norm_pack(const ggml_tensor * mul, int4 * packed, cudaStream_t stream, bool post);
void ggml_cuda_hc_norm_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, ggml_tensor * mm, bool post);

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc,
        bool grouped_gate = false);

// Up to MMQ_FEW_MAX_MATS MUL_MAT nodes with the same src1 and src0 row length in one launch, each of them must pass ggml_cuda_can_group_mul_mat_q_few.
static constexpr int MMQ_FEW_MAX_MATS = 4;
bool ggml_cuda_can_group_mul_mat_q_few(const ggml_tensor * mm, int device);
void ggml_cuda_mul_mat_q_few_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, int nmms);

// If the next node from i on is a MUL_MAT that quantizes src1 for the few-row MMQ, returns where the kernel that computes src1 has to store the quantized values
// (see quantize_mmq_few_store_q4_K), else nullptr. Only for fusions: the MUL_MAT finds them after the current fusion.
int4 * ggml_cuda_mmq_few_src1_dst(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, const ggml_tensor * src1);

// Optional fusion: grouped Q4_K/Q5_K gate/up and GLU, or scalar weight scaling for NVFP4/F8_E4M3.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
