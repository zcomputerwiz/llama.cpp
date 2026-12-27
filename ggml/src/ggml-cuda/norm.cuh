#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// RMS_NORM -> MUL(w1) -> ADD(a) -> RMS_NORM -> MUL(w2), writes add and mul2. All tensors except the 1D weights are contiguous F32 with the shape of x.
bool ggml_cuda_can_fuse_rms_norm_add_rms_norm(const ggml_tensor * x, const ggml_tensor * w1, const ggml_tensor * a, const ggml_tensor * w2,
        const ggml_tensor * add, const ggml_tensor * mul2);
void ggml_cuda_op_rms_norm_add_rms_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w1, const ggml_tensor * a,
        const ggml_tensor * w2, ggml_tensor * add, ggml_tensor * mul2, float eps1, float eps2, int4 * packed); // packed: see ggml_cuda_mmq_few_src1_dst

void ggml_cuda_op_rms_norm_gated_fused(ggml_backend_cuda_context & ctx,
                                       ggml_tensor *               dst,
                                       ggml_tensor *               mul_tensor,
                                       ggml_tensor *               gate_tensor,
                                       ggml_tensor *               out_tensor,
                                       bool                        use_silu);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
