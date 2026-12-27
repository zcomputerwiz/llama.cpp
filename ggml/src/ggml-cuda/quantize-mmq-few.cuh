#pragma once

#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize.cuh"

// Device code to quantize the src1 of the few-row MMQ, also for kernels that compute src1. See quantize.cuh for the layouts.

// HIP char4 can contain unsigned plain char. Q8_1 codes must be signed.
struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(mmq_i8x4) == 4);

struct mmq_few_quant {
    mmq_i8x4 q;
    float d;
    float sum;
};

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ mmq_few_quant quantize_mmq_few_pack(const float4 xi) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    return { q, d, sum };
}

template <mmq_q8_1_ds_layout ds_layout, bool wmma>
static __device__ __forceinline__ void quantize_mmq_few_write(const mmq_few_quant & pack, int4 * yg, const int iu, const int g) {
    const auto & q = pack.q;
    const float d = pack.d;
    const float sum = pack.sum;
    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    if constexpr (wmma) {
        ggml_cuda_memcpy_1<4>((int *) yg + (s*MMQ_FEW_WMMA_NCOLS + g)*8 + k/4, &q);
        if (k == 0) {
            int * ds = (int *) (yg + 8*MMQ_FEW_WMMA_NCOLS*2) + (s*2 + g % 2)*8 + g/2;
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                *(float *) ds = d;
            } else {
                *(half2 *) ds = make_half2(d, sum);
            }
        }
        return;
    }

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

template <mmq_q8_1_ds_layout ds_layout, bool wmma>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    quantize_mmq_few_write<ds_layout, wmma>(quantize_mmq_few_pack<ds_layout>(xi), yg, iu, g);
}

// Quantizes 4 values of a column for a Q4_K src0, i4: index of the 4 values in the column. All 8 threads of a sub-block must call this together.
// ncg: number of column groups. The columns after the last one up to a multiple of MMQ_FEW_NCOLS must be stored as zeros.
static __device__ __forceinline__ void quantize_mmq_few_store_q4_K(const float4 v, int4 * packed, const int i4, const int col, const int ncg) {
    int4 * yg = packed + ((4*i4/QK_K)*ncg + col/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4, false>(v, yg, 4*i4 % QK_K, col % MMQ_FEW_NCOLS);
}

// The same for one value per thread, i: index of the value in the column. A warp holds the 32 values of a sub-block.
static __device__ __forceinline__ void quantize_mmq_few_store_q4_K(const float v, int4 * packed, const int i, const int col, const int ncg) {
    const float amax  = warp_reduce_max<WARP_SIZE>(fabsf(v));
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const float d     = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    const int   q     = roundf(v*d_inv);
    const float sum   = d*warp_reduce_sum<WARP_SIZE>(q);

    int q4 = (q & 0xFF) << (8*(i % 4));
    q4 |= ggml_cuda_shfl_xor(q4, 1);
    q4 |= ggml_cuda_shfl_xor(q4, 2);
    if (i % 4 == 0) {
        int4 * yg = packed + ((i/QK_K)*ncg + col/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
        mmq_few_quant pack;
        ggml_cuda_memcpy_1<4>(&pack.q, &q4);
        pack.d   = d;
        pack.sum = sum;
        quantize_mmq_few_write<MMQ_Q8_1_DS_LAYOUT_DS4, false>(pack, yg, i % QK_K, col % MMQ_FEW_NCOLS);
    }
}
