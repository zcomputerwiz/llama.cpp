#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

#include <cstdlib>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    if (row < nrows) {
        states[row] = {0, 0, k};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    ggml_cuda_pdl_lc();
    histogram[tid] = 0;
    __syncthreads();

    ggml_cuda_pdl_sync();
    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        int * __restrict__ block_greater,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];
    __shared__ int chosen_bin;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        chosen_bin = bin;
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
    __syncthreads();

    // track per-block counts strictly above the threshold so gather needs no atomics
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int win = chosen_bin;
    for (int b = warp; b < blocks_per_row; b += nwarps) {
        const int * row_hist = block_histograms + ((size_t) row * blocks_per_row + b) * NBINS;
        int g = 0;
        for (int bin = win + 1 + lane; bin < NBINS; bin += warp_size) {
            g += row_hist[bin];
        }
        g = warp_reduce_sum<warp_size>(g);
        if (lane == 0) {
            const size_t idx = (size_t) row * blocks_per_row + b;
            block_greater[idx] = (shift == 32 - RADIX_BITS ? 0 : block_greater[idx]) + g;
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const int * __restrict__ block_greater,
        const top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_greater[nwarps];
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const top_k_radix_state state = states[row];
    const uint32_t threshold = state.prefix;
    const int rank = state.rank;

    // greater elements precede ties; both emit deterministically in ascending column order
    const int * row_greater = block_greater + (size_t) row * blocks_per_row;
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    const int my_greater = row_greater[row_block];
    const int my_ties = block_ties[row_block * NBINS];
    int g_pos = 0;
    int t_pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        g_pos += row_greater[b];
        t_pos += block_ties[b * NBINS];
    }
    g_pos = warp_reduce_sum<warp_size>(g_pos);
    t_pos = warp_reduce_sum<warp_size>(t_pos);
    const bool do_ties = (t_pos < rank && my_ties > 0);
    if (my_greater == 0 && !do_ties) {
        return; // the same result in all threads of the block
    }

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int ngreater = 0;
    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (my_greater > 0 && key > threshold) {
            ngreater++;
        } else if (do_ties && key == threshold) {
            nties++;
        }
    }

    ngreater = warp_reduce_sum<warp_size>(ngreater);
    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_greater[warp] = ngreater;
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        g_pos += warp_greater[w];
        t_pos += warp_ties[w];
    }

    // g_pos and t_pos are warp-uniform so every lane executes every ballot
    const int g_end = g_pos + ngreater;
    const int t_end = min(t_pos + nties, rank);
    const bool emit_gt = (my_greater > 0 && g_pos < g_end);
    const bool emit_eq = (do_ties && t_pos < t_end);
    const ggml_cuda_thread_mask_t mask_lt = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
    for (int64_t tile = warp_begin; tile < warp_end && ((emit_gt && g_pos < g_end) || (emit_eq && t_pos < t_end)); tile += warp_size) {
        const int64_t col = tile + lane;
        const bool valid = col < warp_end;
        const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0;
        if (emit_gt && g_pos < g_end) {
            const bool is_gt = valid && key > threshold;
            const ggml_cuda_thread_mask_t gt = ggml_cuda_ballot(is_gt);
            if (is_gt) {
                row_dst[g_pos + ggml_cuda_popc(gt & mask_lt)] = (int) col;
            }
            g_pos += ggml_cuda_popc(gt);
        }
        if (emit_eq && t_pos < t_end) {
            const bool is_eq = valid && key == threshold;
            const ggml_cuda_thread_mask_t eq = ggml_cuda_ballot(is_eq);
            const int tie_pos = t_pos + ggml_cuda_popc(eq & mask_lt);
            if (is_eq && tie_pos < t_end) {
                row_dst[k - rank + tie_pos] = (int) col;
            }
            t_pos += ggml_cuda_popc(eq);
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_single_cta(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int NBINS = 1 << RADIX_BITS;
    static_assert(BLOCK_SIZE == NBINS, "BLOCK_SIZE must match NBINS");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = BLOCK_SIZE / warp_size;

    __shared__ int histogram[NBINS];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rank;
    __shared__ int warp_gt[nwarps];
    __shared__ int warp_eq[nwarps];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    uint32_t prefix = 0;
    uint32_t prefix_mask = 0;
    int rank = k;
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        histogram[tid] = 0;
        __syncthreads();

        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int bin = NBINS - 1;
            int r = rank;
            while (bin > 0 && histogram[bin] < r) {
                r -= histogram[bin--];
            }
            s_prefix = prefix | ((uint32_t) bin << shift);
            s_rank = r;
        }
        __syncthreads();

        prefix = s_prefix;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        rank = s_rank;
    }

    // greater elements precede ties; both emit deterministically in ascending column order
    const uint32_t threshold = prefix;
    const int gt_total = k - rank;
    const ggml_cuda_thread_mask_t mask_lt = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
    int g_base = 0;
    int t_base = 0;
    for (int base = 0; base < ncols; base += BLOCK_SIZE) {
        const int col = base + tid;
        const bool valid = col < ncols;
        const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0;
        const bool is_gt = valid && key > threshold;
        const bool is_eq = valid && key == threshold;
        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        const ggml_cuda_thread_mask_t eq_mask = ggml_cuda_ballot(is_eq);
        if (lane == 0) {
            warp_gt[warp] = ggml_cuda_popc(gt_mask);
            warp_eq[warp] = ggml_cuda_popc(eq_mask);
        }
        __syncthreads();

        int w_gt_off = 0;
        int w_eq_off = 0;
        int tile_gt = 0;
        int tile_eq = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c_gt = warp_gt[w];
            const int c_eq = warp_eq[w];
            if (w < warp) {
                w_gt_off += c_gt;
                w_eq_off += c_eq;
            }
            tile_gt += c_gt;
            tile_eq += c_eq;
        }
        if (is_gt) {
            row_dst[g_base + w_gt_off + ggml_cuda_popc(gt_mask & mask_lt)] = col;
        }
        if (is_eq) {
            const int eq_pos = t_base + w_eq_off + ggml_cuda_popc(eq_mask & mask_lt);
            if (eq_pos < rank) {
                row_dst[gt_total + eq_pos] = col;
            }
        }
        g_base += tile_gt;
        t_base += tile_eq;
        if (g_base >= gt_total && t_base >= rank) {
            break;
        }
        __syncthreads();
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    if (nrows <= 0 || ncols <= 0 || k <= 0) {
        return;
    }

    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;

    static const bool single_cta_enabled = std::getenv("GGML_CUDA_TOP_K_NO_SINGLE_CTA") == nullptr;
    if (single_cta_enabled && ncols <= 16384) {
        constexpr int64_t max_rows_per_launch = 65535;
        for (int64_t i = 0; i < nrows; i += max_rows_per_launch) {
            const int iter_nrows = (int) std::min(max_rows_per_launch, nrows - i);
            const ggml_cuda_kernel_launch_params launch_params(dim3((uint32_t) iter_nrows), dim3(BLOCK_SIZE), 0, stream);
            ggml_cuda_kernel_launch(top_k_radix_single_cta<BLOCK_SIZE, RADIX_BITS>, launch_params, src, dst, ncols, k);
            src += (size_t) ncols * iter_nrows;
            dst += (size_t) k     * iter_nrows;
        }
        return;
    }

    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<int> block_greater_alloc(pool, (size_t) chunk_nrows * blocks_per_row);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    int * block_greater = block_greater_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        const ggml_cuda_kernel_launch_params init_params(dim3((uint32_t) ((iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE)), dim3(BLOCK_SIZE), 0, stream);
        ggml_cuda_kernel_launch(top_k_radix_init, init_params, states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        const ggml_cuda_kernel_launch_params row_params(row_grid, dim3(BLOCK_SIZE), 0, stream);
        const ggml_cuda_kernel_launch_params select_params(dim3((uint32_t) iter_nrows), dim3(BLOCK_SIZE), 0, stream);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            ggml_cuda_kernel_launch(top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>, row_params,
                src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            ggml_cuda_kernel_launch(top_k_radix_select<BLOCK_SIZE, RADIX_BITS>, select_params,
                histograms, block_greater, states, blocks_per_row, shift);
        }

        ggml_cuda_kernel_launch(top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>, row_params,
            src, dst, histograms, block_greater, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
