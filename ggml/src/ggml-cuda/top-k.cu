#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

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
        int shift,
        int mask) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        histogram[b] = 0;
    }
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & mask], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        block_histograms[histogram_offset + b] = histogram[b];
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram_row(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ row_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift,
        int mask) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    const int active_bins   = mask + 1;
    __shared__ int histogram[NBINS];

    for (int b = tid; b < active_bins; b += BLOCK_SIZE) {
        histogram[b] = 0;
    }
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & mask], 1);
        }
    }
    __syncthreads();

    int * row_hist = row_histograms + (size_t) row * NBINS;
    for (int b = tid; b < active_bins; b += BLOCK_SIZE) {
        const int c = histogram[b];
        if (c != 0) {
            atomicAdd(&row_hist[b], c);
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select_row(
        int * __restrict__ row_histograms,
        top_k_radix_state * __restrict__ states,
        int shift,
        int mask) {
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = BLOCK_SIZE / warp_size;
    constexpr int chunk = NBINS / nwarps;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int active_bins = mask + 1;
    int * row_hist = row_histograms + (size_t) row * NBINS;
    __shared__ int warp_sums[nwarps];

    int wsum = 0;
    for (int b = warp * chunk + lane; b < (warp + 1) * chunk; b += warp_size) {
        if (b < active_bins) {
            wsum += row_hist[b];
        }
    }
    wsum = warp_reduce_sum<warp_size>(wsum);
    if (lane == 0) {
        warp_sums[warp] = wsum;
    }
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int w = nwarps - 1;
        while (w > 0 && warp_sums[w] < state.rank) {
            state.rank -= warp_sums[w--];
        }
        int bin = (w + 1) * chunk - 1;
        if (bin >= active_bins) {
            bin = active_bins - 1;
        }
        while (bin > 0 && row_hist[bin] < state.rank) {
            state.rank -= row_hist[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) mask << shift;
        states[row] = state;
    }
    __syncthreads();

    // Clear for the next pass so no separate cudaMemsetAsync is needed.
    for (int b = tid; b < active_bins; b += BLOCK_SIZE) {
        row_hist[b] = 0;
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_count_blocks(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_greater,
        int * __restrict__ block_ties,
        int ncols,
        int block_cols,
        int blocks_per_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = BLOCK_SIZE / warp_size;
    __shared__ int warp_gt[nwarps];
    __shared__ int warp_eq[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    const uint32_t threshold = states[row].prefix;

    int gt = 0;
    int eq = 0;
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        gt += (key > threshold);
        eq += (key == threshold);
    }
    gt = warp_reduce_sum<warp_size>(gt);
    eq = warp_reduce_sum<warp_size>(eq);
    if (lane == 0) {
        warp_gt[warp] = gt;
        warp_eq[warp] = eq;
    }
    __syncthreads();
    if (tid == 0) {
        int sum_gt = 0;
        int sum_eq = 0;
        for (int w = 0; w < nwarps; ++w) {
            sum_gt += warp_gt[w];
            sum_eq += warp_eq[w];
        }
        const size_t idx = (size_t) row * blocks_per_row + row_block;
        block_greater[idx] = sum_gt;
        block_ties[idx] = sum_eq;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        int * __restrict__ block_greater,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift,
        int mask) {
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int active_bins = mask + 1;
    __shared__ int histogram[NBINS];
    __shared__ int chosen_bin;

    for (int b = tid; b < active_bins; b += BLOCK_SIZE) {
        int count = 0;
        for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
            const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
            count += block_histograms[offset + b];
        }
        histogram[b] = count;
    }
    for (int b = active_bins + tid; b < NBINS; b += BLOCK_SIZE) {
        histogram[b] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = active_bins - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        chosen_bin = bin;
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) mask << shift;
        states[row] = state;
    }
    __syncthreads();

    // track per-block counts strictly above the threshold so gather needs no atomics
    const int win = chosen_bin;
    const bool first_pass = (shift + RADIX_BITS >= 32);
    for (int b = warp; b < blocks_per_row; b += nwarps) {
        const int * row_hist = block_histograms + ((size_t) row * blocks_per_row + b) * NBINS;
        int g = 0;
        for (int bin = win + 1 + lane; bin < active_bins; bin += warp_size) {
            g += row_hist[bin];
        }
        g = warp_reduce_sum<warp_size>(g);
        if (lane == 0) {
            const size_t idx = (size_t) row * blocks_per_row + b;
            block_greater[idx] = (first_pass ? 0 : block_greater[idx]) + g;
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, int CACHE_ITERS, bool FLAT_TIES = false>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const int * __restrict__ block_greater,
        const top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row,
        int last_mask) {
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
    const top_k_radix_state state = states[row];
    const uint32_t threshold = state.prefix;
    const int rank = state.rank;

    // greater elements precede ties; both emit deterministically in ascending column order
    const int * row_greater = block_greater + (size_t) row * blocks_per_row;
    const int ties_stride = FLAT_TIES ? 1 : NBINS;
    const int * block_ties = FLAT_TIES
        ? (block_histograms + (size_t) row * blocks_per_row)
        : (block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (uint32_t) last_mask));
    const int my_greater = row_greater[row_block];
    const int my_ties = block_ties[row_block * ties_stride];
    int g_pos = 0;
    int t_pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        g_pos += row_greater[b];
        t_pos += block_ties[b * ties_stride];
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
    [[maybe_unused]] uint32_t cached_keys[CACHE_ITERS > 0 ? CACHE_ITERS : 1];
    if constexpr (CACHE_ITERS > 0) {
        for (int it = 0; it < CACHE_ITERS; ++it) {
            const int64_t col = warp_begin + (int64_t) it * warp_size + lane;
            if (col < warp_end) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                cached_keys[it] = key;
                if (my_greater > 0 && key > threshold) {
                    ngreater++;
                } else if (do_ties && key == threshold) {
                    nties++;
                }
            } else {
                cached_keys[it] = 0;
            }
        }
    } else {
        for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if (my_greater > 0 && key > threshold) {
                ngreater++;
            } else if (do_ties && key == threshold) {
                nties++;
            }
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
    if constexpr (CACHE_ITERS > 0) {
        for (int it = 0; it < CACHE_ITERS && ((emit_gt && g_pos < g_end) || (emit_eq && t_pos < t_end)); ++it) {
            const int64_t col = warp_begin + (int64_t) it * warp_size + lane;
            const bool valid = col < warp_end;
            const uint32_t key = cached_keys[it];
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
    } else {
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
}

template<int RADIX_BITS>
static void top_k_radix_launch_row(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS = 1 << RADIX_BITS;
    static const bool no_cache_gather = std::getenv("GGML_CUDA_TOP_K_NO_CACHE_GATHER") != nullptr;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nwarps = BLOCK_SIZE / warp_size;

    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);
    const int warp_cols = block_cols / nwarps;

    // One 2048-bin histogram per row stays in L2 instead of blocks_per_row copies in DRAM.
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) NBINS * sizeof(int), nrows);
    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> row_hist_alloc(pool, (size_t) chunk_nrows * NBINS);
    ggml_cuda_pool_alloc<int> block_greater_alloc(pool, (size_t) chunk_nrows * blocks_per_row);
    ggml_cuda_pool_alloc<int> block_ties_alloc(pool, (size_t) chunk_nrows * blocks_per_row);
    top_k_radix_state * states = states_alloc.get();
    int * row_hist = row_hist_alloc.get();
    int * block_greater = block_greater_alloc.get();
    int * block_ties = block_ties_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);
        CUDA_CHECK(cudaMemsetAsync(row_hist, 0, (size_t) iter_nrows * NBINS * sizeof(int), stream));
        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; ; shift -= RADIX_BITS) {
            const int cur_shift = shift < 0 ? 0 : shift;
            const int cur_bits = shift < 0 ? (RADIX_BITS + shift) : RADIX_BITS;
            const int mask = (1 << cur_bits) - 1;
            top_k_radix_histogram_row<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, row_hist, ncols, block_cols, blocks_per_row, cur_shift, mask);
            top_k_radix_select_row<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(row_hist, states, cur_shift, mask);
            if (cur_shift == 0) {
                break;
            }
        }

        top_k_radix_count_blocks<BLOCK_SIZE>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, block_greater, block_ties, ncols, block_cols, blocks_per_row);

        if (!no_cache_gather && warp_cols <= 4 * warp_size) {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, 4, true>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, block_ties, block_greater, states, ncols, block_cols, k, blocks_per_row, 0);
        } else if (!no_cache_gather && warp_cols <= 8 * warp_size) {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, 8, true>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, block_ties, block_greater, states, ncols, block_cols, k, blocks_per_row, 0);
        } else {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, 0, true>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, block_ties, block_greater, states, ncols, block_cols, k, blocks_per_row, 0);
        }

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

template<int RADIX_BITS>
static void top_k_radix_launch(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS = 1 << RADIX_BITS;
    static const bool no_cache_gather = std::getenv("GGML_CUDA_TOP_K_NO_CACHE_GATHER") != nullptr;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int nwarps = BLOCK_SIZE / warp_size;

    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);
    const int warp_cols = block_cols / nwarps;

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

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        int last_mask = NBINS - 1;
        for (int shift = 32 - RADIX_BITS; ; shift -= RADIX_BITS) {
            const int cur_shift = shift < 0 ? 0 : shift;
            const int cur_bits = shift < 0 ? (RADIX_BITS + shift) : RADIX_BITS;
            const int mask = (1 << cur_bits) - 1;
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, cur_shift, mask);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, block_greater, states, blocks_per_row, cur_shift, mask);
            last_mask = mask;
            if (cur_shift == 0) {
                break;
            }
        }

        if (!no_cache_gather && warp_cols <= 4 * warp_size) {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, 4, false>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, block_greater, states, ncols, block_cols, k, blocks_per_row, last_mask);
        } else if (!no_cache_gather && warp_cols <= 8 * warp_size) {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, 8, false>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, block_greater, states, ncols, block_cols, k, blocks_per_row, last_mask);
        } else {
            top_k_radix_gather<BLOCK_SIZE, RADIX_BITS, 0, false>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, block_greater, states, ncols, block_cols, k, blocks_per_row, last_mask);
        }

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    static const bool force_radix8 = std::getenv("GGML_CUDA_TOP_K_RADIX8") != nullptr;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!force_radix8 && ncols >= 16384 && nrows >= 16) {
        top_k_radix_launch_row<11>(pool, src, dst, ncols, nrows, k, stream);
        return;
    }
#else
    (void) force_radix8;
#endif
    top_k_radix_launch<8>(pool, src, dst, ncols, nrows, k, stream);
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
