#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "graph.cuh"
#include "ggml.h"
#include "quantize.cuh"
#include "topk-moe.cuh"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Process-lifetime storage: captured graphs retain the pointer across replays.
static constexpr unsigned int trace_words = 96*1024*1024/sizeof(unsigned int);
static unsigned int * expert_trace = nullptr;
static ggml_cuda_expert_feedback * feedback = nullptr;
static bool fuse_feedback = false;

ggml_cuda_expert_feedback * ggml_cuda_expert_feedback_get() {
    return feedback;
}

void ggml_cuda_expert_trace_init() {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaSetDevice(0));
    if (std::getenv("GGML_CUDA_EXPERT_TRACE")) {
        CUDA_CHECK(cudaMalloc((void **) &expert_trace, trace_words*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(expert_trace, 0, sizeof(unsigned int)));
    }
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (std::getenv("GGML_CUDA_EXPERT_PREDICTOR") && std::getenv("GGML_CUDA_QWEN4_EXPERT_CACHE")) {
        void * mapped = nullptr;
        if (cudaHostAlloc(&feedback, sizeof(*feedback), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&mapped, feedback, 0) == cudaSuccess && mapped == feedback) {
            *feedback = {};
            const char * fuse = std::getenv("GGML_CUDA_EXPERT_FUSE_FEEDBACK");
            fuse_feedback = fuse && std::atoi(fuse);
        } else {
            (void) cudaGetLastError();
            if (feedback) {
                cudaFreeHost(feedback);
                feedback = nullptr;
            }
            GGML_LOG_WARN("CUDA expert forecast allocation failed\n");
        }
    }
#endif
    CUDA_CHECK(cudaSetDevice(device));
}

// One record per router invocation. Keep the reservation in the replayed graph.
static __global__ void trace_routes(unsigned int * buf, const int * ids, int layer, int rows, const float * hidden = nullptr) {
    __shared__ unsigned int pos;
    const unsigned int words = 2 + (hidden ? 2048 : 2*rows);
    if (threadIdx.x == 0) {
        pos = atomicAdd(buf, words);
        if (pos > trace_words - 1 - words) {
            atomicExch(buf, trace_words);
        }
        if (pos <= trace_words - 1 - words) {
            buf[pos + 1] = hidden ? (0x80000000u | layer) : layer;
            buf[pos + 2] = rows;
        }
    }
    __syncthreads();
    if (pos > trace_words - 1 - words) {
        return;
    }
    if (hidden) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const float mean = (hidden[i] + hidden[i + 2048] + hidden[i + 4096] + hidden[i + 6144])*0.25f;
            buf[pos + 3 + i] = __float_as_uint(mean);
        }
        return;
    }
    for (int i = threadIdx.x; i < 2*rows; i += blockDim.x) {
        const int * src = ids + (i/2)*256 + (i%2)*4;
        buf[pos + 3 + i] = (unsigned) src[0] | ((unsigned) src[1] << 8) |
                          ((unsigned) src[2] << 16) | ((unsigned) src[3] << 24);
    }
}

static __global__ void forecast_routes(ggml_cuda_expert_feedback * out, const int * ids, int layer, int rows) {
    const int i = threadIdx.x;
    if (rows <= 8) {
        if (i < rows*8) {
            out->ids[layer][i/8][i%8] = ids[(i/8)*256 + i%8];
        }
        return;
    }
    __shared__ unsigned hits[256];
    hits[i] = 0;
    __syncthreads();
    for (int j = i; j < rows*8; j += 256) {
        const unsigned e = ids[(j/8)*256 + j%8];
        if (e < 256) {
            atomicAdd(hits + e, 1u);
        }
    }
    __syncthreads();
    out->prompt[layer][i] += hits[i];
}

static __global__ void forecast_hidden(float * out, const float * x) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    out[i] = (x[i] + x[i+2048] + x[i+4096] + x[i+6144])*0.25f;
}

static void record_routes(ggml_backend_cuda_context & ctx, const int * ids, int layer, int rows, bool fused = false) {
    if (!fused && feedback && unsigned(layer) < 40) {
        forecast_routes<<<1, 256, 0, ctx.stream()>>>(feedback, ids, layer, rows);
    }
    if (expert_trace) {
        trace_routes<<<1, 128, 0, ctx.stream()>>>(expert_trace, ids, layer, rows);
    }
}

void ggml_cuda_expert_trace_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if ((!expert_trace && !feedback) || ctx.device != 0) {
        return;
    }
    int layer;
    if (node->op == GGML_OP_ARGSORT && node->ne[0] == 256 && node->ne[1] > 0 && node->ne[1] <= 65536 && ggml_is_contiguous(node) &&
            sscanf(node->name, "ffn_moe_argsort-%d", &layer) == 1) {
        record_routes(ctx, (const int *) node->data, layer, node->ne[1]);
    } else if (node->op == GGML_OP_RMS_NORM && sscanf(node->name, "expert_hidden-%d", &layer) == 1) {
        const auto * x = node->src[0];
        if (x->type == GGML_TYPE_F32 && x->ne[0] == 2048 && x->ne[1] == 4 && ggml_is_contiguous(x)) {
            // The last prompt row or the verifier anchor, never a speculative future row.
            const auto * h = (const float *) x->data + (x->ne[2] > 8 ? x->ne[2] - 1 : 0)*8192;
            if (feedback && (layer == 13 || layer == 26) && x->ne[2] <= 8) {
                forecast_hidden<<<8, 256, 0, ctx.stream()>>>(feedback->hidden[layer == 26], h);
            }
            if (expert_trace) {
                trace_routes<<<1, 128, 0, ctx.stream()>>>(expert_trace, nullptr, layer, x->ne[2], h);
            }
        }
    }
}

void ggml_cuda_expert_trace_save() {
    static std::atomic<bool> saved{false};
    const char * path = std::getenv("GGML_CUDA_EXPERT_TRACE");
    if (!expert_trace || !path || saved.exchange(true)) {
        return;
    }
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned int words;
    CUDA_CHECK(cudaMemcpy(&words, expert_trace, sizeof(words), cudaMemcpyDeviceToHost));
    if (words && words < trace_words) {
        std::vector<unsigned int> data(words);
        CUDA_CHECK(cudaMemcpy(data.data(), expert_trace + 1, words*sizeof(unsigned int), cudaMemcpyDeviceToHost));
        FILE * file = fopen(path, "wbx");
        if (file) {
            const bool ok = fwrite(data.data(), sizeof(unsigned int), words, file) == words;
            if (fclose(file) != 0 || !ok) {
                GGML_LOG_ERROR("CUDA expert trace write failed\n");
            } else {
                GGML_LOG_INFO("CUDA expert trace: wrote %u words\n", words);
            }
        } else {
            GGML_LOG_ERROR("CUDA expert trace requires a new writable path\n");
        }
    } else {
        GGML_LOG_ERROR("CUDA expert trace empty or overflowed (%u words)\n", words);
    }
    CUDA_CHECK(cudaSetDevice(device));
}

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
    uint8_t (*routes)[8] = nullptr;
    int * route_map = nullptr;
    int * pairs = nullptr;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias, bool emit_routes = false, bool emit_map = false>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ uint32_t entry_bits[emit_map ? 2 : 1][emit_map ? 256 : 1];
    __shared__ int      pair_base[emit_map ? 256 : 1];
    __shared__ int      warp_ends[emit_map ? 8 : 1];

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if constexpr (!emit_map) {
        if (row >= n_rows) {
            return;
        }
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    if constexpr (emit_map) {
        const int tid = threadIdx.y * warp_size + threadIdx.x;
        entry_bits[0][tid] = 0u;
        entry_bits[1][tid] = 0u;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];
    [[maybe_unused]] uint8_t route = 0;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
            if constexpr (emit_routes || emit_map) {
                route = uint8_t(max_expert);
            }
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if constexpr (emit_map) {
        if (threadIdx.x < 8) {
            atomicOr(&entry_bits[threadIdx.y >> 2][route], 1u << (((threadIdx.y & 3) << 3) | threadIdx.x));
        }
    }

    if constexpr (emit_routes) {
        // The first eight lanes publish one contiguous row after the warp finishes selection.
        if (threadIdx.x < 8) {
            config.routes[row][threadIdx.x] = route;
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }

    if constexpr (emit_map) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        __syncthreads();
        const int tid = threadIdx.y * warp_size + threadIdx.x;
        const uint32_t lo = entry_bits[0][tid];
        const uint32_t hi = entry_bits[1][tid];
        const int count = __popc(lo) + __popc(hi);
        const int groups = (count + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        int prefix = groups;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const int previous = __shfl_up_sync(0xffffffffu, prefix, offset);
            if ((int) threadIdx.x >= offset) {
                prefix += previous;
            }
        }
        if (threadIdx.x == 31) {
            warp_ends[threadIdx.y] = prefix;
        }
        __syncthreads();

        int first = prefix - groups;
        int npairs = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            first += w < (int) threadIdx.y ? warp_ends[w] : 0;
            npairs += warp_ends[w];
        }
        pair_base[tid] = first;
        __syncthreads();

        if (threadIdx.x < 8) {
            const int entry_word = threadIdx.y >> 2;
            const int entry_bit = ((threadIdx.y & 3) << 3) | threadIdx.x;
            const int entry = (threadIdx.y << 3) | threadIdx.x;
            const uint32_t elo = entry_bits[0][route];
            const uint32_t ehi = entry_bits[1][route];
            const uint32_t before = (1u << entry_bit) - 1u;
            const int rank = entry_word == 0 ? __popc(elo & before) : __popc(elo) + __popc(ehi & before);
            const int pair_index = pair_base[route] + rank / MMQ_FEW_NCOLS;
            const int slot = rank % MMQ_FEW_NCOLS;
            int * pair = config.pairs + pair_index * MMQ_FEW_PAIR_INTS;
            pair[2 + slot] = entry;
            if (slot == 0) {
                pair[0] = route;
                pair[1] = min(__popc(elo) + __popc(ehi) - rank, MMQ_FEW_NCOLS);
            }
            config.route_map[entry] = pair_index * MMQ_FEW_NCOLS + slot;
        }
        if (npairs + tid < MMQ_FEW_ROUTE_MAX_ENTRIES) {
            config.pairs[(npairs + tid) * MMQ_FEW_PAIR_INTS + 1] = 0;
        }
#endif
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
            if (config.route_map) {
                GGML_ASSERT(n_rows == 8 && n_expert_used == 8 && warp_size == 32 && TOPK_MOE_ROWS_PER_BLOCK == 8);
                if (config.routes) {
                    ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias, true, true>, launch_params,
                        logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
                } else {
                    ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias, false, true>, launch_params,
                        logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
                }
                break;
            }
#endif
            if (config.routes) {
                ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias, true, false>, launch_params,
                    logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
                break;
            }
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias, false, false>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    int layer = -1;
    const bool record = (expert_trace || feedback) && ctx.device == 0 && n_experts == 256 && n_expert_used == 8 &&
                        n_rows > 0 && n_rows <= 65536 && sscanf(logits->name, "ffn_moe_logits-%d", &layer) == 1;
    if (record && fuse_feedback && n_rows <= 8 && unsigned(layer) < 40) {
        config.routes = feedback->ids[layer];
        static const bool stats = std::getenv("GGML_CUDA_EXPERT_STATS") != nullptr;
        if (stats) {
            static std::atomic<uint64_t> seen{0};
            const uint64_t bit = uint64_t(1) << layer;
            const uint64_t prior = seen.fetch_or(bit, std::memory_order_relaxed);
            if (!(prior & bit) && (prior | bit) == (uint64_t(1) << 40) - 1) {
                GGML_LOG_INFO("CUDA0 expert feedback fused into top-k for all 40 layers\n");
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    static const int route_mode = [] {
        const char * option = std::getenv("GGML_CUDA_MOE_ROUTE_MAP");
        return option ? std::atoi(option) : 0;
    }();
    auto & cache = ctx.mmq_few_src1_cache;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (route_mode == 3 && cc == GGML_CUDA_CC_AMPERE_GA10X && warp_size == 32 && TOPK_MOE_ROWS_PER_BLOCK == 8 &&
            n_experts == 256 && n_rows == 8 && n_expert_used == 8 &&
            ids->nb[0] == sizeof(int32_t) && ctx.curr_stream_no == 0 &&
            ctx.stream_context().concurrent_events.empty() && cache.dev_ptr) {
        static_assert(MMQ_FEW_ROUTE_MAX_ENTRIES == 64);
        static_assert((MMQ_FEW_ROUTE_MAX_ENTRIES * (MMQ_FEW_PAIR_INTS + 1)) * sizeof(int) <= cache.ROUTE_CAPACITY);
        config.route_map = reinterpret_cast<int *>(cache.dev_ptr + cache.CAPACITY / sizeof(int4));
        config.pairs = config.route_map + MMQ_FEW_ROUTE_MAX_ENTRIES;
        const size_t min_bytes = size_t(n_rows - 1) * ids->nb[1] + size_t(n_expert_used) * sizeof(int32_t);
        const int64_t si1 = ids->nb[1] / (int64_t) sizeof(int32_t);
        cache.set_routes_pending(ids, std::max(ggml_nbytes(ids), min_bytes), n_experts, n_expert_used, n_rows, si1, MMQ_FEW_ROUTE_MAX_ENTRIES);
    }
#endif

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
    if (record) {
        record_routes(ctx, ids_d, layer, n_rows, config.routes != nullptr);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
