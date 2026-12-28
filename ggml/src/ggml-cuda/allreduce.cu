#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "allreduce.cuh"
#include <atomic>

static std::atomic<bool> ggml_cuda_ar_peer_slots_enabled{false};

void ggml_cuda_ar_set_peer_slots(bool enabled) {
    ggml_cuda_ar_peer_slots_enabled.store(enabled, std::memory_order_relaxed);
}

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// Volta+ CUDA uses PTX release/relaxed-poll/single-acquire; HIP/MUSA and older
// CUDA keep the volatile + system fence path.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.b32 [%0], %1;" :: "l"(p), "r"(token) : "memory");
#else
    *(volatile int *)p = token;
#endif
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get_relaxed(const int * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    int token;
    asm volatile("ld.relaxed.sys.global.b32 %0, [%1];" : "=r"(token) : "l"(const_cast<int *>(p)));
    return token;
#else
    return *(const volatile int *)p;
#endif
}
static __device__ __forceinline__ void ggml_cuda_ar_signal_acquire(const int * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    int token;
    asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(token) : "l"(const_cast<int *>(p)) : "memory");
    (void) token;
#else
    (void) p;
#endif
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
struct ggml_cuda_ar_post {
    const float * residual = nullptr;
    const float * gate = nullptr;
    int width = 0;
    uint3 width_div = {};
    int streams = 0;
    int gate_count = 0;
    int gate_stride = 0;
    bool residual_first = false;
    bool gate_chain = false;
    bool vectorized = false;
};

static ggml_cuda_ar_post ggml_cuda_ar_make_post(
        const ggml_tensor * tensor, const ggml_tensor * post_op, bool has_gate_chain, bool use_bf16) {
    ggml_cuda_ar_post post;
    if (post_op->op == GGML_OP_DSV4_HC_POST) {
        const ggml_tensor * gate = post_op->src[2];
        if (has_gate_chain) {
            gate = gate->src[0]->src[0];
        }
        post.residual = static_cast<const float *>(post_op->src[1]->data);
        post.gate = static_cast<const float *>(gate->data);
        post.width = tensor->ne[0];
        post.width_div = init_fastdiv_values(post.width);
        post.streams = post_op->ne[1];
        post.gate_count = post_op->ne[1] * post_op->ne[2];
        post.gate_stride = gate->nb[1] / sizeof(float);
        post.gate_chain = has_gate_chain;
        const int vector_width = use_bf16 ? 8 : 4;
        post.vectorized = post.width % vector_width == 0 &&
            ((reinterpret_cast<uintptr_t>(post_op->data) | reinterpret_cast<uintptr_t>(post.residual)) & 15) == 0;
    } else {
        post.residual_first = post_op->src[1] == tensor;
        post.residual = static_cast<const float *>(post_op->src[post.residual_first ? 0 : 1]->data);
    }
    return post;
}

template <typename T_dst, int post_mode>
static __device__ __forceinline__ void ggml_cuda_ar_store(
        T_dst * dst, const ggml_cuda_ar_post & post, const float * gates, int i, float sum) {
    if constexpr (post_mode == 2) {
        const uint2 coord = fast_div_modulo(i, post.width_div);
        for (int s = 0; s < post.streams; ++s) {
            const int slot = coord.x * post.streams + s;
            const int j = slot * post.width + coord.y;
            float value = sum * gates[slot];
            value += post.residual[j];
            dst[j] = value;
        }
    } else {
        if constexpr (post_mode == 1) {
            const float value = post.residual[i];
            sum = post.residual_first ? value + sum : sum + value;
        }
        dst[i] = ggml_cuda_cast<T_dst>(sum);
    }
}

template <typename T_dst, int post_mode, typename T_wire, int n>
static __device__ __forceinline__ void ggml_cuda_ar_store_vector(
        T_dst * dst, const ggml_cuda_ar_post & post, const float * gates, int off,
        const T_wire (&low)[n], const T_wire (&peer)[n]) {
    if constexpr (post_mode == 2 && n % 4 == 0) {
        if (post.vectorized) {
            float sums[n];
            #pragma unroll
            for (int k = 0; k < n; ++k) {
                sums[k] = ggml_cuda_cast<float>(low[k]) + ggml_cuda_cast<float>(peer[k]);
            }
            const uint2 coord = fast_div_modulo(off, post.width_div);
            for (int s = 0; s < post.streams; ++s) {
                const int slot = coord.x * post.streams + s;
                const int row = slot * post.width + coord.y;
                const float gate = gates[slot];
                #pragma unroll
                for (int k = 0; k < n; k += 4) {
                    float values[4];
                    ggml_cuda_memcpy_1<sizeof(values)>(values, post.residual + row + k);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        values[j] = sums[k + j] * gate + values[j];
                    }
                    ggml_cuda_memcpy_1<sizeof(values)>(dst + row + k, values);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int k = 0; k < n; ++k) {
        ggml_cuda_ar_store<T_dst, post_mode>(dst, post, gates, off + k,
            ggml_cuda_cast<float>(low[k]) + ggml_cuda_cast<float>(peer[k]));
    }
}

template <typename T_dst, typename T_wire, int post_mode = 0>
static __device__ __forceinline__ void ggml_cuda_ar_kernel_body(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token,
        ggml_cuda_ar_post           post = {}) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;
    T_wire wire_low[ELEMS_PER_VEC];
    T_wire tail_low = T_wire();
    const bool cache_low = count_vec <= gnt;

    __shared__ float gates[post_mode == 2 ? GGML_CUDA_AR_MAX_HC_GATES : 1];
    if constexpr (post_mode == 2) {
        if (tid < post.gate_count) {
            const float g = post.gate[(tid / post.streams)*post.gate_stride + tid % post.streams];
            gates[tid] = post.gate_chain ? 2.0f * (1.0f / (1.0f + expf(-g))) : g;
        }
    }

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        if (cache_low) {
            if (gtid < count_vec) {
                const int off = gtid * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire_low[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                }
                ggml_cuda_memcpy_1<sizeof(wire_low)>(&host_mine[off], wire_low);
            }
        } else {
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                T_wire wire[ELEMS_PER_VEC];
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                }
                ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
            }
        }
        if (bid == 0 && tid < count - tail) {
            tail_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            host_mine[tail + tid] = tail_low;
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
        __threadfence_system(); // make our signal visible system-wide
#endif

        while (ggml_cuda_ar_signal_get_relaxed(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
        ggml_cuda_ar_signal_acquire(other_slot);
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    __threadfence_system();
#endif

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        if (cache_low) {
            if (gtid < count_vec) {
                const int off = gtid * ELEMS_PER_VEC;
                T_wire wire[ELEMS_PER_VEC];
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
                ggml_cuda_ar_store_vector<T_dst, post_mode>(recvbuf, post, gates, off, wire_low, wire);
            }
        } else {
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                T_wire wire[ELEMS_PER_VEC];
                T_wire low[ELEMS_PER_VEC];
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    low[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                }
                ggml_cuda_ar_store_vector<T_dst, post_mode>(recvbuf, post, gates, off, low, wire);
            }
        }
        if (bid == 0 && tid < count - tail) {
            ggml_cuda_ar_store<T_dst, post_mode>(recvbuf, post, gates, tail + tid,
                ggml_cuda_cast<float>(tail_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {
    ggml_cuda_ar_kernel_body<T_dst, T_wire>(
        sendbuf, recvbuf, host_mine, host_other, count, arrival_mine, arrival_other, token);
}

// Capture-safe variant: advances per-block token on device so CUDA graph captures stay static.
template <typename T_dst, typename T_wire, int post_mode = 0>
static __global__ void ggml_cuda_ar_capture_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ stage_mine_base,
        const T_wire * __restrict__ stage_other_base,
        size_t                      slot_stride_elems,
        int                         count,
        int *                       arrival_mine_base,
        int *                       arrival_other_base,
        int *                       token_mine_base,
        ggml_cuda_ar_post           post) {
    constexpr int ARRIVAL_INTS = (int) (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    constexpr int BLOCK_ARRIVAL_INTS = GGML_CUDA_AR_KERNEL_BLOCKS * ARRIVAL_INTS;

    __shared__ int s_token;
    if (threadIdx.x == 0) {
        int * tok_ptr = token_mine_base + blockIdx.x * ARRIVAL_INTS;
        const int next_tok = (int) ((unsigned int) (*tok_ptr) + 1u);
        *tok_ptr = next_tok;
        s_token = next_tok;
    }
    __syncthreads();

    const int token = s_token;
    const int slot  = token & 1;

    ggml_cuda_ar_kernel_body<T_dst, T_wire, post_mode>(
        sendbuf,
        recvbuf,
        stage_mine_base + (size_t) slot * slot_stride_elems,
        stage_other_base + (size_t) slot * slot_stride_elems,
        count,
        arrival_mine_base + (size_t) slot * BLOCK_ARRIVAL_INTS,
        arrival_other_base + (size_t) slot * BLOCK_ARRIVAL_INTS,
        token, post);
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// Give up well before the 2 s Windows GPU timeout.
static constexpr long long GGML_CUDA_AR_POLL_LIMIT_CLOCKS = 2000000000LL;

// Waits for the peer's signal. After a timeout, later waits return at once.
static __device__ __forceinline__ bool ggml_cuda_ar_ready_wait(const int * ready, int * dev_failed, int * host_failed) {
    const long long start = clock64();
    while (ggml_cuda_ar_signal_get_relaxed(ready) == 0) {
        if (*(volatile int *) dev_failed != 0) {
            return false;
        }
        if (clock64() - start > GGML_CUDA_AR_POLL_LIMIT_CLOCKS) {
            *(volatile int *) dev_failed  = 1;
            *(volatile int *) host_failed = 1;
            return false;
        }
    }
    ggml_cuda_ar_signal_acquire(ready);
    return true;
}

struct ggml_cuda_ar_wait_args {
    int * ready       = nullptr;
    int * dev_failed  = nullptr;
    int * host_failed = nullptr;
    int * counter     = nullptr;
};

template <bool do_wait, bool reuse_local = false>
static __global__ void ggml_cuda_ar_add_f32_bf16_vec8_kernel(
        float             * __restrict__ dst,
        const nv_bfloat16 * __restrict__ src,
        int count8,
        ggml_cuda_ar_wait_args wait,
        const uint4 * __restrict__ local = nullptr) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] uint4 cached;
    if constexpr (reuse_local) {
        if (tid < count8) {
            cached = local[tid];
        }
    }
    if constexpr (do_wait) {
        if (threadIdx.x == 0) {
            ggml_cuda_ar_ready_wait(wait.ready, wait.dev_failed, wait.host_failed);
            __threadfence();
            // the last block rearms the signal, all others have seen it
            if (atomicAdd(wait.counter, 1) == (int) gridDim.x - 1) {
                *(volatile int *) wait.counter = 0;
                *(volatile int *) wait.ready   = 0;
            }
        }
        __syncthreads();
    }
    const int nt  = gridDim.x * blockDim.x;
    float4 * dst4 = reinterpret_cast<float4 *>(dst);
    const uint4 * src8 = reinterpret_cast<const uint4 *>(src);
    for (int i = tid; i < count8; i += nt) {
        const uint4 s = src8[i];
        const __nv_bfloat162 s0 = *reinterpret_cast<const __nv_bfloat162 *>(&s.x);
        const __nv_bfloat162 s1 = *reinterpret_cast<const __nv_bfloat162 *>(&s.y);
        const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162 *>(&s.z);
        const __nv_bfloat162 s3 = *reinterpret_cast<const __nv_bfloat162 *>(&s.w);

        const float2 sf0 = __bfloat1622float2(s0);
        const float2 sf1 = __bfloat1622float2(s1);
        const float2 sf2 = __bfloat1622float2(s2);
        const float2 sf3 = __bfloat1622float2(s3);

        float4 d0, d1;
        if constexpr (reuse_local) {
            // The outbound buffer already holds the local values rounded to BF16.
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&cached.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&cached.y));
            const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&cached.z));
            const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&cached.w));
            d0 = make_float4(a.x + sf0.x, a.y + sf0.y, b.x + sf1.x, b.y + sf1.y);
            d1 = make_float4(c.x + sf2.x, c.y + sf2.y, d.x + sf3.x, d.y + sf3.y);
        } else {
            d0 = dst4[2 * i + 0];
            d1 = dst4[2 * i + 1];
            d0.x = __bfloat162float(__float2bfloat16(d0.x)) + sf0.x;
            d0.y = __bfloat162float(__float2bfloat16(d0.y)) + sf0.y;
            d0.z = __bfloat162float(__float2bfloat16(d0.z)) + sf1.x;
            d0.w = __bfloat162float(__float2bfloat16(d0.w)) + sf1.y;
            d1.x = __bfloat162float(__float2bfloat16(d1.x)) + sf2.x;
            d1.y = __bfloat162float(__float2bfloat16(d1.y)) + sf2.y;
            d1.z = __bfloat162float(__float2bfloat16(d1.z)) + sf3.x;
            d1.w = __bfloat162float(__float2bfloat16(d1.w)) + sf3.y;
        }
        dst4[2 * i + 0] = d0;
        dst4[2 * i + 1] = d1;
    }
}

static bool ggml_cuda_ar_can_vec8(const void * dst, const void * src, int64_t ne) {
    const uintptr_t align = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    return (align & 15) == 0 && (ne & 7) == 0;
}

// wait: needs ggml_cuda_ar_can_vec8
static void ggml_cuda_ar_launch_add_f32_bf16(
        float * dst, const nv_bfloat16 * src, int64_t ne, cudaStream_t stream, const ggml_cuda_ar_wait_args * wait, const uint4 * local) {
    if (ggml_cuda_ar_can_vec8(dst, src, ne)) {
        const int count8 = (int) (ne >> 3);
        constexpr int threads = 128;
        const int blocks = std::min<int>((count8 + threads - 1) / threads, 1024);
        // The cached vector is valid for one iteration per thread.
        if (wait && local && blocks*threads >= count8) {
            ggml_cuda_ar_add_f32_bf16_vec8_kernel<true, true><<<blocks, threads, 0, stream>>>(dst, src, count8, *wait, local);
        } else if (wait) {
            ggml_cuda_ar_add_f32_bf16_vec8_kernel<true><<<blocks, threads, 0, stream>>>(dst, src, count8, *wait);
        } else {
            ggml_cuda_ar_add_f32_bf16_vec8_kernel<false><<<blocks, threads, 0, stream>>>(dst, src, count8, {});
        }
    } else {
        GGML_ASSERT(!wait);
        constexpr int threads = 256;
        const int blocks = std::min<int>((int) ((ne + threads - 1) / threads), 1024);
        ggml_cuda_ar_add_kernel<float, nv_bfloat16><<<blocks, threads, 0, stream>>>(dst, src, (int) ne);
    }
}

static __global__ void ggml_cuda_ar_ready_signal_kernel(int * ready) {
    ggml_cuda_ar_signal_set(ready, 1);
}

// Waits for the peer's signal and rearms it.
static __global__ void ggml_cuda_ar_ready_wait_kernel(int * ready, int * dev_failed, int * host_failed) {
    if (ggml_cuda_ar_ready_wait(ready, dev_failed, host_failed)) {
        *(volatile int *) ready = 0;
    }
}

template <typename T_wire, int post_mode>
static __global__ void ggml_cuda_ar_add_post_kernel(
        const float * local, const T_wire * peer, float * dst, int count, ggml_cuda_ar_post post) {
    __shared__ float gates[post_mode == 2 ? GGML_CUDA_AR_MAX_HC_GATES : 1];
    if constexpr (post_mode == 2) {
        const int slot = threadIdx.x;
        if (slot < post.gate_count) {
            const float gate = post.gate[(slot / post.streams) * post.gate_stride + slot % post.streams];
            gates[slot] = post.gate_chain ? 2.0f * (1.0f / (1.0f + expf(-gate))) : gate;
        }
        __syncthreads();
    }

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += stride) {
        const auto local_wire = ggml_cuda_cast<T_wire>(local[i]);
        const float sum = ggml_cuda_cast<float>(local_wire) + ggml_cuda_cast<float>(peer[i]);
        ggml_cuda_ar_store<float, post_mode>(dst, post, gates, i, sum);
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Set by the device when a peer wait times out. The buffer is kept until the process exits.
static int * ggml_cuda_ar_poll_failed = nullptr;

static std::atomic<bool> ggml_cuda_ar_poll_recover{false};  // the application checks ggml_cuda_ar_poll_failures()
static std::atomic<bool> ggml_cuda_ar_poll_disabled{false}; // set by the first timeout
static std::atomic<int>  ggml_cuda_ar_poll_n_failures{0};

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB
static constexpr size_t GGML_CUDA_AR_GRAPH_SCRATCH_BYTES = 4 * 1024 * 1024;
// One BF16 Muse verifier block per slot. Smaller Qwen blocks use the same stride.
static constexpr size_t GGML_CUDA_AR_SLOT_BYTES = 6656 * 16 * sizeof(nv_bfloat16);

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;
    uint64_t sync_interval;  // 0 = async (no host sync), 1 = sync every AR, N > 1 = sync every N ARs
    bool     use_events;
    bool     flush_streams;  // call non-blocking cudaStreamQuery after chunked AR launch
    bool     peer_ok;      // direct GPU<->GPU copies (NVLink or PCIe P2P) available; skips host staging
    bool     slot_ker_valid[GGML_CUDA_AR_POOL_SIZE];

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    uint8_t *                 peer_buf[GGML_CUDA_MAX_DEVICES];   // peer-accessible device staging (chunked kernel)
    int  *                    peer_arrival[GGML_CUDA_MAX_DEVICES]; // peer-accessible device arrival ring
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];
    cudaEvent_t              periodic_sync[GGML_CUDA_MAX_DEVICES];
    bool                     periodic_sync_valid;

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // Disjoint resources for CUDA-graph-captured AllReduce so eager warmup never collides.
    bool                      capture_ready = false;
    uint8_t *                 graph_scratch[2];
    bool                      gather_slots;
    size_t                    graph_peer_read_bytes;
    bool                      graph_pingpong;
    bool                      graph_peer_slots;
    uint8_t *                 graph_outbound[2];
    cudaEvent_t               graph_outbound_consumed[2][2];
    uint64_t                  graph_peer_poll; // polled reductions after each event-ordered one, 0 disables
    int *                     graph_ready[2]; // one cache line per outbound slot, the failure flag and the block counter
    cudaEvent_t               graph_edge[2];
    cudaEvent_t               graph_consumed[2];
    cudaEvent_t               graph_boundary[2];
    uint8_t *                 capture_peer_buf[GGML_CUDA_MAX_DEVICES];
    int *                     capture_peer_arrival[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_host_mapping capture_host_buf[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_host_mapping capture_arrival;
    int *                     capture_token_dev[GGML_CUDA_MAX_DEVICES];
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static int * ggml_cuda_ar_peer_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset_ints = ((size_t) slot * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE) / sizeof(int);
    return p->peer_arrival[rank] + offset_ints;
}

static int * ggml_cuda_ar_capture_arrival_ptr(const ggml_cuda_ar_pipeline * p, int rank) {
    const size_t offset = (size_t) rank * GGML_CUDA_AR_POOL_SIZE *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->capture_arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int      slot;
    int      token;
    uint64_t call_id;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (p->sync_interval == 1) {
        if (pool_lapped && p->slot_ker_valid[slot]) {
            for (int i = 0; i < p->n_devices; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
            }
            p->slot_ker_valid[slot] = false;
        }
    } else if (p->sync_interval > 1 && (p->call_count % p->sync_interval) == 0 && p->periodic_sync_valid) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->periodic_sync[i]));
        }
    }

    return { slot, (int) p->call_count, p->call_count };
}

static void ggml_cuda_ar_record_done(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, int slot, uint64_t call_id) {
    if (p->sync_interval == 1) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx->stream()));
        }
        p->slot_ker_valid[slot] = true;
    } else if (p->sync_interval > 1 && (call_id % p->sync_interval) == 0) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            CUDA_CHECK(cudaEventRecord(p->periodic_sync[i], cuda_ctx->stream()));
        }
        p->periodic_sync_valid = true;
    }
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    p->graph_peer_read_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_GRAPH_PEER_READ_BYTES", 0);
    p->graph_peer_slots = ggml_cuda_ar_peer_slots_enabled.load(std::memory_order_relaxed);
    p->graph_peer_poll = p->graph_peer_slots ? ggml_cuda_ar_env_u64("GGML_CUDA_AR_PEER_POLL", 0) : 0;
    p->graph_pingpong = ggml_cuda_ar_env_u64("GGML_CUDA_AR_GRAPH_PINGPONG", 1) != 0 &&
                        p->copy_threshold > 0 && p->copy_threshold <= GGML_CUDA_AR_GRAPH_SCRATCH_BYTES/2 &&
                        p->graph_peer_read_bytes == 0;
    p->sync_interval    = ggml_cuda_ar_env_u64("GGML_CUDA_AR_SYNC_INTERVAL", 0);
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    p->use_events       = true;
#endif
    p->flush_streams    = ggml_cuda_ar_env_u64("GGML_CUDA_AR_FLUSH", 0) != 0;
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Direct peer path: each GPU pushes its contribution straight into the
    // other's dev_tmp over NVLink / PCIe P2P.  Set GGML_CUDA_AR_P2P=0 to disable.
    // Windows uses this for all sizes. Other platforms use it above the copy threshold.
    // Virtual devices share a physical GPU, so peer copies make no sense there.
    p->peer_ok = ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P", 1) != 0 &&
                 ggml_cuda_info().device_count == ggml_cuda_info().physical_device_count;
    for (size_t i = 0; i < n_devices && p->peer_ok; ++i) {
        int can_access = 0;
        ggml_cuda_set_device(devices[i]);
        if (cudaDeviceCanAccessPeer(&can_access, devices[i], devices[1 - i]) != cudaSuccess || !can_access) {
            p->peer_ok = false;
            break;
        }
        const cudaError_t rc = cudaDeviceEnablePeerAccess(devices[1 - i], 0);
        if (rc != cudaSuccess && rc != cudaErrorPeerAccessAlreadyEnabled) {
            p->peer_ok = false;
        }
    }
    (void) cudaGetLastError(); // clear sticky error from a failed probe
    GGML_LOG_INFO("%s: direct peer copies %s\n", __func__, p->peer_ok ? "enabled" : "unavailable, staging via host memory");

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->periodic_sync[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for periodic_sync failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    if (p->peer_ok) {
        const size_t peer_arrival_bytes =
            (size_t) GGML_CUDA_AR_POOL_SIZE * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        bool peer_alloc_ok = true;
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->peer_buf[i]), host_buf_total) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&p->peer_arrival[i]), peer_arrival_bytes) != cudaSuccess ||
                cudaMemset(p->peer_arrival[i], 0, peer_arrival_bytes) != cudaSuccess) {
                peer_alloc_ok = false;
                break;
            }
        }
        if (!peer_alloc_ok) {
            (void) cudaGetLastError();
            for (size_t i = 0; i < n_devices; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                if (p->peer_buf[i]) {
                    CUDA_CHECK(cudaFree(p->peer_buf[i]));
                    p->peer_buf[i] = nullptr;
                }
                if (p->peer_arrival[i]) {
                    CUDA_CHECK(cudaFree(p->peer_arrival[i]));
                    p->peer_arrival[i] = nullptr;
                }
            }
            p->peer_ok = false;
        }
    }

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU, sync_interval=%llu, flush=%d\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20,
                  (unsigned long long) p->sync_interval, p->flush_streams ? 1 : 0);

    return p;
}

static void ggml_cuda_ar_free_capture_resources(ggml_cuda_ar_pipeline * p) {
    for (int i = 0; i < p->n_devices; ++i) {
        p->capture_host_buf[i].free();
        if (p->capture_peer_buf[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->capture_peer_buf[i]));
            p->capture_peer_buf[i] = nullptr;
        }
        if (p->capture_peer_arrival[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->capture_peer_arrival[i]));
            p->capture_peer_arrival[i] = nullptr;
        }
        if (p->capture_token_dev[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->capture_token_dev[i]));
            p->capture_token_dev[i] = nullptr;
        }
    }
    p->capture_arrival.free();
    p->capture_ready = false;
}

static void ggml_cuda_ar_free_graph_events(ggml_cuda_ar_pipeline * p) {
    for (int j = 0; j < 2; ++j) {
        ggml_cuda_set_device(p->devices[j]);
        for (auto * event : { &p->graph_edge[j], &p->graph_consumed[j], &p->graph_boundary[j] }) {
            if (*event) {
                CUDA_CHECK(cudaEventDestroy(*event));
                *event = nullptr;
            }
        }
        for (auto & event : p->graph_outbound_consumed[j]) {
            if (event) {
                CUDA_CHECK(cudaEventDestroy(event));
                event = nullptr;
            }
        }
        if (p->graph_outbound[j]) {
            CUDA_CHECK(cudaFree(p->graph_outbound[j]));
            p->graph_outbound[j] = nullptr;
        }
        if (p->graph_ready[j]) {
            CUDA_CHECK(cudaFree(p->graph_ready[j]));
            p->graph_ready[j] = nullptr;
        }
        if (p->graph_scratch[j]) {
            CUDA_CHECK(cudaFree(p->graph_scratch[j]));
            p->graph_scratch[j] = nullptr;
        }
    }
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        if (p->peer_buf[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->peer_buf[i]));
        }
        if (p->peer_arrival[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->peer_arrival[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->periodic_sync[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->periodic_sync[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    ggml_cuda_ar_free_capture_resources(p);
    ggml_cuda_ar_free_graph_events(p);
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Peer variant of copy_impl: GPU i pushes src_buf[i] directly into dev_tmp[peer]
// with one cudaMemcpyPeerAsync (no host staging), then each GPU adds dev_tmp
// into dst_buf on its compute stream.  dev_tmp is cudaMalloc'd, so it needs only
// cudaDeviceEnablePeerAccess (done at init), unlike VMM tensor memory.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_peer_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const auto slot_info = ggml_cuda_ar_acquire_slot(p);
    const int  slot      = slot_info.slot;
    const bool on_compute = p->use_events && nbytes <= GGML_CUDA_AR_GRAPH_SCRATCH_BYTES;
    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: push local contribution into the peer's dev_tmp.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        const cudaStream_t copy_stream = on_compute ? cuda_ctx[i]->stream() : p->streams[i];
        if (!on_compute) {
            ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
        }

        // Peer's previous add_kernel must be done reading its dev_tmp.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, p->dev_tmp_kernel_done[peer]));
        }
        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, copy_stream));
        }
        CUDA_CHECK(cudaMemcpyPeerAsync(p->dev_tmp[peer], p->devices[peer], src_buf[i], p->devices[i],
                                       nbytes, copy_stream));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, copy_stream));
    }

    // Stage 2: once the peer's push landed, add it on the compute stream.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].h2d));
        // dst may alias src: our own push must finish reading it before we overwrite.
        if (!on_compute) {
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        }

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i], reinterpret_cast<const T_src *>(p->dev_tmp[i]), (int) ne);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
    }
    ggml_cuda_ar_record_done(p, backends, slot, slot_info.call_id);
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const auto slot_info = ggml_cuda_ar_acquire_slot(p);
    const int  slot      = slot_info.slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
    }
    ggml_cuda_ar_record_done(p, backends, slot, slot_info.call_id);
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = p->peer_ok
            ? ggml_cuda_ar_allreduce_peer_impl<T_src, T_dst>(p, backends, src, dst, compute, outer_ne, outer_nbytes)
            : ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        tensors[0]->op != GGML_OP_PAD &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        p->use_events || (p->copy_threshold > 0 && nbytes >= p->copy_threshold);

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems  = (size_t) (ne - chunk_start);
            const size_t chunk_elems      = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;
            const size_t chunk_wire_bytes = chunk_elems * type_size;
            const int    n_blocks         = std::max(1, std::min(GGML_CUDA_AR_KERNEL_BLOCKS, (int) ((chunk_wire_bytes + 8191) / 8192)));

            const auto slot_info = ggml_cuda_ar_acquire_slot(p);
            const int  slot      = slot_info.slot;
            const int  token     = slot_info.token;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(n_blocks), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->peer_ok \
                        ? p->peer_buf[peer] + (size_t) slot * p->buf_bytes \
                        : p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->peer_ok \
                        ? p->peer_buf[i] + (size_t) slot * p->buf_bytes \
                        : p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    p->peer_ok ? ggml_cuda_ar_peer_arrival_ptr(p, slot, peer) : ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    p->peer_ok ? ggml_cuda_ar_peer_arrival_ptr(p, slot, i)    : ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());
            }

            ggml_cuda_ar_record_done(p, backends, slot, slot_info.call_id);

            if (p->flush_streams) {
                for (int i = 0; i < n; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    const cudaError_t qrc = cudaStreamQuery(cuda_ctx->stream());
                    if (qrc != cudaSuccess && qrc != cudaErrorNotReady) {
                        CUDA_CHECK(qrc);
                    }
                }
            }
        }
    }

    return ok;
}

static bool ggml_cuda_ar_uses_bf16(const ggml_cuda_ar_pipeline * p, ggml_type input_type, int64_t ne, ggml_op op) {
    const size_t input_nbytes = (size_t) ne * ggml_type_size(input_type);
    return input_type == GGML_TYPE_F32 && op != GGML_OP_PAD && p->bf16_threshold > 0 && input_nbytes >= p->bf16_threshold;
}

bool ggml_cuda_ar_can_capture(
        const ggml_cuda_ar_pipeline * p,
        ggml_tensor * const         * tensors,
        bool                          event_graph) {
    if (p == nullptr || p->n_devices != 2 || tensors == nullptr) {
        return false;
    }
    if (tensors[0] == nullptr || tensors[1] == nullptr) {
        return false;
    }

    const ggml_type input_type = tensors[0]->type;
    if (input_type != GGML_TYPE_F32 && input_type != GGML_TYPE_F16 && input_type != GGML_TYPE_BF16) {
        return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    for (int i = 0; i < 2; ++i) {
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != input_type) {
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0 || (ggml_nbytes(tensors[i]) & 0xF) != 0) {
            return false;
        }
    }

    if (ne == 0) {
        return true;
    }

    const bool      use_bf16    = ggml_cuda_ar_uses_bf16(p, input_type, ne, tensors[0]->op);
    const ggml_type wire_type   = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    wire_nbytes = (size_t) ne * ggml_type_size(wire_type);
    // The draft gather packs each half during capture. Its FP32 fallback also fits the ping-pong slot.
    const bool gather = event_graph && ggml_cuda_is_draft_gather(tensors[0]) && wire_nbytes <= GGML_CUDA_AR_GRAPH_SCRATCH_BYTES/2;
    if (!gather && p->copy_threshold > 0 && wire_nbytes >= p->copy_threshold) {
        return false;
    }
    if (event_graph) {
        return p->peer_ok && wire_nbytes <= GGML_CUDA_AR_GRAPH_SCRATCH_BYTES;
    }
    if (wire_nbytes > p->buf_bytes) {
        return false;
    }
    return true;
}

bool ggml_cuda_ar_ensure_graph_events(ggml_cuda_ar_pipeline * p, bool gather) {
    if (!p->peer_ok) {
        return false;
    }
    if (p->graph_scratch[1]) {
        return true;
    }
    if (p->graph_peer_poll && !ggml_cuda_ar_poll_failed) {
        int * flag = nullptr;
        if (cudaHostAlloc(reinterpret_cast<void **>(&flag), sizeof(int), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        *flag = 0;
        ggml_cuda_ar_poll_failed = flag;
    }
    p->gather_slots = gather && ggml_cuda_ar_env_u64("GGML_CUDA_DRAFT_GATHER_PACK", 1);
    const size_t extra = p->gather_slots ? 2*GGML_CUDA_AR_SLOT_BYTES : 0;
    for (int j = 0; j < 2; ++j) {
        ggml_cuda_set_device(p->devices[j]);
        if (cudaMalloc(reinterpret_cast<void **>(&p->graph_scratch[j]), 2*GGML_CUDA_AR_GRAPH_SCRATCH_BYTES + extra) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->graph_edge[j], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->graph_consumed[j], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->graph_boundary[j], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_cuda_ar_free_graph_events(p);
            return false;
        }
        if (p->graph_peer_slots &&
                (cudaMalloc(reinterpret_cast<void **>(&p->graph_outbound[j]), 2*GGML_CUDA_AR_SLOT_BYTES) != cudaSuccess ||
                 cudaEventCreateWithFlags(&p->graph_outbound_consumed[j][0], cudaEventDisableTiming) != cudaSuccess ||
                 cudaEventCreateWithFlags(&p->graph_outbound_consumed[j][1], cudaEventDisableTiming) != cudaSuccess)) {
            (void) cudaGetLastError();
            ggml_cuda_ar_free_graph_events(p);
            return false;
        }
        if (p->graph_peer_poll) {
            const size_t ready_bytes = 4*GGML_CUDA_AR_ARRIVAL_STRIDE;
            if (cudaMalloc(reinterpret_cast<void **>(&p->graph_ready[j]), ready_bytes) != cudaSuccess ||
                    cudaMemset(p->graph_ready[j], 0, ready_bytes) != cudaSuccess ||
                    cudaStreamSynchronize(0) != cudaSuccess) {
                (void) cudaGetLastError();
                ggml_cuda_ar_free_graph_events(p);
                return false;
            }
        }
    }
    return true;
}

void ggml_cuda_ar_check_poll() {
    if (ggml_cuda_ar_poll_failed && *(volatile int *) ggml_cuda_ar_poll_failed != 0) {
        if (!ggml_cuda_ar_poll_recover) {
            GGML_ABORT("timed out waiting for the peer GPU, unset GGML_CUDA_AR_PEER_POLL");
        }
        *(volatile int *) ggml_cuda_ar_poll_failed = 0;
        if (!ggml_cuda_ar_poll_disabled.exchange(true)) {
            GGML_LOG_ERROR("timed out waiting for the peer GPU, the results are invalid. GPU polling is now off\n");
        }
        ++ggml_cuda_ar_poll_n_failures;
    }
}

int ggml_cuda_ar_poll_failures() {
    ggml_cuda_ar_poll_recover = true;
    return ggml_cuda_ar_poll_n_failures;
}

bool ggml_cuda_ar_drop_poll(ggml_cuda_ar_pipeline * p) {
    if (!ggml_cuda_ar_poll_disabled || p->graph_peer_poll == 0) {
        return false;
    }
    p->graph_peer_poll = 0;
    return true;
}

void ggml_cuda_ar_graph_link(ggml_cuda_ar_pipeline * p, const cudaStream_t streams[2], int from, bool boundary) {
    cudaEvent_t event = boundary ? p->graph_boundary[from] : p->graph_edge[from];
    ggml_cuda_set_device(p->devices[from]);
    CUDA_CHECK(cudaEventRecord(event, streams[from]));
    ggml_cuda_set_device(p->devices[1 - from]);
    CUDA_CHECK(cudaStreamWaitEvent(streams[1 - from], event, 0));
}

void ggml_cuda_ar_graph_begin(ggml_cuda_ar_pipeline * p, const cudaStream_t streams[2]) {
    ggml_cuda_ar_graph_link(p, streams, 0, false);
    for (int j = 0; j < 2; ++j) {
        ggml_cuda_set_device(p->devices[j]);
        CUDA_CHECK(cudaEventRecord(p->graph_consumed[j], streams[j]));
        if (p->graph_peer_slots) {
            CUDA_CHECK(cudaEventRecord(p->graph_outbound_consumed[j][0], streams[j]));
            CUDA_CHECK(cudaEventRecord(p->graph_outbound_consumed[j][1], streams[j]));
        }
    }
}

void * ggml_cuda_ar_gather_slot(ggml_cuda_ar_pipeline * p, int rank, size_t index, size_t bytes) {
    if (!p->gather_slots || bytes > GGML_CUDA_AR_SLOT_BYTES) {
        return nullptr;
    }
    return p->graph_scratch[rank] + 2*GGML_CUDA_AR_GRAPH_SCRATCH_BYTES + (index % 2)*GGML_CUDA_AR_SLOT_BYTES;
}

void * ggml_cuda_ar_graph_pack_slot(ggml_cuda_ar_pipeline * p, int rank, const ggml_tensor * node, size_t index) {
    // The first two writes must wait for consumers from the previous graph.
    if (index < 2 || !p->graph_peer_slots || p->graph_peer_read_bytes || node->op != GGML_OP_MUL_MAT ||
            !(node->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_is_contiguous(node) || !ggml_is_matrix(node) ||
            !ggml_cuda_ar_uses_bf16(p, node->type, ggml_nelements(node), node->op) ||
            ggml_nelements(node)*sizeof(nv_bfloat16) > GGML_CUDA_AR_SLOT_BYTES) {
        return nullptr;
    }
    return p->graph_outbound[rank] + (index % 2)*GGML_CUDA_AR_SLOT_BYTES;
}

cudaError_t ggml_cuda_ar_graph_reduce(
        ggml_cuda_ar_pipeline * p, const cudaStream_t streams[2], ggml_tensor * const * tensors,
        ggml_tensor * const * posts, const bool packed[2], bool post_has_gate_chain, size_t & reduce_index) {
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return cudaSuccess;
    }
    const ggml_type type = tensors[0]->type;
    const bool use_bf16 = ggml_cuda_ar_uses_bf16(p, type, ne, tensors[0]->op);
    const size_t wire_bytes = ne*ggml_type_size(use_bf16 ? GGML_TYPE_BF16 : type);
    GGML_ASSERT(wire_bytes <= GGML_CUDA_AR_GRAPH_SCRATCH_BYTES);
    GGML_ASSERT(!p->graph_pingpong || wire_bytes <= GGML_CUDA_AR_GRAPH_SCRATCH_BYTES/2);
    const bool slotted_peer = p->graph_peer_slots && use_bf16 && wire_bytes <= GGML_CUDA_AR_SLOT_BYTES;
    static const bool log_paths = getenv("LLAMA_OPT_PATH_LOG") != nullptr;
    static std::atomic<bool> logged_peer_slots{false};
    if (slotted_peer && log_paths && !logged_peer_slots.exchange(true)) {
        GGML_LOG_WARN("optimization path: %zu KiB AllReduce peer slots captured\n", wire_bytes/1024);
    }
    const bool peer_read = slotted_peer || (use_bf16 && wire_bytes <= p->graph_peer_read_bytes);
    const bool protect_outbound = use_bf16 && p->graph_peer_read_bytes > 0;
    const size_t index = reduce_index++;
    // Events split the launch into segments, so both GPUs start before all work is submitted.
    const bool peer_poll = slotted_peer && index % (p->graph_peer_poll + 1) != 0;
    constexpr size_t ready_stride = GGML_CUDA_AR_ARRIVAL_STRIDE/sizeof(int);
    const size_t ready_slot = (index % 2)*ready_stride;
    const size_t receive_offset = p->graph_pingpong && index % 2 ? GGML_CUDA_AR_GRAPH_SCRATCH_BYTES/2 : 0;
    // The previous peer transfer follows the reduction that last used this slot.
    const bool wait_for_consumer = !p->graph_pingpong || index == 0;

    for (int j = 0; j < 2; ++j) {
        const int peer = 1 - j;
        ggml_cuda_set_device(p->devices[j]);
        void * src = tensors[j]->data;
        if (!(tensors[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            CUDA_CHECK(cudaMemsetAsync(src, 0, ggml_nbytes(tensors[j]), streams[j]));
        }
        if (protect_outbound) {
            CUDA_CHECK(cudaStreamWaitEvent(streams[j], p->graph_consumed[peer], 0));
        }
        // Later uses of a slot already follow the peer's read through the reduction in between.
        if (slotted_peer && index < 2) {
            CUDA_CHECK(cudaStreamWaitEvent(streams[j], p->graph_outbound_consumed[peer][index % 2], 0));
        }
        if (use_bf16) {
            auto * wire = reinterpret_cast<nv_bfloat16 *>(slotted_peer ?
                p->graph_outbound[j] + (index % 2)*GGML_CUDA_AR_SLOT_BYTES : p->graph_scratch[j] + GGML_CUDA_AR_GRAPH_SCRATCH_BYTES);
            if (!packed[j]) {
                ggml_get_to_bf16_cuda(GGML_TYPE_F32)(src, wire, ne, streams[j]);
            } else {
                GGML_ASSERT(slotted_peer && index >= 2 && !protect_outbound);
            }
            CUDA_CHECK(cudaGetLastError());
            src = wire;
        }
        if (!peer_read) {
            if (!protect_outbound && wait_for_consumer) {
                CUDA_CHECK(cudaStreamWaitEvent(streams[j], p->graph_consumed[peer], 0));
            }
            // The device-to-device spelling supports capture on Windows.
            const cudaError_t copied = cudaMemcpyAsync(p->graph_scratch[peer] + receive_offset, src, wire_bytes, cudaMemcpyDeviceToDevice, streams[j]);
            if (copied != cudaSuccess) {
                return copied;
            }
        }
        if (peer_poll) {
            ggml_cuda_ar_ready_signal_kernel<<<1, 1, 0, streams[j]>>>(p->graph_ready[peer] + ready_slot);
        } else {
            CUDA_CHECK(cudaEventRecord(p->graph_edge[j], streams[j]));
        }
    }
    constexpr int threads = 256;
    const int blocks = std::min<int64_t>((ne + threads - 1) / threads, 1024);
    for (int j = 0; j < 2; ++j) {
        ggml_cuda_set_device(p->devices[j]);
        // Any local outgoing copy precedes the in-place reduction on the same stream.
        void * dst = tensors[j]->data;
        const void * peer = slotted_peer ? p->graph_outbound[1 - j] + (index % 2)*GGML_CUDA_AR_SLOT_BYTES :
            peer_read ? p->graph_scratch[1 - j] + GGML_CUDA_AR_GRAPH_SCRATCH_BYTES : p->graph_scratch[j] + receive_offset;
        ggml_cuda_ar_wait_args wait;
        const bool wait_in_add = peer_poll && !posts[j] && ggml_cuda_ar_can_vec8(dst, peer, ne);
        if (peer_poll) {
            wait = { p->graph_ready[j] + ready_slot, p->graph_ready[j] + 2*ready_stride, ggml_cuda_ar_poll_failed, p->graph_ready[j] + 3*ready_stride };
            if (!wait_in_add) {
                ggml_cuda_ar_ready_wait_kernel<<<1, 1, 0, streams[j]>>>(wait.ready, wait.dev_failed, wait.host_failed);
            }
        } else {
            CUDA_CHECK(cudaStreamWaitEvent(streams[j], p->graph_edge[1 - j], 0));
        }
        if (posts[j]) {
            GGML_ASSERT(type == GGML_TYPE_F32);
            const auto post = ggml_cuda_ar_make_post(tensors[j], posts[j], post_has_gate_chain, use_bf16);
            const bool hc = posts[j]->op == GGML_OP_DSV4_HC_POST;
            const auto * local = static_cast<const float *>(dst);
            auto * out = static_cast<float *>(posts[j]->data);
            if (use_bf16) {
                const auto kernel = hc ? ggml_cuda_ar_add_post_kernel<nv_bfloat16, 2> : ggml_cuda_ar_add_post_kernel<nv_bfloat16, 1>;
                kernel<<<blocks, threads, 0, streams[j]>>>(local, static_cast<const nv_bfloat16 *>(peer), out, ne, post);
            } else {
                const auto kernel = hc ? ggml_cuda_ar_add_post_kernel<float, 2> : ggml_cuda_ar_add_post_kernel<float, 1>;
                kernel<<<blocks, threads, 0, streams[j]>>>(local, static_cast<const float *>(peer), out, ne, post);
            }
        } else if (use_bf16) {
            static const bool reuse = ggml_cuda_ar_env_u64("GGML_CUDA_AR_REUSE_LOCAL", 0) != 0;
            const uint4 * local = reuse && wait_in_add && !packed[j] ?
                    reinterpret_cast<const uint4 *>(p->graph_outbound[j] + (index % 2)*GGML_CUDA_AR_SLOT_BYTES) : nullptr;
            static std::atomic<bool> logged{false};
            if (local && log_paths && !logged.exchange(true)) {
                GGML_LOG_WARN("optimization path: AllReduce local BF16 reuse captured\n");
            }
            ggml_cuda_ar_launch_add_f32_bf16(static_cast<float *>(dst), static_cast<const nv_bfloat16 *>(peer), ne, streams[j], wait_in_add ? &wait : nullptr, local);
        } else if (type == GGML_TYPE_F32) {
            ggml_cuda_ar_add_kernel<<<blocks, threads, 0, streams[j]>>>(static_cast<float *>(dst), static_cast<const float *>(peer), ne);
        } else if (type == GGML_TYPE_F16) {
            ggml_cuda_ar_add_kernel<<<blocks, threads, 0, streams[j]>>>(static_cast<half *>(dst), static_cast<const half *>(peer), ne);
        } else {
            GGML_ASSERT(type == GGML_TYPE_BF16);
            ggml_cuda_ar_add_kernel<<<blocks, threads, 0, streams[j]>>>(static_cast<nv_bfloat16 *>(dst), static_cast<const nv_bfloat16 *>(peer), ne);
        }
        CUDA_CHECK(cudaGetLastError());
        if (!p->graph_pingpong) {
            CUDA_CHECK(cudaEventRecord(p->graph_consumed[j], streams[j]));
        }
    }
    return cudaSuccess;
}

bool ggml_cuda_ar_ensure_capture_resources(ggml_cuda_ar_pipeline * p) {
    if (p == nullptr || p->n_devices != 2) {
        return false;
    }
    if (p->capture_ready) {
        return true;
    }

    const size_t token_bytes = (size_t) GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    const size_t stage_bytes = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    const size_t peer_arrival_bytes =
        (size_t) GGML_CUDA_AR_POOL_SIZE * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;

    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (cudaMalloc(reinterpret_cast<void **>(&p->capture_token_dev[i]), token_bytes) != cudaSuccess ||
            cudaMemset(p->capture_token_dev[i], 0, token_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_cuda_ar_free_capture_resources(p);
            return false;
        }
    }

    if (p->peer_ok) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->capture_peer_buf[i]), stage_bytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&p->capture_peer_arrival[i]), peer_arrival_bytes) != cudaSuccess ||
                cudaMemset(p->capture_peer_arrival[i], 0, peer_arrival_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                ggml_cuda_ar_free_capture_resources(p);
                return false;
            }
        }
    } else {
        const size_t arrival_bytes = (size_t) p->n_devices * peer_arrival_bytes;
        ggml_cuda_set_device(p->devices[0]);
        if (p->capture_arrival.alloc(arrival_bytes) != cudaSuccess ||
            cudaMemset(p->capture_arrival.dev, 0, arrival_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_cuda_ar_free_capture_resources(p);
            return false;
        }
        for (int i = 0; i < p->n_devices; ++i) {
            if (p->capture_host_buf[i].alloc(stage_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                ggml_cuda_ar_free_capture_resources(p);
                return false;
            }
        }
    }

    // cudaMemset runs asynchronously on stream 0; wait before non-blocking streams read these buffers.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (cudaStreamSynchronize(0) != cudaSuccess) {
            (void) cudaGetLastError();
            ggml_cuda_ar_free_capture_resources(p);
            return false;
        }
    }

    p->capture_ready = true;
    return true;
}

bool ggml_cuda_ar_can_fuse_capture_add(const ggml_cuda_ar_pipeline * p) {
    return p->peer_ok;
}

void ggml_cuda_ar_launch_capture_rank(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t          backend,
        int                     rank,
        ggml_tensor           * tensor,
        ggml_tensor           * post_op,
        bool                    post_has_gate_chain) {
    GGML_ASSERT(p != nullptr && p->capture_ready && p->n_devices == 2);
    GGML_ASSERT(rank == 0 || rank == 1);

    const int peer = 1 - rank;
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    GGML_ASSERT(cuda_ctx->device == p->devices[rank]);
    ggml_cuda_set_device(p->devices[rank]);
    cudaStream_t stream = cuda_ctx->stream();

    const int64_t ne = ggml_nelements(tensor);
    if (ne == 0) {
        return;
    }

    const ggml_type input_type  = tensor->type;
    const size_t    input_bytes = (size_t) ne * ggml_type_size(input_type);
    const bool      use_bf16    = ggml_cuda_ar_uses_bf16(p, input_type, ne, tensor->op);
    const bool      compute     = (tensor->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;

    if (!compute) {
        CUDA_CHECK(cudaMemsetAsync(tensor->data, 0, input_bytes, stream));
    }

    uint8_t * stage_mine_raw  = p->peer_ok ? p->capture_peer_buf[peer] : p->capture_host_buf[rank].dev;
    uint8_t * stage_other_raw = p->peer_ok ? p->capture_peer_buf[rank] : p->capture_host_buf[peer].dev;
    int * arrival_mine_base   = p->peer_ok ? p->capture_peer_arrival[peer] : ggml_cuda_ar_capture_arrival_ptr(p, rank);
    int * arrival_other_base  = p->peer_ok ? p->capture_peer_arrival[rank] : ggml_cuda_ar_capture_arrival_ptr(p, peer);
    int * token_mine_base     = p->capture_token_dev[rank];

    const ggml_cuda_ar_post post = post_op ? ggml_cuda_ar_make_post(tensor, post_op, post_has_gate_chain, use_bf16) : ggml_cuda_ar_post{};
    const bool hc_post = post_op && post_op->op == GGML_OP_DSV4_HC_POST;
    void * dst = post_op ? post_op->data : tensor->data;

#define LAUNCH_AR_CAPTURE_KERNEL(T_dst, T_wire, fuse) \
    ggml_cuda_ar_capture_kernel<T_dst, T_wire, fuse><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
        reinterpret_cast<const T_dst *>(tensor->data), \
        reinterpret_cast<T_dst *>(dst), \
        reinterpret_cast<T_wire *>(stage_mine_raw), \
        reinterpret_cast<const T_wire *>(stage_other_raw), \
        p->buf_bytes / sizeof(T_wire), \
        static_cast<int>(ne), \
        arrival_mine_base, \
        arrival_other_base, \
        token_mine_base, post)

    if (hc_post) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        if (use_bf16) {
            LAUNCH_AR_CAPTURE_KERNEL(float, nv_bfloat16, 2);
        } else {
            LAUNCH_AR_CAPTURE_KERNEL(float, float, 2);
        }
    } else if (post_op) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        if (use_bf16) {
            LAUNCH_AR_CAPTURE_KERNEL(float, nv_bfloat16, 1);
        } else {
            LAUNCH_AR_CAPTURE_KERNEL(float, float, 1);
        }
    } else if (use_bf16) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        LAUNCH_AR_CAPTURE_KERNEL(float, nv_bfloat16, false);
    } else {
        switch (input_type) {
            case GGML_TYPE_F32:  LAUNCH_AR_CAPTURE_KERNEL(float,       float,       false); break;
            case GGML_TYPE_F16:  LAUNCH_AR_CAPTURE_KERNEL(half,        half,        false); break;
            case GGML_TYPE_BF16: LAUNCH_AR_CAPTURE_KERNEL(nv_bfloat16, nv_bfloat16, false); break;
            default: GGML_ASSERT(false);
        }
    }

#undef LAUNCH_AR_CAPTURE_KERNEL
    CUDA_CHECK(cudaGetLastError());
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_can_capture(const ggml_cuda_ar_pipeline *, ggml_tensor * const *, bool) {
    return false;
}
bool ggml_cuda_ar_ensure_graph_events(ggml_cuda_ar_pipeline *, bool) {
    return false;
}
void ggml_cuda_ar_graph_link(ggml_cuda_ar_pipeline *, const cudaStream_t[2], int, bool) {
    GGML_ABORT("event graph is unavailable");
}
void ggml_cuda_ar_check_poll() {
}
int ggml_cuda_ar_poll_failures() {
    return 0;
}
bool ggml_cuda_ar_drop_poll(ggml_cuda_ar_pipeline *) {
    return false;
}
void ggml_cuda_ar_graph_begin(ggml_cuda_ar_pipeline *, const cudaStream_t[2]) {
    GGML_ABORT("event graph is unavailable");
}
void * ggml_cuda_ar_gather_slot(ggml_cuda_ar_pipeline *, int, size_t, size_t) {
    return nullptr;
}
void * ggml_cuda_ar_graph_pack_slot(ggml_cuda_ar_pipeline *, int, const ggml_tensor *, size_t) {
    return nullptr;
}
cudaError_t ggml_cuda_ar_graph_reduce(
        ggml_cuda_ar_pipeline *, const cudaStream_t[2], ggml_tensor * const *, ggml_tensor * const *, const bool[2], bool, size_t &) {
    GGML_ABORT("event graph is unavailable");
}
bool ggml_cuda_ar_ensure_capture_resources(ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_can_fuse_capture_add(const ggml_cuda_ar_pipeline *) {
    return false;
}
void ggml_cuda_ar_launch_capture_rank(ggml_cuda_ar_pipeline *, ggml_backend_t, int, ggml_tensor *, ggml_tensor *, bool) {
    GGML_ASSERT(false);
}

#endif // !defined(GGML_USE_MUSA)
