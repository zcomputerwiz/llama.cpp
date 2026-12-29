// One warp scores each of the four children considered per expansion.
#include "ggml-dflash-tree-mlp.h"

namespace dflash_tree_cuda {

struct weights {
    float mu[12], sd[12], a[12][64], b[64], c[64][32], d[32], e[32];
    constexpr weights() : mu{}, sd{}, a{}, b{}, c{}, d{}, e{} {
        using namespace dflash_tree_mlp;
        for (int i = 0; i < 12; ++i) {
            mu[i] = dflash_tree_mlp::mu[i];
            sd[i] = dflash_tree_mlp::sd[i];
        }
        for (int i = 0; i < 64; ++i) {
            b[i] = b0[i];
            for (int k = 0; k < 12; ++k) a[k][i] = w0[i*12+k];
        }
        for (int i = 0; i < 32; ++i) {
            d[i] = b1[i];
            e[i] = w2[i];
            for (int k = 0; k < 64; ++k) c[k][i] = w1[i*64+k];
        }
    }
};
static __device__ const weights w{};

static __device__ __forceinline__ float sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

static __device__ __forceinline__ int best(float x, int id) {
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        const float y = __shfl_xor_sync(0xffffffff, x, i);
        const int other = __shfl_xor_sync(0xffffffff, id, i);
        if (y > x || (y == x && other < id)) {
            x = y;
            id = other;
        }
    }
    return id;
}

static __device__ __forceinline__ float mlp(const float * feat, int lane, const float * col) {
    float x = w.b[lane], y = w.b[lane+32];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const float z = (feat[k] - w.mu[k]) / w.sd[k];
        x += w.a[k][lane] * z;
        y += w.a[k][lane+32] * z;
    }
    x /= 1.0f + __expf(-x);
    y /= 1.0f + __expf(-y);
    float h = w.d[lane];
#pragma unroll
    for (int k = 0; k < 32; ++k) h += col[k] * __shfl_sync(0xffffffff, x, k);
#pragma unroll
    for (int k = 0; k < 32; ++k) h += col[k+32] * __shfl_sync(0xffffffff, y, k);
    const float logit = sum(w.e[lane] * (h / (1.0f + __expf(-h)))) + dflash_tree_mlp::b2;
    return 1.0f / (1.0f + __expf(-logit));
}

struct edge {
    float score, reach;
    int parent, depth, candidate;
};

static __global__ void build(const float * lattice, int stride, int32_t * result) {
    __shared__ edge queue[64], nodes[16];
    __shared__ int order[16];
    const int tid = threadIdx.x, lane = tid % 32, child = tid / 32;
    float col[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) col[i] = w.c[i][lane];
    if (tid == 0) nodes[0] = {1.0f, 1.0f, -1, 0, 0};
    __syncthreads();
    for (int step = 0; step < 15; ++step) {
        const edge parent = nodes[step];
        const int depth = parent.depth + 1;
        const float * row = lattice + depth*stride + 16 + parent.candidate*16;
        // The inactive lanes must contribute zero to the feature mean.
        const float raw = lane < 16 ? row[lane] : 0.0f;
        const float val = isfinite(raw) ? raw : -1e9f;
        int rank = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float other = __shfl_sync(0xffffffff, val, i);
            rank += other > val || (other == val && i < lane);
        }
        const int index = __ffs(__ballot_sync(0xffffffff, rank == child && lane < 16)) - 1;
        const int first = __ffs(__ballot_sync(0xffffffff, rank == 0 && lane < 16)) - 1;
        const int next = __ffs(__ballot_sync(0xffffffff, rank == 1 && lane < 16)) - 1;
        const float high = __shfl_sync(0xffffffff, val, first);
        const float second = __shfl_sync(0xffffffff, val, next);
        const float mean = sum(val) / 16;
        const float diff = lane < 16 ? val - mean : 0.0f;
        const float sd = sqrtf(sum(diff*diff) / 16) + 1e-6f;
        const float ex = lane < 16 ? __expf(val-high) : 0.0f;
        const float pr = ex / sum(ex);
        const float ent = -sum(pr * __logf(fmaxf(pr, 1e-12f)));
        const float p = __shfl_sync(0xffffffff, pr, index);
        const float sc = __shfl_sync(0xffffffff, val, index);
        const float feat[12] = {p, __logf(fmaxf(p, 1e-6f)), sc, sc-high, (sc-mean)/sd, high-second,
                                ent, child/15.0f, depth/15.0f, parent.reach, __logf(fmaxf(parent.reach, 1e-6f)), sd};
        const float score = parent.score * mlp(feat, lane, col);
        // Each expansion adds four candidates and removes the winner.
        if (lane == 0) queue[step*3 + child] = {score, parent.reach*p, step, depth, index};
        __syncthreads();
        if (child == 0) {
            const int last = step*3 + 3;
            const float a = lane <= last ? queue[lane].score : -INFINITY;
            const float b = lane+32 <= last ? queue[lane+32].score : -INFINITY;
            const int pick = best(fmaxf(a,b), b > a ? lane+32 : lane);
            __syncwarp();
            if (lane == 0) {
                nodes[step+1] = queue[pick];
                queue[pick] = queue[last];
            }
        }
        __syncthreads();
    }
    // Rank by depth, preserving insertion order for siblings.
    if (tid < 16) {
        int rank = 0;
        const edge node = nodes[tid];
        for (int i = 0; i < 16; ++i) {
            rank += nodes[i].depth < node.depth || (nodes[i].depth == node.depth && i < tid);
        }
        order[tid] = rank;
        __syncwarp(0xffff);
        result[rank] = tid ? order[node.parent] : -1;
        result[rank+16] = node.depth;
        result[rank+32] = tid ? (int) lattice[node.depth*stride + node.candidate] : 0;
    }
}
static __global__ void pack_verify(int32_t * result, int32_t anchor, int32_t pos0) {
    const int node = threadIdx.x;
    result[48 + node] = node ? result[32 + node] : anchor;
    result[64 + node] = pos0 + result[16 + node];

    uint32_t mask = 0;
    for (int parent = node; parent >= 0; parent = result[parent]) {
        mask |= 1u << parent;
    }
    result[80 + node] = (int32_t) mask;
}

static __global__ void scatter_verify(const int32_t * tree, int32_t anchor, int32_t pos0,
        int32_t * tokens, int32_t * positions, int32_t * causal, int32_t * causal_swa) {
    const int node = threadIdx.x;
    const int32_t pos = pos0 + tree[16 + node];
    uint32_t mask = 0;
    for (int parent = node; parent >= 0; parent = tree[parent]) {
        mask |= 1u << parent;
    }
    tokens[node] = node ? tree[32 + node] : anchor;
    positions[node] = pos;
    causal[node] = causal_swa[node] = pos;
    causal[16 + node] = causal_swa[16 + node] = (int32_t) mask;
}

struct verify_pack {
    ggml_backend_cuda_context * ctx = nullptr;
    const int32_t * tree = nullptr;
    int32_t * outputs[4] = {};
};

static thread_local verify_pack pending[2];

static __global__ void scatter_verify_packet(const int32_t * tree,
        int32_t * tokens, int32_t * positions, int32_t * causal, int32_t * causal_swa) {
    const int node = threadIdx.x;
    const int32_t pos = tree[49] + tree[16 + node];
    uint32_t mask = 0;
    for (int parent = node; parent >= 0; parent = tree[parent]) {
        mask |= 1u << parent;
    }
    tokens[node] = node ? tree[32 + node] : tree[48];
    positions[node] = pos;
    causal[node] = causal_swa[node] = pos;
    causal[16 + node] = causal_swa[16 + node] = (int32_t) mask;
}

static void enqueue_pack(const verify_pack & p) {
    ggml_cuda_set_device(p.ctx->device);
    scatter_verify_packet<<<1, 16, 0, p.ctx->stream()>>>(p.tree, p.outputs[0], p.outputs[1], p.outputs[2], p.outputs[3]);
    CUDA_CHECK(cudaGetLastError());
}

static void flush_pack(ggml_backend_cuda_context * ctx) {
    for (auto & p : pending) {
        if (p.ctx == ctx) {
            enqueue_pack(p);
            p = {};
        }
    }
}

static void clear_pack() {
    for (auto & p : pending) {
        p = {};
    }
}

} // namespace dflash_tree_cuda

static bool ggml_backend_cuda_dflash_tree(ggml_backend_t backend, const ggml_tensor * lattice, ggml_backend_buffer_t & result, int32_t * output) {
    if (!ggml_backend_is_cuda(backend) || !ggml_is_matrix(lattice) || !ggml_is_contiguous(lattice) ||
            lattice->type != GGML_TYPE_F32 || lattice->ne[0] < 272 || lattice->ne[1] != 16 || !lattice->buffer) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    if (lattice->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device)) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    constexpr size_t result_size = 48*sizeof(int32_t);
    if (!result) {
        result = ggml_backend_buft_alloc_buffer(lattice->buffer->buft, 96*sizeof(int32_t));
    }
    if (!result || result->buft != lattice->buffer->buft) {
        return false;
    }
    auto * device_result = static_cast<int32_t *>(ggml_backend_buffer_get_base(result));
    dflash_tree_cuda::build<<<1, 128, 0, ctx->stream()>>>((const float *) lattice->data, (int) lattice->ne[0], device_result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(output, device_result, result_size, cudaMemcpyDeviceToHost, ctx->stream()));
    return true;
}

static bool ggml_backend_cuda_dflash_patch_verify(
        ggml_backend_t draft, ggml_backend_buffer_t tree, ggml_backend_t target, ggml_backend_buffer_t & peer_tree, ggml_backend_buffer_t & same_device_tree,
        const ggml_tensor * const * inputs, ggml_tensor * const * copies, int32_t anchor, int32_t pos0) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(draft); GGML_UNUSED(tree); GGML_UNUSED(target); GGML_UNUSED(inputs);
    GGML_UNUSED(copies); GGML_UNUSED(anchor); GGML_UNUSED(pos0); GGML_UNUSED(peer_tree); GGML_UNUSED(same_device_tree);
    return false;
#else
    if (!ggml_backend_is_meta(target) || ggml_backend_meta_n_backends(target) != 2) {
        return false;
    }

    ggml_backend_t destinations[2];
    ggml_tensor * mirrors[2][4];
    size_t offsets[4];
    auto * src = static_cast<ggml_backend_cuda_context *>(draft->context);
    for (int g = 0; g < 2; ++g) {
        destinations[g] = ggml_backend_meta_simple_backend(target, g);
        if (!ggml_backend_is_cuda(destinations[g])) {
            return false;
        }
        auto * dst = static_cast<ggml_backend_cuda_context *>(destinations[g]->context);
        for (int i = 0; i < 4; ++i) {
            auto * mirror = ggml_backend_meta_input_mirror(copies[i], g);
            const size_t tail = (i < 2 ? 16 : 32)*sizeof(int32_t);
            if (!mirror || !mirror->buffer || mirror->buffer->buft != ggml_backend_cuda_buffer_type(dst->device) ||
                    !ggml_is_contiguous(mirror) || mirror->type != GGML_TYPE_I32 ||
                    ggml_nbytes(mirror) < tail || ggml_nbytes(inputs[i]) != ggml_nbytes(mirror)) {
                return false;
            }
            mirrors[g][i] = mirror;
            offsets[i] = ggml_nbytes(mirror) - tail;
            if ((i < 2 && offsets[i] != 0) || (i >= 2 && !ggml_backend_buffer_is_host(inputs[i]->buffer))) {
                return false;
            }
        }
    }

    static const bool scatter = ggml_cuda_env_int("GGML_CUDA_DFLASH_TREE_SCATTER", 1) != 0;
    const int src_device = ggml_cuda_get_physical_device(src->device);
    constexpr size_t tree_bytes = 48*sizeof(int32_t);
#if defined(USE_CUDA_GRAPH) && defined(_WIN32)
    static const bool graph_pack_enabled = ggml_cuda_env_flag("GGML_CUDA_DFLASH_TREE_GRAPH_PACK");
    const auto device0 = ggml_cuda_get_physical_device(static_cast<ggml_backend_cuda_context *>(destinations[0]->context)->device);
    const auto device1 = ggml_cuda_get_physical_device(static_cast<ggml_backend_cuda_context *>(destinations[1]->context)->device);
    const bool graph_pack = scatter && graph_pack_enabled && device0 != device1 &&
            (src_device == device0 || src_device == device1);
#else
    const bool graph_pack = false;
#endif
    constexpr size_t packet_bytes = 50*sizeof(int32_t);
    if (scatter) {
        for (auto backend : destinations) {
            auto * dst = static_cast<ggml_backend_cuda_context *>(backend->context);
            const bool remote = ggml_cuda_get_physical_device(dst->device) != src_device;
            if (remote || graph_pack) {
                auto * buft = ggml_backend_cuda_buffer_type(dst->device);
                auto & buffer = remote ? peer_tree : same_device_tree;
                if (!buffer) {
                    buffer = ggml_backend_buft_alloc_buffer(buft, graph_pack ? packet_bytes : tree_bytes);
                }
                if (!buffer || buffer->buft != buft) {
                    return false;
                }
            }
        }
    }

    auto * data = static_cast<int32_t *>(ggml_backend_buffer_get_base(tree));
    ggml_cuda_set_device(src->device);
    if (!scatter) {
        dflash_tree_cuda::pack_verify<<<1, 16, 0, src->stream()>>>(data, anchor, pos0);
        CUDA_CHECK(cudaGetLastError());
    }
    if (!src->copy_event) {
        CUDA_CHECK(cudaEventCreateWithFlags(&src->copy_event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(src->copy_event, src->stream()));

    for (int g = 0; g < 2; ++g) {
        auto * dst = static_cast<ggml_backend_cuda_context *>(destinations[g]->context);
        ggml_cuda_set_device(dst->device);
        for (int i = 2; i < 4; ++i) {
            ggml_backend_tensor_set_async(destinations[g], mirrors[g][i], inputs[i]->data, 0, offsets[i]);
        }
        const int dst_device = ggml_cuda_get_physical_device(dst->device);
        if (graph_pack) {
            const int32_t header[] = {anchor, pos0};
            auto * buffer = src_device == dst_device ? same_device_tree : peer_tree;
            auto * packet = static_cast<int32_t *>(ggml_backend_buffer_get_base(buffer));
            if (!dst->h2d_batch_add(packet + 48, header, sizeof(header))) {
                auto * stream = dst->stream();
                auto * staged = dst->stage_h2d(header, sizeof(header), stream);
                CUDA_CHECK(cudaMemcpyAsync(packet + 48, staged, sizeof(header), cudaMemcpyHostToDevice, stream));
            }
        }
        if (dst != src) {
            CUDA_CHECK(cudaStreamWaitEvent(dst->stream(), src->copy_event, 0));
        }
        if (graph_pack) {
            const bool remote = src_device != dst_device;
            auto * buffer = remote ? peer_tree : same_device_tree;
            auto * packet = static_cast<int32_t *>(ggml_backend_buffer_get_base(buffer));
            if (remote) {
                CUDA_CHECK(cudaMemcpyPeerAsync(packet, dst_device, data, src_device, tree_bytes, dst->stream()));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(packet, data, tree_bytes, cudaMemcpyDeviceToDevice, dst->stream()));
            }
            auto & pack = dflash_tree_cuda::pending[g];
            pack.ctx = dst;
            pack.tree = packet;
            for (int i = 0; i < 4; ++i) {
                pack.outputs[i] = reinterpret_cast<int32_t *>(static_cast<char *>(mirrors[g][i]->data) + offsets[i]);
            }
        } else if (scatter) {
            auto * local_tree = data;
            if (src_device != dst_device) {
                local_tree = static_cast<int32_t *>(ggml_backend_buffer_get_base(peer_tree));
                CUDA_CHECK(cudaMemcpyPeerAsync(local_tree, dst_device, data, src_device, tree_bytes, dst->stream()));
            }
            auto tail = [&](int i) {
                return reinterpret_cast<int32_t *>(static_cast<char *>(mirrors[g][i]->data) + offsets[i]);
            };
            dflash_tree_cuda::scatter_verify<<<1, 16, 0, dst->stream()>>>(local_tree, anchor, pos0,
                    tail(0), tail(1), tail(2), tail(3));
            CUDA_CHECK(cudaGetLastError());
        } else {
            const void * packed[4] = {data + 48, data + 64, data + 64, data + 64};
            for (int i = 0; i < 4; ++i) {
                void * out = static_cast<char *>(mirrors[g][i]->data) + offsets[i];
                const size_t size = (i < 2 ? 16 : 32)*sizeof(int32_t);
                if (src_device == dst_device) {
                    CUDA_CHECK(cudaMemcpyAsync(out, packed[i], size, cudaMemcpyDeviceToDevice, dst->stream()));
                } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(out, dst_device, packed[i], src_device, size, dst->stream()));
                }
            }
        }
        if (dst != src) {
            if (!dst->copy_event) {
                CUDA_CHECK(cudaEventCreateWithFlags(&dst->copy_event, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(dst->copy_event, dst->stream()));
            // The next draft can reuse the packed buffer once this device has copied it.
            CUDA_CHECK(cudaStreamWaitEvent(src->stream(), dst->copy_event, 0));
        }
    }
    return true;
#endif
}
