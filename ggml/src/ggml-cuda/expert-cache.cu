#include "expert-cache.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

thread_local ggml_cuda_expert_batch * ggml_cuda_expert_batch::current = nullptr;

#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmq-few.cuh"
#include "topk-moe.cuh"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {
constexpr int layers = 40;
constexpr int experts = 256;
constexpr int min_slots = 160;
constexpr int max_slots = 252;
constexpr int routes = 64;

struct expert_policy {
    bool reuse = !getenv("GGML_CUDA_EXPERT_REUSE") || atoi(getenv("GGML_CUDA_EXPERT_REUSE"));
    bool early = getenv("GGML_CUDA_EXPERT_EARLY") && atoi(getenv("GGML_CUDA_EXPERT_EARLY"));
    bool history = getenv("GGML_CUDA_EXPERT_HISTORY") && atoi(getenv("GGML_CUDA_EXPERT_HISTORY"));
};

struct route_state {
    int slot_plus_one[experts];
    int owner_plus_one[max_slots];
    float score[experts];
    int load[experts - min_slots];
    int count;
    alignas(16) int ids[routes];
    int hot[routes];
    int cold[routes];
    unsigned long long calls;
    unsigned long long splits;
    unsigned long long misses;
    unsigned long long bytes;
    unsigned long long bulk_bytes;
    unsigned long long bulk_calls;
    unsigned long long restored_at;
};

struct planes {
    int slots;
    const char * host[3];
    char * device[3];
    int bytes[3];
};

// Slots referenced by this batch cannot be victims, even when all 64 routes differ.
static __global__ void plan_routes(route_state * state, const int * ids, int stride, int n, int bytes, bool split, int slots, bool paired, float decay, const float * forecast) {
    __shared__ int hits[experts];
    __shared__ unsigned missing[experts/32];
    __shared__ float priority[experts];
    __shared__ int demand[routes];
    bool cached = false;
    const int i = threadIdx.x;
    hits[i] = 0;
    __syncthreads();
    if (i < n) {
        const int e = ids[i/8*stride + i%8];
        demand[i] = unsigned(e) < experts ? e : -1;
        if (demand[i] >= 0) {
            cached = state->slot_plus_one[e] != 0;
            atomicAdd(&hits[e], 1);
        }
    }
    __syncthreads();
    const int previous = state->slot_plus_one[i];
    // Keep the slot order deterministic across ranks when scores tie.
    const unsigned mask = __ballot_sync(0xffffffff, hits[i] && !previous);
    if (i%32 == 0) {
        missing[i/32] = mask;
    }
    state->score[i] = decay*state->score[i] + hits[i];
    if (paired) {
        // Preserve the decay of two dispatches when down reuses this plan.
        state->score[i] = decay*state->score[i] + hits[i];
    }
    __syncthreads();
    if ((hits[i] && !previous) || i == experts - 1) {
        int pos = __popc(mask & ((1u << (i%32)) - 1));
        for (int j = 0; j < i/32; ++j) {
            pos += __popc(missing[j]);
        }
        if (hits[i] && !previous) {
            state->load[pos++] = i;
        }
        if (i == experts - 1) {
            state->count = pos;
        }
    }
    if (forecast) {
        __syncthreads();
        if (state->count) {
            priority[i] = forecast[i]*512.0f;
        }
        __syncthreads();
    }
    float score = 1e10f;
    if (i < slots) {
        int e = state->owner_plus_one[i] - 1;
        score = e < 0 ? -1.0f : hits[e] ? 1e10f : state->score[e] + (forecast && state->count ? priority[e] : 0.0f);
    }
    if (forecast) {
        __syncthreads();
    }
    priority[i] = score;
    __syncthreads();
    // Compute the eviction order only on misses. The slot ID breaks ties.
    if (state->count && i < slots && priority[i] < 1e10f) {
        int pos = 0;
        for (int j = 0; j < slots; ++j) {
            pos += priority[j] < priority[i] || (priority[j] == priority[i] && j < i);
        }
        if (pos < state->count) {
            int e = state->load[pos];
            int victim = state->owner_plus_one[i] - 1;
            if (victim >= 0) {
                state->slot_plus_one[victim] = 0;
            }
            state->owner_plus_one[i] = e + 1;
            state->slot_plus_one[e] = i + 1;
        }
    }
    __syncthreads();
    if (i < n) {
        const int slot = demand[i] < 0 ? -1 : state->slot_plus_one[demand[i]] - 1;
        state->ids[i] = slot;
        if (split) {
            state->hot[i]  = cached ? slot : -1;
            state->cold[i] = cached ? -1 : slot;
        }
    }
    if (!i) {
        ++state->calls;
        state->splits += split;
        state->misses += state->count;
        state->bytes += state->count*bytes;
    }
}

static __global__ void fill_routes(route_state * state, planes data, int first, int last) {
    int count = state->count;
    if (!count) {
        return;
    }
    for (int j = 0; j < count; ++j) {
        int e = state->load[j];
        int slot = state->slot_plus_one[e] - 1;
        for (int k = first; k < last; ++k) {
            const int bytes = data.bytes[k];
            auto * dst = reinterpret_cast<uint4 *>(data.device[k] + slot*bytes);
            auto * src = reinterpret_cast<const uint4 *>(data.host[k] + e*bytes);
            for (int t = blockIdx.x*blockDim.x + threadIdx.x; t < bytes/16; t += blockDim.x*gridDim.x) {
                dst[t] = src[t];
            }
        }
    }
}

// The first full batch seeds all slots. Later batches read the current map, including after decode.
static __global__ void seed_slots(route_state * s, planes p) {
    const int slots = p.slots;
    if (s->bulk_calls) {
        return;
    }
    const int e = blockIdx.y;
    if (!threadIdx.x && !blockIdx.x) {
        s->slot_plus_one[e] = e < slots ? e + 1 : 0;
        if (e < slots) {
            s->owner_plus_one[e] = e + 1;
        }
    }
    if (e < slots) {
        for (int k = 0; k < 3; ++k) {
            const int bytes = p.bytes[k];
            auto * dst = reinterpret_cast<uint4 *>(p.device[k] + e*bytes);
            auto * src = reinterpret_cast<const uint4 *>(p.host[k] + e*bytes);
            for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < bytes/16; i += blockDim.x*gridDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

// Restore evicted prefix weights once per long prompt instead of once per batch.
static __global__ void restore_prefix(route_state * s, int bytes, int slots) {
    s->count = 0;
    if (s->restored_at == s->calls) {
        return;
    }
    s->restored_at = s->calls;
    int next = 0;
    for (int e = 0; e < slots; ++e) {
        if (s->slot_plus_one[e]) {
            continue;
        }
        while (next < slots && s->owner_plus_one[next] <= slots) {
            ++next;
        }
        if (next == slots || s->count == experts - min_slots) {
            break; // The gather can still read any missing weights from host memory.
        }
        const int victim = s->owner_plus_one[next] - 1;
        s->slot_plus_one[victim] = 0;
        s->slot_plus_one[e] = next + 1;
        s->owner_plus_one[next++] = e + 1;
        s->load[s->count++] = e;
    }
    s->bulk_bytes += s->count*bytes;
}

static __global__ void stage_plane(route_state * s, planes p, int k, char * out, const char * tail) {
    const int slots = p.slots;
    const int e = blockIdx.y;
    const int slot = s->slot_plus_one[e] - 1;
    const int bytes = p.bytes[k];
    auto * dst = reinterpret_cast<uint4 *>(out + e*bytes);
    auto * src = reinterpret_cast<const uint4 *>(p.host[k] + e*bytes);
    if (tail && e >= slots) {
        src = reinterpret_cast<const uint4 *>(tail + (e - slots)*bytes);
    } else if (slot >= 0) {
        src = reinterpret_cast<const uint4 *>(p.device[k] + slot*bytes);
    } else if (tail && !blockIdx.x && !threadIdx.x) {
        // Decode can evict an expert below the fixed prefetch range.
        atomicAdd(&s->bulk_bytes, (unsigned long long) bytes);
    }
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < bytes/16; i += blockDim.x*gridDim.x) {
        dst[i] = src[i];
    }
}

static __global__ void finish_batch(route_state * s, const int * ids, int stride, int n, int bytes, int seed_bytes, int slots) {
    __shared__ int hits[experts];
    const int i = threadIdx.x;
    hits[i] = 0;
    __syncthreads();
    for (int j = i; j < n*8; j += experts) {
        const unsigned e = ids[j/8*stride + j%8];
        if (e < experts) {
            atomicAdd(&hits[e], 1);
        }
    }
    __syncthreads();
    s->score[i] = 0.5f*s->score[i] + hits[i]*(64.0f/n);
    if (!i) {
        if (!s->bulk_calls) {
            s->bulk_bytes += slots*seed_bytes;
        }
        ++s->bulk_calls;
        s->bulk_bytes += (experts - slots)*bytes;
    }
}

struct location {
    int layer;
    int projection;
};

struct expert_store {
    expert_policy policy;
    int device;
    char * host = nullptr;
    char * weights = nullptr;
    route_state * states = nullptr;
    planes data[layers] = {};
    std::unordered_map<const void *, location> index;
    std::atomic<cudaStream_t> owner{nullptr};
    cudaEvent_t edge = nullptr;
    cudaStream_t copies = nullptr;
    cudaEvent_t ready[3] = {};
    char * tail[3] = {};
    int queued[3] = {-1, -1, -1};
    size_t prefetched = 0;
    size_t used = 0;
    size_t size = 0;

    void enqueue(int l, int k) {
        const auto & p = data[l];
        const size_t bytes = (experts - p.slots)*p.bytes[k];
        CUDA_CHECK(cudaMemcpyAsync(tail[k], p.host[k] + p.slots*p.bytes[k], bytes, cudaMemcpyHostToDevice, copies));
        CUDA_CHECK(cudaEventRecord(ready[k], copies));
        queued[k] = l;
        prefetched += bytes;
    }

    void stage(cudaStream_t stream, int l, int k, char * dst, bool ahead) {
        if (ahead) {
            if (queued[k] != l) {
                enqueue(l, k);
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, ready[k], 0));
            used += (experts - data[l].slots)*data[l].bytes[k];
        }
        stage_plane<<<dim3(16, experts), 256, 0, stream>>>(states + l, data[l], k, dst, ahead ? tail[k] : nullptr);
        if (ahead) {
            // Reuse the plane only after the gather has finished reading it.
            CUDA_CHECK(cudaEventRecord(ready[k], stream));
            CUDA_CHECK(cudaStreamWaitEvent(copies, ready[k], 0));
            queued[k] = -1;
            if (l + 1 < layers) {
                enqueue(l + 1, k);
            }
        }
    }

    ~expert_store() {
        ggml_cuda_set_device(device);
        if (copies) {
            cudaStreamSynchronize(copies);
            cudaStreamDestroy(copies);
            for (auto event : ready) {
                cudaEventDestroy(event);
            }
            cudaFree(tail[0]);
        }
        if (edge) {
            cudaEventDestroy(edge);
        }
        if (states) {
            cudaFree(states);
        }
        if (weights) {
            cudaFree(weights);
        }
        if (host) {
            cudaFreeHost(host);
        }
    }

    void invalidate() {
        if (owner.load()) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemsetAsync(states, 0, layers*sizeof(route_state), cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            std::fill_n(queued, 3, -1);
            prefetched = used = 0;
        }
    }
};

static std::mutex stores_mutex;
static std::vector<expert_store *> stores;

static void free_store(ggml_backend_buffer_t buffer) {
    std::unique_ptr<expert_store> store(static_cast<expert_store *>(buffer->context));
    std::lock_guard<std::mutex> lock(stores_mutex);
    stores.erase(std::remove(stores.begin(), stores.end(), store.get()), stores.end());
}

static void set_rows(ggml_backend_buffer_t buffer, ggml_tensor * t, const void * src, size_t offset, size_t bytes,
        size_t rows, size_t dst_stride, size_t src_stride) {
    auto * store = static_cast<expert_store *>(buffer->context);
    store->invalidate();
    for (size_t i = 0; i < rows; ++i) {
        memcpy(static_cast<char *>(t->data) + offset + i*dst_stride, static_cast<const char *>(src) + i*src_stride, bytes);
    }
}
} // namespace

void ggml_cuda_expert_cache_stats() {
    std::lock_guard<std::mutex> lock(stores_mutex);
    const int previous = ggml_cuda_get_device();
    for (auto * store : stores) {
        ggml_cuda_set_device(store->device);
        route_state stats[layers];
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(stats, store->states, sizeof(stats), cudaMemcpyDeviceToHost));
        unsigned long long calls = 0, misses = 0, bytes = 0, bulk = 0, splits = 0;
        std::string fills;
        for (const auto & s : stats) {
            if (!fills.empty()) {
                fills += ',';
            }
            fills += std::to_string(s.misses);
            calls += s.calls;
            splits += s.splits;
            misses += s.misses;
            bytes += s.bytes;
            bulk += s.bulk_bytes;
        }
        bulk += store->prefetched - store->used;
        GGML_LOG_INFO("CUDA%d expert layer fills: %s\n", store->device, fills.c_str());
        GGML_LOG_INFO("CUDA%d expert cache cumulative: %llu small dispatches, %llu split, %llu fills, %.2f MiB small, %.2f MiB bulk\n",
                store->device, calls, splits, misses, bytes/1048576.0, bulk/1048576.0);
        GGML_LOG_INFO("CUDA%d expert prefill copies %.2f MiB, consumed %.2f MiB\n",
                store->device, store->prefetched/1048576.0, store->used/1048576.0);
    }
    ggml_cuda_set_device(previous);
}

ggml_backend_buffer_t ggml_cuda_place_experts(ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    const char * option = getenv("GGML_CUDA_QWEN4_EXPERT_CACHE");
    if (!option || (strcmp(option, "160") && strcmp(option, "192"))) {
        return nullptr;
    }
    const int slots = atoi(option) + 32;
    int device = 0;
    while (device < ggml_backend_cuda_get_device_count() && ggml_backend_cuda_buffer_type(device) != buft) {
        ++device;
    }
    if (device == ggml_backend_cuda_get_device_count() || ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_AMPERE_GA10X) {
        return nullptr;
    }
    ggml_tensor * tensors[layers][3] = {};
    size_t bytes = 0;
    int found = 0;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        int l;
        char kind[8] = {};
        if (t->data || t->op != GGML_OP_NONE || t->ne[2] != experts || t->ne[3] != 1 || !ggml_is_contiguous(t) ||
                sscanf(t->name, "blk.%d.ffn_%7[a-z]_exps.weight", &l, kind) != 2 || unsigned(l) >= layers ||
                !strstr(t->name, "_exps.weight")) {
            continue;
        }
        const int k = !strcmp(kind, "gate") ? 0 : !strcmp(kind, "up") ? 1 : !strcmp(kind, "down") ? 2 : -1;
        const auto type = k == 2 ? (l < 16 ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K) : (l < 24 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K);
        if (k < 0 || t->type != type || t->ne[0] != (k == 2 ? 256 : 2048) || t->ne[1] != (k == 2 ? 2048 : 256) || tensors[l][k]) {
            return nullptr;
        }
        tensors[l][k] = t;
        bytes += ggml_nbytes(t);
        ++found;
    }
    if (found != layers*3) {
        return nullptr;
    }
    ggml_cuda_set_device(device);
    std::unique_ptr<expert_store> store(new expert_store);
    store->device = device;
    store->size = bytes;
    const char * ahead = getenv("GGML_CUDA_EXPERT_PREFETCH");
    const bool prefetch = !ahead || atoi(ahead);
    size_t capacity;
    size_t tail_bytes[3];
    auto configure = [&](const char * layout) {
        capacity = 0;
        std::fill_n(tail_bytes, 3, size_t(0));
        for (int l = 0; l < layers; ++l) {
            int n = slots;
            if (layout) {
                char * end;
                const long value = strtol(layout, &end, 10);
                if (value < min_slots || value > max_slots || *end != (l + 1 == layers ? '\0' : ',')) {
                    return false;
                }
                layout = end + 1;
                n = int(value);
            }
            store->data[l].slots = n;
            for (int k = 0; k < 3; ++k) {
                const size_t stride = tensors[l][k]->nb[2];
                capacity += n*stride;
                if (prefetch) {
                    tail_bytes[k] = std::max(tail_bytes[k], (experts - n)*stride);
                }
            }
        }
        return true;
    };
    configure(nullptr);
    const size_t budget = capacity + tail_bytes[0] + tail_bytes[1] + tail_bytes[2];
    const char * layout = getenv("GGML_CUDA_EXPERT_LAYOUT");
    if (layout && (!configure(layout) || capacity + tail_bytes[0] + tail_bytes[1] + tail_bytes[2] > budget)) {
        GGML_LOG_WARN("CUDA%d invalid or oversized expert layout, using uniform placement\n", device);
        configure(nullptr);
        layout = nullptr;
    }
    void * mapped = nullptr;
    if (cudaHostAlloc(&store->host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&mapped, store->host, 0) != cudaSuccess || mapped != store->host ||
            cudaMalloc(&store->weights, capacity) != cudaSuccess ||
            cudaMalloc(&store->states, layers*sizeof(route_state)) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("CUDA%d expert cache allocation failed, using normal placement\n", device);
        return nullptr;
    }
    CUDA_CHECK(cudaMemsetAsync(store->states, 0, layers*sizeof(route_state), cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    ggml_backend_buffer_i iface = {};
    iface.free_buffer = free_store;
    iface.get_base = [](ggml_backend_buffer_t b) -> void * { return static_cast<expert_store *>(b->context)->host; };
    iface.set_tensor_2d = set_rows;
    iface.set_tensor = [](ggml_backend_buffer_t b, ggml_tensor * t, const void * src, size_t off, size_t n) {
        set_rows(b, t, src, off, n, 1, n, n);
    };
    iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * dst, size_t off, size_t n) {
        memcpy(dst, static_cast<const char *>(t->data) + off, n);
    };
    iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        auto * s = static_cast<expert_store *>(b->context);
        s->invalidate();
        memset(s->host, value, s->size);
    };
    size_t staging = 0;
    if (prefetch) {
        size_t offsets[3] = {};
        for (int k = 0; k < 3; ++k) {
            offsets[k] = staging;
            staging += tail_bytes[k];
        }
        if (cudaMalloc(&store->tail[0], staging) == cudaSuccess) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&store->copies, cudaStreamNonBlocking));
            for (int k = 0; k < 3; ++k) {
                store->tail[k] = store->tail[0] + offsets[k];
                CUDA_CHECK(cudaEventCreateWithFlags(&store->ready[k], cudaEventDisableTiming));
            }
        } else {
            (void) cudaGetLastError();
            staging = 0;
            GGML_LOG_WARN("CUDA%d prefill staging unavailable, using mapped gather\n", device);
        }
    }
    auto * buffer = ggml_backend_buffer_init(buft, iface, store.get(), capacity + layers*sizeof(route_state) + staging);
    size_t offset = 0;
    size_t device_offset = 0;
    for (int l = 0; l < layers; ++l) {
        auto & p = store->data[l];
        for (int k = 0; k < 3; ++k) {
            auto * t = tensors[l][k];
            p.host[k] = store->host + offset;
            p.device[k] = store->weights + device_offset;
            device_offset += p.slots*t->nb[2];
            p.bytes[k] = int(t->nb[2]);
            t->buffer = buffer;
            t->data = store->host + offset;
            store->index.emplace(t->data, location{l, k});
            offset += ggml_nbytes(t);
        }
    }
    GGML_ASSERT(device_offset == capacity);
    if (layout) {
        GGML_LOG_INFO("CUDA%d expert layout: %s\n", device, layout);
    }
    GGML_LOG_INFO("CUDA%d expert cache: %d layers, %d slots, %.2f MiB device, %.2f MiB mapped\n",
            device, layers, slots, (capacity + staging)/1048576.0, bytes/1048576.0);
    if (getenv("GGML_CUDA_EXPERT_STATS")) {
        GGML_LOG_INFO("CUDA%d expert policy: reuse=%d early=%d history=%d forecast=%d\n", device,
            store->policy.reuse, store->policy.early, store->policy.history,
            ggml_cuda_expert_feedback_get() != nullptr);
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&store->edge, cudaEventDisableTiming));
    std::lock_guard<std::mutex> lock(stores_mutex);
    stores.push_back(store.release());
    return buffer;
}

bool ggml_cuda_is_cached_expert_weight(const ggml_tensor * weight) {
    return weight->buffer && weight->buffer->iface.free_buffer == free_store;
}

bool ggml_cuda_cached_experts(ggml_cuda_expert_mm mm, ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * x, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (!ggml_cuda_is_cached_expert_weight(w)) {
        return false;
    }
    auto & store = *static_cast<expert_store *>(w->buffer->context);
    const auto it = store.index.find(w->data);
    if (it == store.index.end() || w->ne[2] != experts || ctx.device != store.device ||
            !ggml_is_matrix(ids) || ids->ne[0] != 8 || ids->type != GGML_TYPE_I32 || ids->nb[0] != 4 ||
            (fusion && (fusion->x_scale || fusion->gate_scale || fusion->gate_bias || fusion->x_bias || fusion->shared_up))) {
        return false;
    }
    const int layer = it->second.layer;
    const auto & p = store.data[layer];
    const int slots = p.slots;
    ggml_tensor weight = *w, gate = {}, mapped = *ids;
    ggml_cuda_mm_fusion_args_host args = {};
    if (fusion) {
        args = *fusion;
        if (fusion->gate) {
            if (it->second.projection != 1 || fusion->gate->data != p.host[0]) {
                return false;
            }
            gate = *fusion->gate;
            args.gate = &gate;
        }
    }
    ggml_cuda_pool_alloc<char> bulk;
    cudaStream_t owner = nullptr;
    if (!store.owner.compare_exchange_strong(owner, ctx.stream()) && owner != ctx.stream()) {
        return false;
    }
    auto * s = store.states + layer;
    const int plane = it->second.projection;
    const int stride = int(ids->nb[1]/4);
    const int total = p.bytes[0] + p.bytes[1] + p.bytes[2];
    static const bool overlap = !getenv("GGML_CUDA_EXPERT_SERIAL") || !atoi(getenv("GGML_CUDA_EXPERT_SERIAL"));
    static const bool hot_first = getenv("GGML_CUDA_EXPERT_HOT_FIRST") && atoi(getenv("GGML_CUDA_EXPERT_HOT_FIRST"));
    const bool fork = overlap && args.gate && ids->ne[1] <= 8 && ctx.curr_stream_no == 0;
    const bool split = fork && hot_first && mm == ggml_cuda_mul_mat_q_few;
    const bool early = store.policy.early;
    auto * batch = ggml_cuda_expert_batch::current;
    const bool paired = store.policy.reuse && batch && args.gate && ids->ne[1] <= 8;
    const bool down = batch && plane == 2 && batch->state == s && batch->ids == ids &&
                      batch->activation == x && batch->stream == ctx.stream();
    if (batch) {
        batch->state = paired ? s : nullptr;
        batch->ids = ids;
        batch->activation = dst;
        batch->stream = ctx.stream();
    }
    if (ids->ne[1] > 8) {
        // Large batches can select all experts. Stage complete planes in stream-local scratch.
        const size_t bytes = ggml_nbytes(w);
        weight.data = bulk.alloc(ctx.pool(), bytes*(args.gate ? 2 : 1));
        const dim3 grid(16, experts);
        seed_slots<<<grid, 256, 0, ctx.stream()>>>(s, p);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (store.copies) {
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
        }
        const bool ahead = store.copies && capture == cudaStreamCaptureStatusNone && ids->ne[1] >= 256;
        if (ahead && ids->ne[1] >= 2048) {
            restore_prefix<<<1, 1, 0, ctx.stream()>>>(s, total, slots);
            fill_routes<<<128, 128, 0, ctx.stream()>>>(s, p, 0, 3);
        }
        store.stage(ctx.stream(), layer, plane, static_cast<char *>(weight.data), ahead);
        if (args.gate) {
            gate.data = bulk.get() + bytes;
            store.stage(ctx.stream(), layer, 0, static_cast<char *>(gate.data), ahead);
        }
        finish_batch<<<1, experts, 0, ctx.stream()>>>(s, static_cast<const int *>(ids->data), stride,
                ids->ne[1], p.bytes[plane]*(args.gate ? 2 : 1), total, slots);
    } else {
        if (!down) {
            const float decay = store.policy.history ? 0.99f : 0.93f;
            const auto * feedback = ggml_cuda_expert_feedback_get();
            plan_routes<<<1, experts, 0, ctx.stream()>>>(s, static_cast<const int *>(ids->data), stride, ids->ne[1]*8, total, split, slots, paired, decay, feedback ? feedback->forecast[layer] : nullptr);
        }
        mapped.data = s->ids;
        mapped.nb[1] = 8*sizeof(int);
        mapped.nb[2] = mapped.nb[3] = mapped.nb[1]*ids->ne[1];
        weight.data = p.device[it->second.projection];
        weight.ne[2] = slots;
        weight.nb[3] = slots*weight.nb[2];
        if (args.gate) {
            gate.data = p.device[0];
            gate.ne[2] = slots;
            gate.nb[3] = slots*gate.nb[2];
        }
        if (!down && !split && !(fork && early)) {
            fill_routes<<<128, 128, 0, ctx.stream()>>>(s, p, 0, fork ? 2 : 3);
        }
        if (fork) {
            auto stream = ctx.stream(ctx.device, 2);
            CUDA_CHECK(cudaEventRecord(store.edge, ctx.stream()));
            CUDA_CHECK(cudaStreamWaitEvent(stream, store.edge, 0));
            if (split) {
                fill_routes<<<128, 128, 0, stream>>>(s, p, 0, 2);
                CUDA_CHECK(cudaEventRecord(store.edge, stream));
                mapped.data = s->hot;
                ggml_cuda_mul_mat_q_few_partial(ctx, &weight, x, &mapped, dst, &args);
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), store.edge, 0));
                mapped.data = s->cold;
            }
            fill_routes<<<128, 128, 0, stream>>>(s, p, 2, 3);
            CUDA_CHECK(cudaEventRecord(store.edge, stream));
            if (early && !split) {
                fill_routes<<<128, 128, 0, ctx.stream()>>>(s, p, 0, 2);
            }
        }
    }
    if (split) {
        ggml_cuda_mul_mat_q_few_partial(ctx, &weight, x, &mapped, dst, &args);
    } else {
        mm(ctx, &weight, x, &mapped, dst, fusion ? &args : nullptr);
    }
    if (fork) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), store.edge, 0));
    }
    return true;
}
#else
void ggml_cuda_expert_cache_stats() {}
bool ggml_cuda_is_cached_expert_weight(const ggml_tensor *) {
    return false;
}
ggml_backend_buffer_t ggml_cuda_place_experts(ggml_context *, ggml_backend_buffer_type_t) {
    return nullptr;
}
bool ggml_cuda_cached_experts(ggml_cuda_expert_mm, ggml_backend_cuda_context &, const ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_cuda_mm_fusion_args_host *) {
    return false;
}
#endif
