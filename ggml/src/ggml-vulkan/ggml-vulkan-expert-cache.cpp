#include "ggml-vulkan-expert-cache.h"

#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kLayers = 40;
constexpr int kExperts = 256;
constexpr int kMinSlots = 64; // a small batch can route to 64 distinct experts
constexpr int kMaxSlots = 252;
constexpr int kRoutes = 64;
constexpr int kMaxLoad = kExperts - 32;

struct vk_u64_pair {
    uint32_t lo;
    uint32_t hi;

    uint64_t value() const { return (uint64_t(hi) << 32) | uint64_t(lo); }
};

// Must match the storage buffer layout in expert_cache_*.comp.
// ids is first so its buffer offset is always 0 for minStorageBufferOffsetAlignment.
struct vk_route_state {
    int32_t ids[kRoutes];
    int32_t slot_plus_one[kExperts];
    int32_t owner_plus_one[kMaxSlots];
    float score[kExperts];
    int32_t load[kMaxLoad];
    int32_t count;
    int32_t pad; // uvec2 is 8-byte aligned in std430
    vk_u64_pair calls;
    vk_u64_pair misses;
    vk_u64_pair bytes;
    vk_u64_pair bulk_bytes;
    vk_u64_pair bulk_calls;
};

static_assert(offsetof(vk_route_state, calls) == 4216 && sizeof(vk_route_state) == 4256, "must match std430 layout");

static constexpr size_t kIdsOffset = 0;

struct vk_plan_push_constants {
    int32_t stride;
    int32_t n;
    uint32_t bytes;
    int32_t slots;
    int32_t paired;
    float decay;
};

struct vk_copy_push_constants {
    int32_t mode;
    int32_t slots;
    uint32_t bytes;
    uint32_t n_experts;
};

struct vk_finish_push_constants {
    int32_t stride;
    int32_t n;
    uint32_t bytes;
    uint32_t seed_bytes;
    int32_t slots;
};

struct vk_plane_buffers {
    void * host_ptr = nullptr;
    size_t host_bytes = 0;
    size_t host_alloc_bytes = 0;
    size_t expert_bytes = 0;
    vk_buffer host_buf;
    vk_buffer dev_buf;
};

struct vk_layer_cache {
    int slots = 0;
    vk_plane_buffers planes[3];
    vk_buffer state_buf;
};

struct vk_expert_location {
    int layer;
    int projection;
};

struct vk_expert_store : ggml_backend_vk_buffer_context {
    vk_expert_store(vk_device dev, std::string name) : ggml_backend_vk_buffer_context(dev, vk_buffer(), name) {}
    vk_device device;
    bool reuse = true;
    bool history = false;
    vk_layer_cache layers[kLayers];
    vk_buffer bulk_buf; // Reusable full-plane scratch for large batches.
    size_t bulk_size = 0;
    size_t total_device_bytes = 0;
    size_t total_host_bytes = 0;
    std::unordered_map<const void *, vk_expert_location> index;

    ~vk_expert_store() {
        if (device) {
            std::lock_guard<std::recursive_mutex> guard(device->mutex);
            device->device.waitIdle();
        }
        if (bulk_buf) {
            ggml_vk_destroy_buffer(bulk_buf);
        }
        for (auto & layer : layers) {
            if (layer.state_buf) {
                ggml_vk_destroy_buffer(layer.state_buf);
            }
            for (auto & p : layer.planes) {
                if (p.dev_buf) {
                    ggml_vk_destroy_buffer(p.dev_buf);
                }
                p.host_buf.reset();
                if (p.host_ptr) {
                    ggml_vk_host_free(p.host_ptr);
                    p.host_ptr = nullptr;
                }
            }
        }
    }

    void invalidate() {
        if (!device) {
            return;
        }
        std::lock_guard<std::recursive_mutex> guard(device->mutex);
        device->device.waitIdle();
        for (auto & layer : layers) {
            if (layer.state_buf) {
                ggml_vk_buffer_memset(layer.state_buf, 0, 0, sizeof(vk_route_state));
            }
        }
    }
};

static std::mutex g_vk_stores_mutex;
static std::vector<vk_expert_store *> g_vk_stores;

static void vk_free_expert_store(ggml_backend_buffer_t buffer) {
    std::unique_ptr<vk_expert_store> store(static_cast<vk_expert_store *>(buffer->context));
    std::lock_guard<std::mutex> lock(g_vk_stores_mutex);
    g_vk_stores.erase(std::remove(g_vk_stores.begin(), g_vk_stores.end(), store.get()), g_vk_stores.end());
}

static void vk_expert_set_rows(ggml_backend_buffer_t buffer, ggml_tensor * t, const void * src,
        size_t offset, size_t bytes, size_t rows, size_t dst_stride, size_t src_stride) {
    auto * store = static_cast<vk_expert_store *>(buffer->context);
    store->invalidate();
    for (size_t i = 0; i < rows; ++i) {
        memcpy(static_cast<char *>(t->data) + offset + i * dst_stride,
               static_cast<const char *>(src) + i * src_stride, bytes);
    }
}

static size_t align_up(size_t v, size_t align) {
    return align > 1 ? (v + align - 1) & ~(align - 1) : v;
}

static int parse_slot_count(const char * option) {
    if (!option || !*option) {
        return 0;
    }
    char * end = nullptr;
    long val = strtol(option, &end, 10);
    if (!end || *end != '\0' || val == 0) {
        return 0;
    }
    // Accept exact slot count or CUDA-style budget (160 -> 192, 192 -> 224) when unset/small.
    if (val < kMinSlots || val > kMaxSlots) {
        return 0;
    }
    return int(val);
}

static bool parse_layout(const char * layout, int default_slots, int out_slots[kLayers]) {
    if (!layout || !*layout) {
        for (int l = 0; l < kLayers; ++l) {
            out_slots[l] = default_slots;
        }
        return true;
    }
    for (int l = 0; l < kLayers; ++l) {
        char * end = nullptr;
        long val = strtol(layout, &end, 10);
        // kExperts slots: the layer stays in device memory and is not cached
        if (val < kMinSlots || (val > kMaxSlots && val != kExperts) || *end != (l + 1 == kLayers ? '\0' : ',')) {
            return false;
        }
        out_slots[l] = int(val);
        layout = end + 1;
    }
    return true;
}

static vk_device find_vk_device_for_buft(ggml_backend_buffer_type_t buft) {
    const int count = ggml_vk_get_device_count();
    for (int i = 0; i < count; ++i) {
        if (ggml_backend_vk_buffer_type(i) == buft) {
            return ggml_vk_get_device(i);
        }
    }
    return nullptr;
}

} // namespace

void ggml_vk_expert_cache_stats() {
    std::lock_guard<std::mutex> lock(g_vk_stores_mutex);
    for (auto * store : g_vk_stores) {
        std::lock_guard<std::recursive_mutex> guard(store->device->mutex);
        store->device->device.waitIdle();

        uint64_t calls = 0, misses = 0, bytes = 0, bulk = 0;
        std::string fills;
        vk_route_state state = {};
        for (int l = 0; l < kLayers; ++l) {
            if (!store->layers[l].state_buf) {
                fills += l ? ",0" : "0";
                continue;
            }
            ggml_vk_buffer_read(store->layers[l].state_buf, 0, &state, sizeof(state));
            if (!fills.empty()) {
                fills += ',';
            }
            const uint64_t m = state.misses.value();
            fills += std::to_string(m);
            calls += state.calls.value();
            misses += m;
            bytes += state.bytes.value();
            bulk += state.bulk_bytes.value();
        }
        GGML_LOG_INFO("Vulkan%zu expert layer fills: %s\n", store->device->idx, fills.c_str());
        GGML_LOG_INFO("Vulkan%zu expert cache cumulative: %llu small dispatches, %llu fills, %.2f MiB small, %.2f MiB bulk\n",
                store->device->idx,
                (unsigned long long) calls,
                (unsigned long long) misses,
                bytes / 1048576.0,
                bulk / 1048576.0);
    }
}

ggml_backend_buffer_t ggml_vk_place_experts(ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    const char * option = getenv("GGML_VK_QWEN4_EXPERT_CACHE");
    const bool vk_env = option && *option;
    if (!vk_env) {
        option = getenv("GGML_CUDA_QWEN4_EXPERT_CACHE");
    }
    int slots = parse_slot_count(option);
    if (slots == 0) {
        return nullptr;
    }
    // Preserve CUDA's +32 spare-slot convention when invoked via the legacy CUDA env var.
    if (!vk_env && (slots == 160 || slots == 192)) {
        slots += 32;
    }

    vk_device device = find_vk_device_for_buft(buft);
    if (!device || !device->external_memory_host) {
        if (device && !device->external_memory_host) {
            GGML_LOG_WARN("Vulkan%zu expert cache requires VK_EXT_external_memory_host, using normal placement\n", device->idx);
        }
        return nullptr;
    }
    if (!device->pipeline_expert_cache_plan || !device->pipeline_expert_cache_copy || !device->pipeline_expert_cache_finish) {
        GGML_LOG_WARN("Vulkan%zu expert cache shaders unavailable, using normal placement\n", device->idx);
        return nullptr;
    }

    ggml_tensor * tensors[kLayers][3] = {};
    int found = 0;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        int l = 0;
        char kind[8] = {};
        if (t->data || t->op != GGML_OP_NONE || t->ne[2] != kExperts || t->ne[3] != 1 || !ggml_is_contiguous(t) ||
                sscanf(t->name, "blk.%d.ffn_%7[a-z]_exps.weight", &l, kind) != 2 || unsigned(l) >= kLayers ||
                !strstr(t->name, "_exps.weight")) {
            continue;
        }
        const int k = !strcmp(kind, "gate") ? 0 : !strcmp(kind, "up") ? 1 : !strcmp(kind, "down") ? 2 : -1;
        if (k < 0 || tensors[l][k] || (t->nb[2] % 16) != 0) {
            return nullptr;
        }
        tensors[l][k] = t;
        ++found;
    }
    if (found != kLayers * 3) {
        return nullptr;
    }

    int layer_slots[kLayers];
    const char * layout = getenv("GGML_VK_EXPERT_LAYOUT");
    if (!layout || !*layout) {
        layout = getenv("GGML_CUDA_EXPERT_LAYOUT");
    }
    if (!parse_layout(layout, slots, layer_slots)) {
        GGML_LOG_WARN("Vulkan%zu invalid expert layout, using uniform %d slots\n", device->idx, slots);
        parse_layout(nullptr, slots, layer_slots);
        layout = nullptr;
    }

    std::unique_ptr<vk_expert_store> store(new vk_expert_store(device, "expert_cache"));
    store->device = device;
    const char * reuse_env = getenv("GGML_CUDA_EXPERT_REUSE");
    store->reuse = !reuse_env || atoi(reuse_env) != 0;
    const char * hist_env = getenv("GGML_CUDA_EXPERT_HISTORY");
    store->history = hist_env && atoi(hist_env) != 0;

    const size_t import_align = std::max<size_t>(device->min_imported_host_pointer_alignment, 16);
    size_t max_plane_bytes = 0;

    try {
        for (int l = 0; l < kLayers; ++l) {
            auto & lc = store->layers[l];
            lc.slots = layer_slots[l];
            if (lc.slots == kExperts) {
                continue;
            }
            lc.state_buf = ggml_vk_create_buffer_device(device, sizeof(vk_route_state));
            ggml_vk_buffer_memset(lc.state_buf, 0, 0, sizeof(vk_route_state));
            store->total_device_bytes += sizeof(vk_route_state);

            for (int k = 0; k < 3; ++k) {
                auto * t = tensors[l][k];
                auto & p = lc.planes[k];
                p.expert_bytes = t->nb[2];
                p.host_bytes = ggml_nbytes(t);
                p.host_alloc_bytes = align_up(p.host_bytes, import_align);
                const size_t dev_bytes = size_t(lc.slots) * p.expert_bytes;

                if (dev_bytes > device->properties.limits.maxStorageBufferRange ||
                        p.host_alloc_bytes > device->properties.limits.maxStorageBufferRange) {
                    GGML_LOG_WARN("Vulkan%zu expert plane exceeds maxStorageBufferRange, using normal placement\n", device->idx);
                    return nullptr;
                }

                p.host_ptr = ggml_vk_host_malloc(p.host_alloc_bytes);
                if (!p.host_ptr) {
                    GGML_LOG_WARN("Vulkan%zu expert host allocation failed, using normal placement\n", device->idx);
                    return nullptr;
                }
                size_t host_offset = 0;
                ggml_vk_host_get(device, p.host_ptr, p.host_buf, host_offset); // owned by the host allocation
                GGML_ASSERT(host_offset == 0);
                if (!p.host_buf) {
                    GGML_LOG_WARN("Vulkan%zu expert host buffer import failed, using normal placement\n", device->idx);
                    return nullptr;
                }
                p.dev_buf = ggml_vk_create_buffer_device(device, dev_bytes);

                max_plane_bytes = std::max(max_plane_bytes, p.host_bytes);
                store->total_device_bytes += dev_bytes;
                store->total_host_bytes += p.host_alloc_bytes;
            }
        }

        store->bulk_size = align_up(max_plane_bytes, 16);
        store->bulk_buf = ggml_vk_create_buffer_device(device, store->bulk_size);
        store->total_device_bytes += store->bulk_size;
    } catch (const std::exception & e) {
        GGML_LOG_WARN("Vulkan%zu expert cache allocation failed (%s), using normal placement\n", device->idx, e.what());
        return nullptr;
    }

    ggml_backend_buffer_i iface = {};
    iface.free_buffer = vk_free_expert_store;
    iface.get_base = nullptr; // no single base address
    iface.set_tensor_2d = vk_expert_set_rows;
    iface.set_tensor = [](ggml_backend_buffer_t b, ggml_tensor * t, const void * src, size_t off, size_t n) {
        vk_expert_set_rows(b, t, src, off, n, 1, n, n);
    };
    iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * dst, size_t off, size_t n) {
        memcpy(dst, static_cast<const char *>(t->data) + off, n);
    };
    iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        auto * s = static_cast<vk_expert_store *>(b->context);
        s->invalidate();
        for (auto & lc : s->layers) {
            for (auto & p : lc.planes) {
                if (p.host_ptr) {
                    memset(p.host_ptr, value, p.host_bytes);
                }
            }
        }
    };

    auto * buffer = ggml_backend_buffer_init(buft, iface, store.get(), store->total_device_bytes);
    for (int l = 0; l < kLayers; ++l) {
        for (int k = 0; k < 3 && layer_slots[l] != kExperts; ++k) {
            auto * t = tensors[l][k];
            t->buffer = buffer;
            t->data = store->layers[l].planes[k].host_ptr;
            store->index.emplace(t->data, vk_expert_location{l, k});
        }
    }

    if (layout) {
        GGML_LOG_INFO("Vulkan%zu expert layout: %s\n", device->idx, layout);
    }
    GGML_LOG_INFO("Vulkan%zu expert cache: %d layers, %d slots, %.2f MiB device, %.2f MiB host-imported\n",
            device->idx, kLayers, slots,
            store->total_device_bytes / 1048576.0,
            store->total_host_bytes / 1048576.0);

    std::lock_guard<std::mutex> lock(g_vk_stores_mutex);
    g_vk_stores.push_back(store.release());
    return buffer;
}

void ggml_vk_expert_cache_begin_graph(ggml_backend_vk_context * ctx) {
    ctx->expert_batch_state = nullptr;
    ctx->expert_batch_ids = nullptr;
}

void ggml_vk_expert_cache_end_node(ggml_backend_vk_context * ctx) {
    ctx->expert_override_src0_tensor = nullptr;
    ctx->expert_override_src0_buf = nullptr;
    ctx->expert_override_src0_offset = 0;
    ctx->expert_override_src0_size = 0;
    ctx->expert_override_ids_tensor = nullptr;
    ctx->expert_override_ids_buf = nullptr;
    ctx->expert_override_ids_offset = 0;
    ctx->expert_override_ids_size = 0;
}

bool ggml_vk_expert_cache_prepare(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * src0,
    const ggml_tensor * ids,
    int & out_slots) {
    if (!src0->buffer || src0->buffer->iface.free_buffer != vk_free_expert_store) {
        return false;
    }
    auto & store = *static_cast<vk_expert_store *>(src0->buffer->context);
    const auto it = store.index.find(src0->data);
    if (it == store.index.end() || src0->ne[2] != kExperts || ctx->device != store.device ||
            !ggml_is_matrix(ids) || ids->ne[0] != 8 || ids->type != GGML_TYPE_I32 || ids->nb[0] != 4) {
        return false;
    }

    const int layer = it->second.layer;
    const int plane = it->second.projection;
    auto & lc = store.layers[layer];
    auto & p = lc.planes[plane];
    const int slots = lc.slots;
    const int stride = int(ids->nb[1] / sizeof(int32_t));
    const uint32_t total_expert_bytes = uint32_t(lc.planes[0].expert_bytes + lc.planes[1].expert_bytes + lc.planes[2].expert_bytes);

    vk_subbuffer d_ids = ggml_vk_tensor_subbuffer(ctx, ids, true);
    vk_subbuffer d_state = { lc.state_buf, 0, sizeof(vk_route_state) };

    if (ids->ne[1] > 8) {
        // Large batch: seed once, stage all experts for this plane into bulk_buf, then update scores.
        ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_expert_cache_copy, 4);
        ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_expert_cache_finish, 1);

        // Wait for any previous matmul reading the reusable bulk_buf before overwriting it.
        ggml_vk_sync_buffers(ctx, subctx);

        vk_subbuffer d_bulk = { store.bulk_buf, 0, p.host_bytes };
        for (int k = 0; k < 3; ++k) {
            auto & pk = lc.planes[k];
            vk_copy_push_constants seed_pc = { 1, slots, uint32_t(pk.expert_bytes), uint32_t(kExperts) };
            ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_expert_cache_copy,
                { d_state,
                  vk_subbuffer{ pk.host_buf, 0, pk.host_bytes },
                  vk_subbuffer{ pk.dev_buf, 0, size_t(slots) * pk.expert_bytes },
                  d_bulk },
                seed_pc, { 16 * 256, uint32_t(kExperts), 1 });
        }
        ggml_vk_sync_buffers(ctx, subctx);

        vk_copy_push_constants stage_pc = { 2, slots, uint32_t(p.expert_bytes), uint32_t(kExperts) };
        ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_expert_cache_copy,
            { d_state,
              vk_subbuffer{ p.host_buf, 0, p.host_bytes },
              vk_subbuffer{ p.dev_buf, 0, size_t(slots) * p.expert_bytes },
              d_bulk },
            stage_pc, { 16 * 256, uint32_t(kExperts), 1 });

        vk_finish_push_constants fin_pc = {
            stride, int32_t(ids->ne[1]), uint32_t(p.expert_bytes), total_expert_bytes, slots
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_expert_cache_finish,
            { d_state, d_ids }, fin_pc, { 256, 1, 1 });

        ggml_vk_sync_buffers(ctx, subctx);

        ctx->expert_override_src0_tensor = src0;
        ctx->expert_override_src0_buf = store.bulk_buf;
        ctx->expert_override_src0_offset = 0;
        ctx->expert_override_src0_size = p.host_bytes;
        out_slots = kExperts;
        return true;
    }

    // Small batch (<= 8 tokens): plan routes, refill missing experts into device slots, remap ids.
    const bool reuse_plan = store.reuse &&
        ctx->expert_batch_state == &lc &&
        ctx->expert_batch_ids == ids &&
        plane != 0;

    if (!reuse_plan) {
        const float decay = store.history ? 0.99f : 0.93f;
        const bool paired = store.reuse && plane != 2;
        vk_plan_push_constants plan_pc = {
            stride, int32_t(ids->ne[1] * 8), total_expert_bytes, slots, paired ? 1 : 0, decay
        };
        ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_expert_cache_plan, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_expert_cache_plan,
            { d_state, d_ids }, plan_pc, { 256, 1, 1 });
        ggml_vk_sync_buffers(ctx, subctx);

        for (int k = 0; k < 3; ++k) {
            auto & pk = lc.planes[k];
            vk_copy_push_constants fill_pc = { 0, slots, uint32_t(pk.expert_bytes), uint32_t(kExperts) };
            ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_expert_cache_copy, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_expert_cache_copy,
                { d_state,
                  vk_subbuffer{ pk.host_buf, 0, pk.host_bytes },
                  vk_subbuffer{ pk.dev_buf, 0, size_t(slots) * pk.expert_bytes },
                  vk_subbuffer{ store.bulk_buf, 0, 16 } },
                fill_pc, { 128 * 128, 1, 1 });
        }
        ggml_vk_sync_buffers(ctx, subctx);
    }

    ctx->expert_batch_state = (store.reuse && plane != 2) ? &lc : nullptr;
    ctx->expert_batch_ids = ids;

    ctx->expert_override_src0_tensor = src0;
    ctx->expert_override_src0_buf = p.dev_buf;
    ctx->expert_override_src0_offset = 0;
    ctx->expert_override_src0_size = size_t(slots) * p.expert_bytes;

    ctx->expert_override_ids_tensor = ids;
    ctx->expert_override_ids_buf = lc.state_buf;
    ctx->expert_override_ids_offset = kIdsOffset;
    ctx->expert_override_ids_size = size_t(ids->ne[1]) * 8 * sizeof(int32_t);

    out_slots = slots;
    return true;
}
