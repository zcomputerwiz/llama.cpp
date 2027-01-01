#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();
bool ggml_cuda_qwen4_hc_mmq_enabled();
bool ggml_cuda_qwen4_hc_fuse_enabled();
int  ggml_cuda_moe_grouped_min();
int  ggml_cuda_moe_grouped_glu_min();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    static constexpr size_t H2D_STAGE_CHUNK_BYTES = 2 * 1024 * 1024;
    static constexpr int    H2D_STAGE_NCHUNKS     = 4;
    static constexpr size_t H2D_STAGE_MAX_COPY    = 1024 * 1024;

    char *       h2d_stage_buf = nullptr;
    size_t       h2d_stage_off = 0;
    int          h2d_stage_chunk = 0;
    cudaEvent_t  h2d_stage_events[H2D_STAGE_NCHUNKS] = {};
    bool         h2d_stage_chunk_active[H2D_STAGE_NCHUNKS] = {};
    cudaStream_t h2d_stage_stream = nullptr;

    // Small uploads wait here and go out in one driver call, since every submission is slow on WDDM.
    // stream() flushes them, so later work on the stream always sees the data.
    static constexpr int    H2D_BATCH_MAX_COUNT = 32;
    static constexpr size_t H2D_BATCH_MAX_COPY  = 64 * 1024;

    void *       h2d_batch_dst[H2D_BATCH_MAX_COUNT] = {};
    const void * h2d_batch_src[H2D_BATCH_MAX_COUNT] = {};
    size_t       h2d_batch_size[H2D_BATCH_MAX_COUNT] = {};
    int          h2d_batch_count = 0;
    cudaStream_t h2d_batch_stream = nullptr;

    void h2d_batch_flush();

    // returns false if the copy must be submitted directly
    bool h2d_batch_add(void * dst, const void * data, size_t size);

    void * stage_h2d(const void * data, size_t row_bytes, cudaStream_t s, size_t rows = 1, size_t pitch = 0) {
        GGML_ASSERT(row_bytes && rows && rows <= H2D_STAGE_MAX_COPY / row_bytes);
        const size_t size = row_bytes * rows;
        if (h2d_stage_buf == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaMallocHost(&h2d_stage_buf, H2D_STAGE_CHUNK_BYTES * H2D_STAGE_NCHUNKS));
            for (int i = 0; i < H2D_STAGE_NCHUNKS; ++i) {
                CUDA_CHECK(cudaEventCreateWithFlags(&h2d_stage_events[i], cudaEventDisableTiming));
            }
        }
        if (h2d_stage_stream != nullptr && h2d_stage_stream != s) {
            CUDA_CHECK(cudaStreamSynchronize(h2d_stage_stream));
            for (int i = 0; i < H2D_STAGE_NCHUNKS; ++i) {
                h2d_stage_chunk_active[i] = false;
            }
            h2d_stage_off = 0;
        }
        h2d_stage_stream = s;

        const size_t padded = (size + 63) & ~size_t(63);
        if (h2d_stage_off + padded > H2D_STAGE_CHUNK_BYTES) {
            h2d_batch_flush();
            CUDA_CHECK(cudaEventRecord(h2d_stage_events[h2d_stage_chunk], s));
            h2d_stage_chunk_active[h2d_stage_chunk] = true;
            h2d_stage_chunk = (h2d_stage_chunk + 1) % H2D_STAGE_NCHUNKS;
            if (h2d_stage_chunk_active[h2d_stage_chunk]) {
                CUDA_CHECK(cudaEventSynchronize(h2d_stage_events[h2d_stage_chunk]));
                h2d_stage_chunk_active[h2d_stage_chunk] = false;
            }
            h2d_stage_off = 0;
        }
        char * dst_host = h2d_stage_buf + size_t(h2d_stage_chunk) * H2D_STAGE_CHUNK_BYTES + h2d_stage_off;
        if (rows == 1 || pitch == row_bytes) {
            memcpy(dst_host, data, size);
        } else {
            for (size_t i = 0; i < rows; ++i) {
                memcpy(dst_host + i * row_bytes, static_cast<const char *>(data) + i * pitch, row_bytes);
            }
        }
        h2d_stage_off += padded;
        return dst_host;
    }

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;
    uint64_t cuda_graph_invalidation_gen = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (h2d_batch_count > 0) {
            h2d_batch_flush();
        }
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }

    // Cache the quantized src1 activations on stream 0 so sibling GEMMs on the same layer reuse Q8_1 inputs.
    struct mmq_few_src1_cache_state {
        static constexpr size_t CAPACITY = 2 * 1024 * 1024;
        static constexpr size_t ROUTE_CAPACITY = 4096;

        static bool reuse_routes() {
            static const char * option = std::getenv("GGML_CUDA_MOE_ROUTE_MAP");
            const int mode = option ? std::atoi(option) : 0;
            return mode == 2 || mode == 3 || mode == 4;
        }

        struct route_map_key {
            const ggml_tensor * ids = nullptr;
            const void * data = nullptr;
            size_t bytes = 0;
            int64_t experts = 0;
            int n_expert_used = 0;
            int n_tokens = 0;
            int64_t si1 = 0;
            int npairs_max = 0;
        };

        route_map_key routes;
        route_map_key pending_routes;

        int4 *       dev_ptr     = nullptr;
        const void * src1_data   = nullptr;
        size_t       src1_bytes  = 0;
        ggml_type    src1_type   = GGML_TYPE_COUNT;
        int          ds_layout   = -1;
        bool         nvfp4_order = false;
        int64_t      ne10        = 0;
        int64_t      ne11        = 0;
        int64_t      ne12        = 0;
        int64_t      ne13        = 0;
        size_t       s11         = 0;
        size_t       s12         = 0;
        size_t       s13         = 0;
        int          nunits      = 0;
        int          ncg         = 0;

        const void * pending     = nullptr; // src1_data once all writes of the current fusion are known

        void reset_key() {
            src1_data = nullptr;
            pending   = nullptr;
            routes.ids = nullptr;
            pending_routes.ids = nullptr;
        }

        bool matches(const ggml_tensor * src1, int layout, bool nvfp4, int n_units, int n_groups) const {
            const size_t ts = ggml_type_size(src1->type);
            return src1_data == src1->data && src1_bytes == ggml_nbytes(src1) && src1_type == src1->type &&
                ds_layout == layout && nvfp4_order == nvfp4 && nunits == n_units && ncg == n_groups &&
                ne10 == src1->ne[0] && ne11 == src1->ne[1] && ne12 == src1->ne[2] && ne13 == src1->ne[3] &&
                s11 == src1->nb[1]/ts && s12 == src1->nb[2]/ts && s13 == src1->nb[3]/ts;
        }

        void set_key(const ggml_tensor * src1, int layout, bool nvfp4, int n_units, int n_groups) {
            const size_t ts = ggml_type_size(src1->type);
            src1_data   = src1->data;
            src1_bytes  = ggml_nbytes(src1);
            src1_type   = src1->type;
            ds_layout   = layout;
            nvfp4_order = nvfp4;
            nunits      = n_units;
            ncg         = n_groups;
            ne10        = src1->ne[0];
            ne11        = src1->ne[1];
            ne12        = src1->ne[2];
            ne13        = src1->ne[3];
            s11         = src1->nb[1]/ts;
            s12         = src1->nb[2]/ts;
            s13         = src1->nb[3]/ts;
        }

        // For a fused kernel that writes src1 and its quantized values: the key becomes valid after the invalidation for this fusion.
        void set_key_pending(const ggml_tensor * src1, int layout, bool nvfp4, int n_units, int n_groups) {
            set_key(src1, layout, nvfp4, n_units, n_groups);
            pending   = src1_data;
            src1_data = nullptr;
        }

        void set_routes_pending(const ggml_tensor * ids, size_t bytes, int64_t experts,
                int n_expert_used, int n_tokens, int64_t si1, int npairs_max) {
            routes.ids = nullptr;
            pending_routes = {ids, ids->data, bytes, experts, n_expert_used, n_tokens, si1, npairs_max};
        }

        void commit_pending() {
            if (pending) {
                src1_data = pending;
                pending   = nullptr;
            }
            if (pending_routes.ids) {
                routes = pending_routes;
                pending_routes.ids = nullptr;
            }
        }

        void invalidate_write(const ggml_tensor * tensor) {
            if (!src1_data && !routes.ids) {
                return;
            }
            const void * data = tensor->data;
            const size_t nbytes = ggml_nbytes(tensor);
            if (!data || nbytes == 0) {
                return;
            }
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(src1_data);
            const uintptr_t a1 = a0 + src1_bytes;
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(data);
            const uintptr_t b1 = b0 + nbytes;
            if (a0 < b1 && b0 < a1) {
                src1_data = nullptr;
            }
            if (routes.ids) {
                const uintptr_t ids_begin = reinterpret_cast<uintptr_t>(routes.data);
                if (ids_begin < b1 && b0 < ids_begin + routes.bytes) {
                    routes.ids = nullptr;
                }
            }
        }

        bool attempted = false;

        void ensure_alloc(int dev) {
            if (attempted) {
                return;
            }
            attempted = true;
            const char * value = std::getenv("GGML_CUDA_MMQ_FEW_CACHE");
            if (value && std::atoi(value) == 0) {
                return;
            }
            ggml_cuda_set_device(dev);
            const auto status = cudaMalloc(&dev_ptr, CAPACITY + (reuse_routes() ? ROUTE_CAPACITY : 0));
            if (status == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                dev_ptr = nullptr;
                return;
            }
            CUDA_CHECK(status);
        }

        void free_mem(int dev) {
            if (dev_ptr != nullptr) {
                ggml_cuda_set_device(dev);
                CUDA_CHECK(cudaFree(dev_ptr));
                dev_ptr = nullptr;
            }
            reset_key();
        }
    } mmq_few_src1_cache;

    // Set by a fusion for the next FLASH_ATTN_EXT: its last kernel can also store result*sigmoid(gate) and the quantized values, it then resets this.
    struct fattn_gate_state {
        const float * gate   = nullptr;
        float *       dst    = nullptr;
        int4 *        packed = nullptr; // see ggml_cuda_mmq_few_src1_dst
        int           ncg    = 0;
    } fattn_gate;
};
