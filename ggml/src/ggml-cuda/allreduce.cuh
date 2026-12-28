#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>
#include <cstring>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;
void ggml_cuda_ar_set_peer_slots(bool enabled);

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// Return true if tensors[0..1] can use single-stream capture-safe AllReduce.
bool ggml_cuda_ar_can_capture(
    const ggml_cuda_ar_pipeline * pipeline,
    ggml_tensor * const         * tensors,
    bool                          event_graph = false);

// Allocate capture-dedicated staging, arrival, and device token counters before stream capture.
bool ggml_cuda_ar_ensure_capture_resources(
    ggml_cuda_ar_pipeline * pipeline);

bool ggml_cuda_ar_can_fuse_capture_add(const ggml_cuda_ar_pipeline * pipeline);

inline bool ggml_cuda_is_draft_gather(const ggml_tensor * node) {
    constexpr char prefix[] = "dflash_ffn_gather-";
    return node->op == GGML_OP_PAD && strncmp(node->name, prefix, sizeof(prefix) - 1) == 0;
}

bool ggml_cuda_ar_ensure_graph_events(ggml_cuda_ar_pipeline * pipeline, bool gather);
void ggml_cuda_ar_graph_link(ggml_cuda_ar_pipeline * pipeline, const cudaStream_t streams[2], int from, bool boundary);
// Abort if a device-side peer wait timed out, since its results are invalid.
void ggml_cuda_ar_check_poll();

// Number of peer wait timeouts, each one means invalid results. After the first call a timeout no longer aborts.
int ggml_cuda_ar_poll_failures();

// True once per pipeline after a timeout, the captured graphs then have to be rebuilt without polling.
bool ggml_cuda_ar_drop_poll(ggml_cuda_ar_pipeline * pipeline);
void ggml_cuda_ar_graph_begin(ggml_cuda_ar_pipeline * pipeline, const cudaStream_t streams[2]);
void * ggml_cuda_ar_gather_slot(ggml_cuda_ar_pipeline * p, int rank, size_t index, size_t bytes);
void * ggml_cuda_ar_graph_pack_slot(ggml_cuda_ar_pipeline * p, int rank, const ggml_tensor * node, size_t index);

// Only the matching terminal projection on the capture stream may fill this slot.
struct ggml_cuda_ar_pack {
    const ggml_tensor * target;
    cudaStream_t stream;
    void * slot;
    bool written = false;
    static thread_local ggml_cuda_ar_pack * active;
    ggml_cuda_ar_pack(const ggml_tensor * t, cudaStream_t s, void * ptr) : target(t), stream(s), slot(ptr) {
        GGML_ASSERT(!active);
        active = this;
    }
    ~ggml_cuda_ar_pack() { active = nullptr; }
};

cudaError_t ggml_cuda_ar_graph_reduce(
    ggml_cuda_ar_pipeline * pipeline,
    const cudaStream_t streams[2],
    ggml_tensor * const * tensors,
    ggml_tensor * const * posts,
    const bool packed[2], bool post_has_gate_chain,
    size_t & reduce_index);

static constexpr int GGML_CUDA_AR_MAX_HC_GATES = 64;

// Enqueue one rank's capture-safe AllReduce kernel on backend's active stream.
void ggml_cuda_ar_launch_capture_rank(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t          backend,
    int                     rank,
    ggml_tensor           * tensor,
    ggml_tensor           * post = nullptr,
    bool                    post_has_gate_chain = false);

