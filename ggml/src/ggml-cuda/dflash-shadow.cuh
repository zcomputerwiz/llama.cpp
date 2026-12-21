#pragma once

#include "ggml-dflash-shadow.h"

namespace {
struct dflash_history {
    int32_t prev[7];
};

__global__ void dflash_rows(int32_t * ids, ggml_dflash_shadow_params p, dflash_history history) {
    const int i = blockIdx.x;
    const int h = threadIdx.x;
    uint64_t mixed = uint64_t(ids[i])*p.multipliers[0];
    bool cut = false;
    for (int j = 1; j <= 1 + h/p.per_gram; ++j) {
        const int32_t tok = i >= j ? ids[i-j] : history.prev[p.n_gram-1+i-j];
        cut = cut || tok < 0 || tok == p.eos;
        mixed ^= uint64_t(cut ? p.eos : tok)*p.multipliers[j];
    }
    ids[8 + i*p.n_heads + h] = int32_t(mixed % p.vocab[h] + p.offsets[h]);
}

struct dflash_slot {
    int32_t * data[2];
    int32_t * result[2];
    dflash_history history;
    cudaEvent_t ready;
    cudaEvent_t consumed[2];
};

struct dflash_shadow {
    ggml_dflash_shadow_params params;
    dflash_slot slots[2];
    cudaStream_t streams[2];
    int current = 0;
    bool pending = false;
};

void * dflash_create(ggml_backend_t backend, const ggml_dflash_shadow_params * p) {
    if (!backend || !ggml_backend_is_cuda(backend) || ((ggml_backend_cuda_context *) backend->context)->device != 0 ||
        ggml_backend_cuda_get_device_count() != 2 || !p || p->n_gram < 2 || p->n_gram > 8 ||
        p->n_heads < 1 || p->n_heads > 64 || p->per_gram < 1 || p->per_gram > 64 ||
        p->n_heads != (p->n_gram - 1)*p->per_gram) {
        return nullptr;
    }
    for (int h = 0; h < p->n_heads; ++h) {
        if (!p->vocab[h]) {
            return nullptr;
        }
    }
    int peer = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&peer, ggml_cuda_get_physical_device(0), ggml_cuda_get_physical_device(1)));
    if (!peer) {
        return nullptr;
    }
    const int saved = ggml_cuda_get_device();
    auto * s = new dflash_shadow{};
    s->params = *p;
    for (int d = 0; d < 2; ++d) {
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaStreamCreateWithFlags(&s->streams[d], cudaStreamNonBlocking));
        for (auto & slot : s->slots) {
            CUDA_CHECK(cudaMalloc(&slot.data[d], 8*(1+p->n_heads)*sizeof(int32_t)));
            CUDA_CHECK(cudaMallocHost(&slot.result[d], 8*(1+p->n_heads)*sizeof(int32_t)));
            CUDA_CHECK(cudaEventCreateWithFlags(&slot.consumed[d], cudaEventDisableTiming));
            if (d == 0) {
                CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
            }
        }
    }
    CUDA_CHECK(cudaSetDevice(saved));
    return s;
}

bool dflash_queue(void * state, ggml_backend_t backend, const ggml_tensor * t, int32_t anchor, int32_t t1, const int32_t * prev) {
    auto & s = *static_cast<dflash_shadow *>(state);
    s.pending = false;
    if (!backend || !ggml_backend_is_cuda(backend) || ((ggml_backend_cuda_context *) backend->context)->device != 0 ||
        !prev || !t || !t->buffer || t->buffer->buft != ggml_backend_cuda_buffer_type(0) || !t->data ||
        t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] < 272 || t->ne[1] != 8 ||
        t->ne[2] != 1 || t->ne[3] != 1 || anchor < 0 || t1 < 0) {
        return false;
    }
    const int saved = ggml_cuda_get_device();
    ggml_cuda_set_device(0);
    auto & slot = s.slots[s.current ^= 1];
    auto stream = ((ggml_backend_cuda_context *) backend->context)->stream();
    // Also order an abandoned draft against reuse on a different producer stream.
    CUDA_CHECK(cudaStreamWaitEvent(stream, slot.ready, 0));
    for (auto event : slot.consumed) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
    }
    ggml_cuda_dflash_greedy_kernel<<<1, dim3(16, 6), 0, stream>>>((const float *) t->data, t->ne[0], slot.data[0], 6, anchor, t1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyPeerAsync(slot.data[1], ggml_cuda_get_physical_device(1),
                                   slot.data[0], ggml_cuda_get_physical_device(0), 8*sizeof(int32_t), stream));
    CUDA_CHECK(cudaEventRecord(slot.ready, stream));
    memcpy(slot.history.prev, prev, (s.params.n_gram-1)*sizeof(int32_t));
    const size_t bytes = 8*s.params.n_heads*sizeof(int32_t);
    for (int d = 0; d < 2; ++d) {
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaStreamWaitEvent(s.streams[d], slot.ready, 0));
        dflash_rows<<<8, s.params.n_heads, 0, s.streams[d]>>>(slot.data[d], s.params, slot.history);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(slot.result[d], slot.data[d], bytes+8*sizeof(int32_t), cudaMemcpyDeviceToHost, s.streams[d]));
        CUDA_CHECK(cudaEventRecord(slot.consumed[d], s.streams[d]));
    }
    CUDA_CHECK(cudaSetDevice(saved));
    s.pending = true;
    return true;
}

bool dflash_check(void * state, const int32_t * prev, const int32_t * tokens, const int32_t * rows, bool * ready) {
    auto & s = *static_cast<dflash_shadow *>(state);
    if (!s.pending) {
        return false;
    }
    s.pending = false;
    auto & slot = s.slots[s.current];
    const size_t bytes = 8*s.params.n_heads*sizeof(int32_t);
    if (ready) {
        *ready = true;
        for (auto event : slot.consumed) {
            const auto status = cudaEventQuery(event);
            if (status == cudaErrorNotReady) {
                *ready = false;
            } else {
                CUDA_CHECK(status);
            }
        }
    }
    bool match = memcmp(slot.history.prev, prev, (s.params.n_gram-1)*sizeof(int32_t)) == 0;
    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaEventSynchronize(slot.consumed[d]));
        match &= memcmp(slot.result[d], tokens, 8*sizeof(int32_t)) == 0 && memcmp(slot.result[d]+8, rows, bytes) == 0;
    }
    return match;
}

void dflash_destroy(void * state) {
    auto * s = static_cast<dflash_shadow *>(state);
    const int saved = ggml_cuda_get_device();
    for (int d = 0; d < 2; ++d) {
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaStreamSynchronize(s->streams[d]));
    }
    for (int d = 0; d < 2; ++d) {
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaStreamDestroy(s->streams[d]));
        for (auto & slot : s->slots) {
            if (d == 0) {
                CUDA_CHECK(cudaEventSynchronize(slot.ready));
                CUDA_CHECK(cudaEventDestroy(slot.ready));
            }
            CUDA_CHECK(cudaEventDestroy(slot.consumed[d]));
            CUDA_CHECK(cudaFree(slot.data[d]));
            CUDA_CHECK(cudaFreeHost(slot.result[d]));
        }
    }
    CUDA_CHECK(cudaSetDevice(saved));
    delete s;
}

const ggml_dflash_shadow_api * ggml_backend_cuda_dflash_shadow() {
    static const ggml_dflash_shadow_api api = { dflash_create, dflash_queue, dflash_check, dflash_destroy };
    return &api;
}
} // namespace
