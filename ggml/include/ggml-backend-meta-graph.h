#pragma once

#include "ggml-backend.h"

struct ggml_backend_meta_graph_storage;

// Stage small CPU inputs for a single CUDA Meta split. Entries already in inputs are owned by the caller.
GGML_API size_t ggml_backend_meta_sched_stage_host_inputs(ggml_backend_sched_t sched,
        const ggml_tensor ** inputs, size_t count, size_t capacity);
GGML_API bool ggml_backend_meta_device_all_cuda(ggml_backend_dev_t dev);
GGML_API bool ggml_backend_meta_clear_graphs(ggml_backend_t backend);
// Borrow the first rank and its mirrored output until the next graph reset.
GGML_API ggml_backend_t ggml_backend_meta_mirrored_output(ggml_backend_t backend, const ggml_tensor * tensor, const ggml_tensor ** output);
GGML_API ggml_backend_meta_graph_storage * ggml_backend_meta_graph_storage_new();
GGML_API void ggml_backend_meta_graph_storage_free(ggml_backend_meta_graph_storage * storage);

// Allocate a new graph. Keep storage alive until all work using the graph has finished.
GGML_API bool ggml_backend_meta_sched_alloc_graph(ggml_backend_sched_t sched, ggml_cgraph * graph,
        ggml_backend_meta_graph_storage * storage);
