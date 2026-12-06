#pragma once

#include "ggml-backend.h"

struct ggml_backend_meta_graph_storage;
GGML_API ggml_backend_meta_graph_storage * ggml_backend_meta_graph_storage_new();
GGML_API void ggml_backend_meta_graph_storage_free(ggml_backend_meta_graph_storage * storage);

// Allocate a new graph. Keep storage alive until all work using the graph has finished.
GGML_API bool ggml_backend_meta_sched_alloc_graph(ggml_backend_sched_t sched, ggml_cgraph * graph,
        ggml_backend_meta_graph_storage * storage);
