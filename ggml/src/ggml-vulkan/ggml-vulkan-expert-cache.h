#pragma once

#include "ggml-vulkan-common.h"

ggml_backend_buffer_t ggml_vk_place_experts(ggml_context * ctx, ggml_backend_buffer_type_t buft);
void ggml_vk_expert_cache_stats();

// Returns true when src0 is a cached expert tensor and records plan/copy commands into subctx.
// On success, ctx->expert_override is populated for the following mul_mat_id dispatch.
bool ggml_vk_expert_cache_prepare(
    ggml_backend_vk_context * ctx,
    vk_context & subctx,
    const ggml_tensor * src0,
    const ggml_tensor * ids,
    const ggml_tensor * x,
    ggml_tensor * dst,
    int & out_slots);

void ggml_vk_expert_cache_end_node(ggml_backend_vk_context * ctx);
void ggml_vk_expert_cache_begin_graph(ggml_backend_vk_context * ctx);
