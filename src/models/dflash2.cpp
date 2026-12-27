#include "models.h"

#include "ggml-backend.h"
#include "llama-impl.h"

#include <cstdlib>

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    // Keep the output projection ahead of the two-tap convolution so its ops stay together.
    const char * fuse_conv = std::getenv("GGML_CUDA_DFLASH_CONV");
    if (side == 1 && kernel_size == 2 && group_size == 16 && n_blocks == 1 && fuse_conv && std::atoi(fuse_conv)) {
        ggml_build_forward_expand(g.gf, hidden);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeff_all = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        // Each token stores all taps. Read the selected tap with the token stride.
        ggml_tensor * weight = ggml_view_2d(ctx0, weight_all, hidden_size, n_tokens,
                weight_all->nb[3], tap * weight_all->nb[2]);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
namespace {
class llm_graph_input_dflash_shard_off : public llm_graph_input_i {
public:
    llm_graph_input_dflash_shard_off(ggml_tensor * shard_off, std::vector<float> offsets) :
        shard_off(shard_off), offsets(std::move(offsets)) {}

    void set_input(const llama_ubatch * /*ubatch*/) override {
        ggml_backend_tensor_set(shard_off, offsets.data(), 0, ggml_nbytes(shard_off));
    }

    bool can_reuse(const llm_graph_params & /*params*/) override {
        return true;
    }

    ggml_tensor * shard_off;
    std::vector<float> offsets;
};
}

static void build_dflash2_selector(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * cur_scored,
        ggml_tensor * logits_scored,
        int64_t block_size,
        int64_t score_end) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    if (score_end <= 1) {
        ggml_tensor * packed = ggml_fill(ctx0,
                ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, block_size * n_blocks), 0.0f);
        g.cb(packed, "dflash2_lattice", -1);
        res->t_h_nextn = packed;
        ggml_build_forward_expand(g.gf, packed);
        return;
    }

    const int64_t n_scored      = score_end - 1;
    const int64_t n_rows_scored = n_scored * n_blocks;
    const int64_t row_used      = top_k + top_k * top_k;
    GGML_ASSERT(cur_scored && cur_scored->ne[1] == n_rows_scored);
    GGML_ASSERT(logits_scored && logits_scored->ne[1] == n_rows_scored);

    ggml_tensor * candidates = nullptr;
    ggml_tensor * unary      = nullptr;

    ggml_tensor * lm_head = llama_model_dflash::get_lm_head(g, model);
    ggml_backend_meta_split_state out_ss = {};
    size_t n_devs = 0;
    const bool sharded_logits = ggml_backend_meta_tensor_split_state(lm_head, &out_ss, &n_devs) &&
            out_ss.axis == GGML_BACKEND_SPLIT_AXIS_1 && out_ss.n_segments == 1 && out_ss.nr[0] == 1 && n_devs > 1;

    if (sharded_logits) {
        const int64_t n_cand = (int64_t) n_devs * top_k;
        std::vector<float> offsets(n_devs, 0.0f);
        for (size_t j = 1; j < n_devs; ++j) {
            offsets[j] = offsets[j - 1] + (float) out_ss.ne[j - 1];
        }

        ggml_tensor * inp_off = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, (int64_t) n_devs);
        ggml_set_name(inp_off, "meta_split0_dflash_off");
        ggml_set_input(inp_off);
        res->add_input(std::make_unique<llm_graph_input_dflash_shard_off>(inp_off, std::move(offsets)));

        ggml_tensor * local_idx   = ggml_top_k(ctx0, logits_scored, (int) n_cand);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits_scored, 1, logits_scored->ne[0], n_rows_scored);
        ggml_tensor * local_val   = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, local_idx), n_cand, n_rows_scored);
        ggml_tensor * local_gid   = ggml_add(ctx0, ggml_cast(ctx0, local_idx, GGML_TYPE_F32), inp_off);
        ggml_tensor * packed      = ggml_concat(ctx0, local_val, local_gid, 2);
        ggml_tensor * gathered    = ggml_backend_meta_allgather_axis0(ctx0, packed);
        ggml_tensor * all_vals    = ggml_reshape_2d(ctx0,
                ggml_view_2d(ctx0, gathered, n_cand, n_rows_scored, gathered->nb[1], 0), n_cand, n_rows_scored);
        ggml_tensor * all_ids     = ggml_cast(ctx0,
                ggml_reshape_2d(ctx0,
                        ggml_view_2d(ctx0, gathered, n_cand, n_rows_scored, gathered->nb[1], gathered->nb[2]),
                        n_cand, n_rows_scored),
                GGML_TYPE_I32);
        ggml_tensor * sel_k       = ggml_top_k(ctx0, all_vals, (int) top_k);
        candidates = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, all_ids, 1, n_cand, n_rows_scored), sel_k),
                top_k, n_rows_scored);
        unary = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, all_vals, 1, n_cand, n_rows_scored), sel_k),
                top_k, n_rows_scored);
    } else {
        candidates  = ggml_top_k(ctx0, logits_scored, top_k);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits_scored, 1, logits_scored->ne[0], n_rows_scored);
        unary       = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_rows_scored);
    }
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, cur_scored);

    // Everything below indexes [.., n_scored, n_blocks] over slots [1 .. score_end - 1]:
    // the block position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, n_scored, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, n_scored, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  n_scored, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, gate_bcast);
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, unary_bcast);
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    const bool is_dmtp = hparams.dflash_mtp_prefix_rank > 0;
    {
        // Position 1 alone: its predecessor is T1 (slot 1) for DMTP or anchor A (slot 0) for DFlash2,
        // one id per sequence rather than a candidate set.
        const size_t pred_offset = is_dmtp ? tokens->nb[0] : 0;
        ggml_tensor * pred_slot = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], pred_offset), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(0, 1, pred_slot), 1);
    }
    if (n_scored > 1) {
        const int64_t n_rest = n_scored - 1;
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_rest, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], 0)),
                top_k * n_rest * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, n_rest, prev_ids), 1);
    }
    if (score_end < block_size) {
        ggml_tensor * tail_pad = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, block_size - score_end, n_blocks), 0.0f);
        packed = ggml_concat(ctx0, packed, tail_pad, 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    if (packed->ne[1] < n_tokens) {
        // the rows that were not scored, see dflash_n_rows
        packed = ggml_pad(ctx0, packed, 0, n_tokens - packed->ne[1], 0, 0);
    }
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * inp_h      = nullptr;
    if (model.dflash_mtp_prefix_norm) {
        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;
        inp->h = build_inp_embd_state(inp.get(), n_embd);
        inp_tokens = inp->tokens;
        inp_h      = inp->h;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    ggml_tensor * cur = build_layers(inp_tokens, inp_h);

    const int64_t n_blocks = ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    // the last layer can leave out the end of the block
    const int64_t tokens_per_block = cur->ne[1] / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const bool is_dmtp = hparams.dflash_mtp_prefix_rank > 0;
    int64_t tail_slots = hparams.dflash_tail_slots > 0 ? (int64_t) hparams.dflash_tail_slots : std::max<int64_t>(1, block_size - 2);
    if (cparams.dflash_max_tail > 0) {
        tail_slots = std::min<int64_t>(tail_slots, cparams.dflash_max_tail);
    }
    // Keep the full non-causal attention block. Only the output head can skip unused slots.
    int64_t score_end = block_size;
    if (is_dmtp) {
        score_end = std::min<int64_t>(block_size, 1 + tail_slots);
    } else if (params.gtype == LLM_GRAPH_TYPE_DFLASH2_PREFIX_8) {
        GGML_ASSERT(block_size == 16);
        score_end = 8;
    }

    // project only block slots [1 .. score_end - 1] through output.weight and the selector
    ggml_tensor * cur_scored    = nullptr;
    ggml_tensor * logits_scored = nullptr;
    if (score_end > 1) {
        const int64_t n_scored = score_end - 1;
        ggml_tensor * cur_blk = ggml_reshape_3d(ctx0, cur, n_embd, tokens_per_block, n_blocks);
        cur_scored = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cur_blk, n_embd, n_scored, n_blocks,
                        cur_blk->nb[1], cur_blk->nb[2], cur_blk->nb[1])),
                n_embd, n_scored * n_blocks);
        logits_scored = build_logits(cur_scored);
    }

    build_dflash2_selector(*this, model, inp_tokens, cur_scored, logits_scored, block_size, score_end);
    res->t_logits = nullptr;
}
