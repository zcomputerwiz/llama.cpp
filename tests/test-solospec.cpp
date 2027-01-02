#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>
#include <vector>

static llama_token test_argmax_suppress_mask(const float * logits, int32_t n_vocab, llama_token mask_id) {
    llama_token best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t id = 0; id < n_vocab; ++id) {
        if ((llama_token) id == mask_id) {
            continue;
        }
        if (logits[id] > best_val) {
            best_val = logits[id];
            best_id = (llama_token) id;
        }
    }
    return best_id;
}

static bool test_type_registration() {
    const auto t = common_speculative_type_from_name("draft-solospec");
    if (t != COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC) {
        fprintf(stderr, "common_speculative_type_from_name(draft-solospec) mismatch: %d\n", (int) t);
        return false;
    }
    if (common_speculative_type_to_str(t) != "draft-solospec") {
        fprintf(stderr, "common_speculative_type_to_str mismatch\n");
        return false;
    }
    const auto types = common_speculative_types_from_names({ "draft-solospec" });
    if (types.size() != 1 || types[0] != COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC) {
        fprintf(stderr, "common_speculative_types_from_names mismatch\n");
        return false;
    }
    printf("test-solospec type registration [PASS]\n");
    return true;
}

static bool test_params_and_rollback_budget() {
    common_params_speculative spec;
    spec.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC };
    spec.draft.n_max = 16;
    spec.solospec.lora_path = "dummy-solospec.gguf";

    if (common_speculative_n_max(&spec) != 16) {
        fprintf(stderr, "common_speculative_n_max expected 16, got %d\n", common_speculative_n_max(&spec));
        return false;
    }
    if (spec.need_n_rs_seq() != 16u) {
        fprintf(stderr, "need_n_rs_seq expected 16, got %u\n", spec.need_n_rs_seq());
        return false;
    }
    if (!spec.solospec.shifted_logits || !spec.solospec.carry || spec.solospec.carry_topk != 8 ||
            spec.solospec.shifted_logits_set || spec.solospec.carry_set ||
            spec.solospec.lora_scale != 1.0f || spec.solospec.mask_token != LLAMA_TOKEN_NULL) {
        fprintf(stderr, "default SoloSpec params mismatch\n");
        return false;
    }
    if (spec.has_dft()) {
        fprintf(stderr, "SoloSpec must not require --model-draft\n");
        return false;
    }
    printf("test-solospec params and rollback budget [PASS]\n");
    return true;
}

static bool test_mask_suppression_and_logit_indexing() {
    constexpr int32_t n_vocab = 8;
    constexpr int32_t n_draft = 3;
    constexpr int32_t n_block = n_draft + 1;
    constexpr llama_token mask_id = 5;

    // Synthetic block logits [n_block, n_vocab] where row 0..n_draft-1 predict draft tokens in shifted mode
    // and rows 1..n_draft predict draft tokens in aligned mode. Row 0 picks mask_id unless suppressed.
    std::vector<float> logits((size_t) n_block * n_vocab, 0.0f);
    logits[0 * n_vocab + mask_id] = 10.0f;
    logits[0 * n_vocab + 2]       = 7.0f;
    logits[1 * n_vocab + 4]       = 9.0f;
    logits[2 * n_vocab + 1]       = 8.0f;
    logits[3 * n_vocab + 6]       = 11.0f;

    std::vector<llama_token> shifted_out;
    std::vector<llama_token> aligned_out;
    for (int32_t i = 0; i < n_draft; ++i) {
        shifted_out.push_back(test_argmax_suppress_mask(logits.data() + (size_t) i * n_vocab, n_vocab, mask_id));
        aligned_out.push_back(test_argmax_suppress_mask(logits.data() + (size_t) (i + 1) * n_vocab, n_vocab, mask_id));
    }

    const std::vector<llama_token> expected_shifted = { 2, 4, 1 };
    const std::vector<llama_token> expected_aligned = { 4, 1, 6 };
    if (shifted_out != expected_shifted || aligned_out != expected_aligned) {
        fprintf(stderr, "shifted/aligned argmax mismatch\n");
        return false;
    }
    printf("test-solospec mask suppression and logit indexing [PASS]\n");
    return true;
}

static bool test_prediction_carry_shift() {
    constexpr int32_t n_vocab = 8;
    constexpr int32_t n_draft = 4;
    constexpr int32_t n_batch = n_draft + 1;
    constexpr llama_token mask_id = 5;
    constexpr llama_pos pos0 = 10;

    std::vector<float> logits((size_t) n_batch * n_vocab, 0.0f);
    logits[1 * n_vocab + 2]       = 8.0f;
    logits[2 * n_vocab + mask_id] = 12.0f;
    logits[2 * n_vocab + 3]       = 7.0f;
    logits[3 * n_vocab + 6]       = 9.0f;
    logits[4 * n_vocab + 1]       = 11.0f;

    auto extract_carry = [&](uint16_t n_accepted, llama_pos & out_pos0) -> std::vector<llama_token> {
        std::vector<llama_token> carry;
        out_pos0 = -1;
        for (int32_t j = (int32_t) n_accepted + 1; j < n_batch - 1; ++j) {
            carry.push_back(test_argmax_suppress_mask(logits.data() + (size_t) j * n_vocab, n_vocab, mask_id));
        }
        if (!carry.empty()) {
            out_pos0 = pos0 + 1 + (llama_pos) n_accepted;
        }
        return carry;
    };

    auto build_draft_slots = [&](llama_pos cur_pos0, llama_pos carry_pos0, const std::vector<llama_token> & carry) -> std::vector<llama_token> {
        std::vector<llama_token> slots(n_batch, mask_id);
        slots[0] = 7; // dp.id_last
        const bool use_carry = (carry_pos0 == cur_pos0) && !carry.empty();
        for (int32_t i = 1; i < n_batch; ++i) {
            if (use_carry && (size_t) (i - 1) < carry.size()) {
                slots[i] = carry[i - 1];
            }
        }
        return slots;
    };

    llama_pos next_pos0 = -1;
    const auto c0 = extract_carry(0, next_pos0);
    if (c0 != std::vector<llama_token>({ 2, 3, 6 }) || next_pos0 != 11) {
        fprintf(stderr, "carry n_accepted=0 mismatch\n");
        return false;
    }
    if (build_draft_slots(11, next_pos0, c0) != std::vector<llama_token>({ 7, 2, 3, 6, mask_id })) {
        fprintf(stderr, "carry draft slots n_accepted=0 mismatch\n");
        return false;
    }
    if (build_draft_slots(12, next_pos0, c0) != std::vector<llama_token>({ 7, mask_id, mask_id, mask_id, mask_id })) {
        fprintf(stderr, "carry mismatched pos0 fallback mismatch\n");
        return false;
    }

    const auto c2 = extract_carry(2, next_pos0);
    if (c2 != std::vector<llama_token>({ 6 }) || next_pos0 != 13) {
        fprintf(stderr, "carry n_accepted=2 mismatch\n");
        return false;
    }
    if (build_draft_slots(13, next_pos0, c2) != std::vector<llama_token>({ 7, 6, mask_id, mask_id, mask_id })) {
        fprintf(stderr, "carry draft slots n_accepted=2 mismatch\n");
        return false;
    }

    const auto c4 = extract_carry(4, next_pos0);
    if (!c4.empty() || next_pos0 != -1) {
        fprintf(stderr, "carry full accept mismatch\n");
        return false;
    }
    if (build_draft_slots(15, next_pos0, c4) != std::vector<llama_token>({ 7, mask_id, mask_id, mask_id, mask_id })) {
        fprintf(stderr, "carry full accept draft slots mismatch\n");
        return false;
    }

    printf("test-solospec prediction carry shift [PASS]\n");
    return true;
}

static bool test_output_limits() {
    common_params_speculative spec;
    spec.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC };
    spec.draft.n_max = 8;
    const auto lim = common_speculative_get_output_limits(512, 1, common_speculative_n_max(&spec));
    if (lim.per_seq != 9 || lim.total != 9) {
        fprintf(stderr, "output limits expected 9/9, got %d/%d\n", lim.per_seq, lim.total);
        return false;
    }
    printf("test-solospec output limits [PASS]\n");
    return true;
}

int main() {
    bool ok = true;
    ok &= test_type_registration();
    ok &= test_params_and_rollback_budget();
    ok &= test_mask_suppression_and_logit_indexing();
    ok &= test_prediction_carry_shift();
    ok &= test_output_limits();
    return ok ? 0 : 1;
}
