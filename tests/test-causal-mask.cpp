#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <vector>

static bool check(ggml_backend_t backend, int nk, int nq, int32_t n_swa = 0, bool has_tree = false) {
    ggml_context * ctx = ggml_init({ 2*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false) + 1024, nullptr, true });
    const int n_pos = nk + (has_tree ? 2 : 1)*nq;
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos);
    ggml_tensor * mask = ggml_custom_4d(ctx, GGML_TYPE_F16, nk, nq, 1, 1,
            &pos, 1, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_causal_mask"));
    const int32_t tree_param = has_tree;
    memcpy(&mask->op_params[GGML_INTERNAL_OP_PARAMS],     &n_swa,      sizeof(n_swa));
    memcpy(&mask->op_params[GGML_INTERNAL_OP_PARAMS + 1], &tree_param, sizeof(tree_param));
    auto * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, mask);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::vector<int32_t> input(n_pos);
    std::vector<uint16_t> output(size_t(nk)*nq);
    bool ok = true;
    for (int pass = 0; pass < 3 && ok; ++pass) {
        for (int k = 0; k < nk; ++k) {
            input[k] = (k+pass)%17 == 0 ? -1 : (13*k + pass)%nk;
        }
        for (int q = 0; q < nq; ++q) {
            input[nk+q] = pass == 0 ? q : nk-1-q;
        }
        if (has_tree) {
            // node j has cell 3*j + pass and sees itself and node j/2 and its ancestors
            for (int q = 0; q < nq; ++q) {
                input[3*q + pass] = -(2 + q);
                uint32_t nodes = 0;
                for (int j = q; j > 0; j /= 2) {
                    nodes |= 1u << j;
                }
                input[nk+nq+q] = (int32_t) (nodes | 1u);
            }
        }
        ggml_backend_tensor_set(pos, input.data(), 0, input.size()*sizeof(int32_t));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(mask, output.data(), 0, output.size()*sizeof(uint16_t));
        for (int q = 0; q < nq && ok; ++q) {
            for (int k = 0; k < nk; ++k) {
                bool visible = input[k] >= 0 && input[k] <= input[nk+q] && (n_swa == 0 || input[nk+q] - input[k] < n_swa);
                if (has_tree && input[k] <= -2) {
                    visible = ((uint32_t) input[nk+nq+q] >> (-2 - input[k])) & 1;
                }
                const uint16_t expected = visible ? 0 : 0xfc00;
                if (output[size_t(q)*nk+k] != expected) {
                    std::fprintf(stderr, "%s: pass %d, k %d, q %d mismatch\n", ggml_backend_name(backend), pass, k, q);
                    ok = false;
                    break;
                }
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();
    int tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * device = ggml_backend_dev_get(i);
        if (device != ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) &&
            ggml_backend_dev_backend_reg(device) != ggml_backend_reg_by_name("CUDA")) {
            continue;
        }
        auto * backend = ggml_backend_dev_init(device, nullptr);
        if (!backend || !check(backend, 257, 16) || !check(backend, 32768, 1024) || !check(backend, 1048576, 16) ||
            !check(backend, 1024, 32, 100) || !check(backend, 257, 16, 0, true) || !check(backend, 4096, 32, 512, true)) {
            return 1;
        }
        std::printf("%s causal masks passed\n", ggml_backend_name(backend));
        ggml_backend_free(backend);
        ++tested;
    }
    return tested == 0;
}
