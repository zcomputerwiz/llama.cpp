#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <vector>

static bool check(ggml_backend_t backend, int nk, int nq) {
    ggml_context * ctx = ggml_init({ 2*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false) + 1024, nullptr, true });
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nk+nq);
    ggml_tensor * mask = ggml_custom_4d(ctx, GGML_TYPE_F16, nk, nq, 1, 1,
            &pos, 1, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_causal_mask"));
    auto * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, mask);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    std::vector<int32_t> input(nk+nq);
    std::vector<uint16_t> output(size_t(nk)*nq);
    bool ok = true;
    for (int pass = 0; pass < 3 && ok; ++pass) {
        for (int k = 0; k < nk; ++k) {
            input[k] = (k+pass)%17 == 0 ? -1 : (13*k + pass)%nk;
        }
        for (int q = 0; q < nq; ++q) {
            input[nk+q] = pass == 0 ? q : nk-1-q;
        }
        ggml_backend_tensor_set(pos, input.data(), 0, input.size()*sizeof(int32_t));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(mask, output.data(), 0, output.size()*sizeof(uint16_t));
        for (int q = 0; q < nq && ok; ++q) {
            for (int k = 0; k < nk; ++k) {
                const uint16_t expected = input[k] < 0 || input[k] > input[nk+q] ? 0xfc00 : 0;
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
        if (!backend || !check(backend, 257, 16) || !check(backend, 32768, 1024) || !check(backend, 1048576, 16)) {
            return 1;
        }
        std::printf("%s causal masks passed\n", ggml_backend_name(backend));
        ggml_backend_free(backend);
        ++tested;
    }
    return tested == 0;
}
