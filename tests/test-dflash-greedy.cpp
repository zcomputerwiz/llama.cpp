#include "ggml.h"
#include "ggml-dflash-shadow.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using greedy_fn = bool (*)(ggml_backend_t, const ggml_tensor *, int32_t *, int32_t);

static bool check_case(ggml_backend_t backend, greedy_fn greedy, int steps, int mode, bool adaptive = false) {
    const int width = mode == 3 ? 280 : 272;
    constexpr int rows = 16;
    ggml_init_params params = { ggml_tensor_overhead() + 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }

    std::vector<float> data(width * rows);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (int row = 0; row < rows; ++row) {
        float * p = data.data() + row * width;
        for (int j = 0; j < 16; ++j) {
            p[j] = float(row * 100 + j);
        }
        for (int pred = 0; pred < 16; ++pred) {
            for (int j = 0; j < 16; ++j) {
                float score = dist(rng);
                if (mode == 0) {
                    score = j == (pred + row) % 16 ? 10.0f : 0.0f;
                } else if (mode == 1) {
                    score = j == 3 || j == 7 ? 5.0f : 0.0f;
                } else if (mode == 2) {
                    score = j == 0 ? std::numeric_limits<float>::quiet_NaN() : float(j);
                }
                p[16 + pred * 16 + j] = score;
            }
        }
    }
    std::array<int32_t, 15> expected = {};
    int pred = 0;
    for (int row = 1; row <= steps; ++row) {
        const float * p = data.data() + row * width;
        const float * scores = p + 16 + pred * 16;
        int best = 0;
        for (int j = 1; j < 16; ++j) {
            if (scores[j] > scores[best]) {
                best = j;
            }
        }
        expected[row - 1] = int32_t(p[best]);
        pred = best;
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(float));
    std::array<int32_t, 16> actual = {};
    bool ok = greedy(backend, tensor, actual.data(), steps);
    ggml_backend_synchronize(backend);
    if (adaptive) {
        ok &= actual[15] == (mode == 1 ? 7 : 15);
    }
    for (int i = 0; ok && i < steps; ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "mode %d steps %d row %d: got %d expected %d\n",
                         mode, steps, i + 1, actual[i], expected[i]);
            ok = false;
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool check_invalid(ggml_backend_t backend, greedy_fn greedy, bool adaptive = false) {
    ggml_init_params params = { 5 * ggml_tensor_overhead() + 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * valid = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 272, 16);
    ggml_tensor * strided = ggml_view_2d(ctx, valid, 272, 8, 2*valid->nb[1], 0);
    ggml_tensor * narrow = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 271, 16);
    ggml_tensor * short_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 272, 1);
    ggml_tensor * half = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 272, 16);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }
    int32_t ids[16] = {};
    bool ok = (!adaptive || !greedy(backend, valid, ids, 7)) &&
              !greedy(backend, valid, ids, 0) &&
              !greedy(backend, valid, ids, 16) &&
              !greedy(backend, strided, ids, 1) &&
              !greedy(backend, narrow, ids, 1) &&
              !greedy(backend, short_rows, ids, 1) &&
              !greedy(backend, half, ids, 1);
    ggml_backend_synchronize(backend);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool check_shadow(ggml_backend_t backend, ggml_backend_reg_t reg) {
    auto get_api = reinterpret_cast<ggml_dflash_shadow_get_api>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dflash_shadow_v2"));
    if (!get_api || ggml_backend_reg_dev_count(reg) != 2) {
        return true;
    }
    const auto * api = get_api();
    ggml_dflash_shadow_params p{3, 2, 1, 3, {1, 2, 4}, {11, 23}, {0, 11}};
    void * state = api->create(backend, &p);
    if (!state) {
        std::printf("Skipping shadow test without peer access\n");
        return true;
    }
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() + 1024, nullptr, true });
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 272, 8);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_clear(buffer, 0);
    const int32_t prev[] = {-1, 5};
    const int32_t ids[8] = {2, 3};
    int32_t rows[16] = {8, 15, 7, 30, 6, 21, 0, 23, 0, 11, 0, 11, 0, 11, 0, 11};
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
        ok &= api->queue(state, backend, t, i, 1, prev);
    }
    for (int i = 0; i < 4; ++i) {
        ok &= api->queue(state, backend, t, 2, 3, prev);
        rows[15] = i == 2 ? 12 : 11;
        ok &= api->check(state, prev, ids, rows, nullptr) == (i != 2);
        ok &= !api->check(state, prev, ids, rows, nullptr);
    }
    ok &= api->queue(state, backend, t, 2, 3, prev);
    const int32_t stale[] = {-1, 4};
    ok &= !api->check(state, stale, ids, rows, nullptr);
    ok &= api->queue(state, backend, t, 2, 3, prev);
    api->destroy(state);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::printf("Two-device shadow test %s\n", ok ? "passed" : "failed");
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || !ggml_backend_reg_dev_count(reg)) {
        std::printf("CUDA unavailable, skipping\n");
        return 0;
    }
    auto greedy = reinterpret_cast<greedy_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dflash_greedy"));
    if (!greedy) {
        std::fprintf(stderr, "CUDA DFlash greedy registration missing\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (!backend) {
        std::fprintf(stderr, "CUDA backend initialization failed\n");
        return 1;
    }
    bool ok = check_invalid(backend, greedy);
    ok &= check_shadow(backend, reg);
    auto adaptive = reinterpret_cast<greedy_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dflash_adaptive"));
    ok &= adaptive && check_invalid(backend, adaptive, true);
    for (int mode = 0; mode < 3; ++mode) {
        ok &= adaptive && check_case(backend, adaptive, 15, mode, true);
    }
    for (int mode = 0; mode < 4; ++mode) {
        for (int steps : { 1, 6, 15 }) {
            ok = check_case(backend, greedy, steps, mode) && ok;
        }
    }
    ggml_backend_free(backend);
    if (!ok) {
        std::fprintf(stderr, "DFlash greedy test failed\n");
    }
    return ok ? 0 : 1;
}
