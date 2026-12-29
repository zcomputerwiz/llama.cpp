// Backends may store weights in another order. The results must stay the same, and everything else must still see the normal order.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> compute(ggml_backend_t backend, ggml_cgraph * gf) {
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_tensor * out = ggml_graph_node(gf, -1);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

enum kind { PRODUCT, TWO_PRODUCTS, VIEW, BATCHES, GET_ROWS };

struct model {
    ggml_context_ptr        ctx_w, ctx;
    ggml_backend_buffer_ptr buf_w, buf;
    ggml_backend_t          backend;
    ggml_tensor *           w, * w2;

    model(ggml_backend_t backend, ggml_type type, int64_t n, int64_t rows) : backend(backend) {
        const ggml_init_params params = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx_w.reset(ggml_init(params));
        w  = ggml_new_tensor_2d(ctx_w.get(), type, n, rows);
        w2 = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q2_K, n, rows);
        buf_w.reset(ggml_backend_alloc_ctx_tensors(ctx_w.get(), backend));
        ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    // empty if the backend does not support the operation
    std::vector<float> run(const std::vector<float> & x, kind k) {
        const ggml_init_params params = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ctx.reset(ggml_init(params));
        const int64_t n = w->ne[0], cols = x.size() / n;
        ggml_tensor * in = k == BATCHES ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n, cols / 2, 2) : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, cols);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 3);
        ggml_tensor * out = k == GET_ROWS ? ggml_get_rows(ctx.get(), w, ids) :
                            ggml_mul_mat(ctx.get(), k == VIEW ? ggml_view_2d(ctx.get(), w, n, w->ne[1], w->nb[1], 0) : w, in);
        if (k == TWO_PRODUCTS) {
            out = ggml_add(ctx.get(), out, ggml_mul_mat(ctx.get(), w2, in));
        }
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        const int32_t rows[3] = { 5, 63, 32 };
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        ggml_backend_tensor_set(ids, rows, 0, sizeof(rows));
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
                return {};
            }
        }
        // backends can replay a graph from the third time on
        for (int i = 0; i < (k == TWO_PRODUCTS ? 3 : 0); i++) {
            compute(backend, gf);
        }
        return compute(backend, gf);
    }
};

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0, sum = 0;
    for (size_t i = 0; i < a.size(); i++) {
        err += (a[i] - b[i]) * (a[i] - b[i]);
        sum += a[i] * a[i];
    }
    return a.size() == b.size() ? err / sum : INFINITY;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    std::mt19937 rng(1);
    std::normal_distribution<float> dist;
    auto random = [&](size_t n) { std::vector<float> v(n); for (float & x : v) { x = dist(rng); } return v; };
    int n_fail = 0;
    auto check = [&](bool ok, const char * dev, ggml_type type, int64_t rows, const char * what, int cols, double err) {
        if (!ok) {
            printf("FAIL %s %s, %d rows: %s, %d columns, error %g\n", dev, ggml_type_name(type), (int) rows, what, cols, err);
            n_fail++;
        }
    };

    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        const char * name = ggml_backend_dev_name(dev);
        for (ggml_type type : { GGML_TYPE_Q2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                                GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS }) {
            for (int64_t rows : { 64, 96, 100 }) {
                const int64_t n = 1536;
                model ref(cpu.get(), type, n, rows), m(backend.get(), type, n, rows);
                const std::vector<float> f = random(n * rows), imatrix(n, 1.0f);
                std::vector<uint8_t> data(ggml_nbytes(m.w)), back(data.size());
                ggml_quantize_chunk(type, f.data(), data.data(), 0, rows, n, imatrix.data());
                ggml_backend_tensor_set(ref.w, data.data(), 0, data.size());
                ggml_backend_tensor_set(m.w, data.data(), 0, data.size());
                const std::vector<float> f2 = random(n * rows);
                std::vector<uint8_t> data2(ggml_nbytes(m.w2));
                ggml_quantize_chunk(GGML_TYPE_Q2_K, f2.data(), data2.data(), 0, rows, n, imatrix.data());
                ggml_backend_tensor_set(ref.w2, data2.data(), 0, data2.size());
                ggml_backend_tensor_set(m.w2, data2.data(), 0, data2.size());

                auto test = [&](const char * what, int cols, kind k = PRODUCT) {
                    const std::vector<float> x = random(n * cols), out = m.run(x, k);
                    if (out.empty()) {
                        check(strncmp(name, "Vulkan", 6) != 0, name, type, rows, "not supported", cols, 0);
                        return;
                    }
                    const double err = nmse(ref.run(x, k), out);
                    check(err < 5e-4, name, type, rows, what, cols, err);
                };
                for (int cols : { 1, 2, 3, 4, 5, 8, 9, 16, 24, 25, 33, 130 }) {
                    test("product", cols);
                }
                for (int cols : { 1, 4, 8, 40 }) {
                    test("two products", cols, TWO_PRODUCTS);
                }
                // these need the normal order
                test("product with a view", 4, VIEW);
                test("product after a view", 4);
                for (kind k : { GET_ROWS, BATCHES }) {
                    ggml_backend_tensor_set(m.w, data.data(), 0, data.size());
                    test(k == BATCHES ? "product with batches" : "get rows", 4, k);
                    test("product after another operation", 4);
                }
                ggml_backend_tensor_set(m.w, data.data(), 0, data.size());

                // a write of a part
                std::vector<uint8_t> row(m.w->nb[1]);
                memcpy(row.data(), data.data() + 7 * row.size(), row.size());
                memcpy(data.data() + 40 * row.size(), row.data(), row.size());
                ggml_backend_tensor_set(ref.w, row.data(), 40 * row.size(), row.size());
                ggml_backend_tensor_set(m.w, row.data(), 40 * row.size(), row.size());
                test("product after a partial write", 4);

                for (int again = 0; again < 2; again++) {
                    ggml_backend_tensor_set(m.w, data.data(), 0, data.size());
                    test("product after a new upload", 6);
                    ggml_backend_tensor_get(m.w, row.data(), 33 * row.size(), row.size());
                    check(memcmp(row.data(), data.data() + 33 * row.size(), row.size()) == 0, name, type, rows, "partial read", 0, 0);
                    ggml_backend_tensor_get(m.w, back.data(), 0, back.size());
                    check(back == data, name, type, rows, "read", 0, 0);
                    test("product after a read", 6);
                }
            }
        }
        printf("%s: %s\n", name, n_fail ? "FAIL" : "OK");
    }
    ggml_quantize_free();
    return n_fail != 0;
}
