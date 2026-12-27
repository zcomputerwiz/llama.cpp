// Test suite for scheduler and backend behavior

// Towards formalized scheduling behavior:
// - a single inference pass can run on several backends. The subset of nodes running on a single backend is a split
// - synchronous backends:
//      - explicit synchronization (ggml_backend_synchronize()) is required between each operation
// - asynchronous backends:
//      - Activations from one split can be copied asynchronously to the next (output of split N -> input of split N+1)
//      - Several scheduling patterns must be supported by async backends. The scheduler may:
//          - not explicitly synchronize between CPU->backend memcpy and graph execution on backend
//          - dispatch several parallel memcpys to the same backend at once
//          - schedule splits without inputs at any point in the graph

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-backend-input.h"
#include "ggml-backend-meta-graph.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>



enum test_result {
    TEST_FAIL = 0,
    TEST_OK   = 1,
    TEST_SKIP = 2, // in case a backend does not support a required OP (e.g. OP_SLEEP)
};

// global counters for pass/fail/skip
static int n_ok   = 0;
static int n_skip = 0;
static int n_test = 0;

// default silent on success; --verbose / -v prints progress
static bool print_log = false;

GGML_ATTRIBUTE_FORMAT(1, 2)
static void log_maybe(const char * fmt, ...) {
    if (!print_log) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
}

// pretty-print helpers start
static constexpr int status_column = 82; // for ok/fail column alignment
static int  case_len = 0;
static char case_label[256]; // max length of a case label

static void case_end(test_result res) {
    n_ok   += res == TEST_OK;
    n_skip += res == TEST_SKIP;
    n_test++;

    if (res != TEST_FAIL && !print_log) {
        case_len = 0;
        return;
    }

    if (case_len == 0) {
        case_len = printf("  %s", case_label);
    }

    const char * status = "FAIL";
    if (res == TEST_OK) {
        status = "OK";
    } else if (res == TEST_SKIP) {
        status = "SKIP";
    }

    printf("%*s%s\n", std::max(1, status_column - case_len), "", status);
    case_len = 0;
}

static void vnote(const char * fmt, va_list args) {
    if (case_len != 0) {
        printf("\n");
    }
    printf("    ");
    vprintf(fmt, args);
    printf("\n");

    case_len = 0;
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static void note(const char * fmt, ...) {
    if (!print_log) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    vnote(fmt, args);
    va_end(args);
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static test_result fail(const char * fmt, ...) {
    if (case_len == 0) {
        case_len = printf("  %s", case_label);
    }

    va_list args;
    va_start(args, fmt);
    vnote(fmt, args);
    va_end(args);

    return TEST_FAIL;
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static test_result skip(const char * fmt, ...) {
    if (print_log) {
        va_list args;
        va_start(args, fmt);
        vnote(fmt, args);
        va_end(args);
    }

    return TEST_SKIP;
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static void case_begin(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(case_label, sizeof(case_label), fmt, args);
    va_end(args);

    if (print_log) {
        case_len = printf("  %s", case_label);
        fflush(stdout);
    } else {
        case_len = 0;
    }
}
// pretty-print helpers end


// NB: the last backend passed has to be the CPU backend (cf. ggml_backend_sched_new)
static ggml_backend_sched_ptr create_test_scheduler(std::vector<ggml_backend_t> backends, size_t graph_size,
        bool use_device_host_buft, bool parallel = false) {

    std::vector<ggml_backend_buffer_type_t> bufts(backends.size());
    for (size_t b = 0; b < backends.size(); b++) {
        bufts[b] = ggml_backend_get_default_buffer_type(backends[b]);
    }

    // pinned memory for the CPU backend (always required to be the last backend) enables async copies to other devices
    // the host buffer type comes from the first backend, (cf. llama_context::llama_context())
    if (use_device_host_buft) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[0]));
        if (host != nullptr) {
            bufts.back() = host;
        }
    }

    return ggml_backend_sched_ptr(ggml_backend_sched_new(backends.data(), bufts.data(), (int) backends.size(),
                graph_size, parallel, /*op_offload =*/ false));
}

// the nodes of the graph together with the backend each of them is assigned to
struct helper_graph {
    ggml_cgraph *              gf;
    std::vector<ggml_tensor *> nodes;
    std::vector<int>           backend_id;

    helper_graph(ggml_context * ctx, size_t graph_size) : gf(ggml_new_graph_custom(ctx, graph_size, /*grads =*/ false)) {}

    ggml_tensor * add(ggml_tensor * node, int backend) {
        nodes.push_back(node);
        backend_id.push_back(backend);
        ggml_build_forward_expand(gf, node);

        return node;
    }
};

struct helper_check {
    ggml_tensor * tensor;   // Tensor for which to check the data.
    float         expected; // The expected value that the tensor data should have after graph execution.
};

// asks whether the backend implements the op, independent of where the sources of this node currently live.
static bool backend_supports_op(ggml_backend_t backend, const ggml_tensor * node) {
    ggml_init_params params = {
        /*.mem_size   =*/ GGML_MAX_SRC*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor probe = *node;
    probe.buffer   = nullptr;
    probe.view_src = nullptr;
    probe.data     = nullptr;

    for (ggml_tensor *& src : probe.src) {
        if (src != nullptr) {
            src = ggml_dup_tensor(ctx.get(), src);
        }
    }

    return ggml_backend_supports_op(backend, &probe);
}

// executes the graph, then checks the number of splits and the results
static test_result run_and_check(ggml_backend_sched_t sched, const helper_graph & g,
        const std::vector<ggml_backend_t> & backends, const std::vector<helper_check> & checks, int64_t ne) {

    // ggml_backend_sched_set_tensor_backend does not validate the op, an unsupported one would abort inside the backend
    for (size_t i = 0; i < g.nodes.size(); i++) {
        ggml_backend_t backend = backends[g.backend_id[i]];
        if (!backend_supports_op(backend, g.nodes[i])) {
            return skip("%s does not support %s", ggml_backend_name(backend), ggml_op_name(g.nodes[i]->op));
        }
    }

    // to later check if any further graph logic alters the number of splits
    int n_splits_expected = g.nodes.empty() ? 0 : 1;
    for (size_t i = 1; i < g.backend_id.size(); i++) {
        n_splits_expected += g.backend_id[i] != g.backend_id[i - 1];
    }

    ggml_backend_sched_reset(sched);
    for (size_t i = 0; i < g.nodes.size(); i++) {
        ggml_backend_sched_set_tensor_backend(sched, g.nodes[i], backends[g.backend_id[i]]);
    }

    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        return fail("failed to allocate the graph");
    }

    if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS) {
        return fail("failed to compute the graph");
    }

    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    if (n_splits != n_splits_expected) {
        return fail("n_splits = %d, expected %d, each split consisting of just a single node", n_splits, n_splits_expected);
    }

    std::vector<float> data(ne);
    for (const helper_check & c : checks) {
        ggml_backend_tensor_get(c.tensor, data.data(), 0, ggml_nbytes(c.tensor));
        for (int64_t i = 0; i < ne; i++) {
            if (data[i] != c.expected) {
                return fail("%s[%" PRId64 "] = %f, expected %f", ggml_get_name(c.tensor), i, data[i], c.expected);
            }
        }
    }

    return TEST_OK;
}

// helper struct for inputless splits, and constants like 0 and 1
struct backend_consts {
    // the buffers are declared after the contexts, so that they are released first
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<ggml_tensor *>           zero;
    std::vector<ggml_tensor *>           one;

    backend_consts(const std::vector<ggml_backend_t> & backends, int64_t ne) {
        std::vector<float> data(ne);

        for (size_t b = 0; b < backends.size(); b++) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(params);

            ggml_tensor * z = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
            ggml_format_name(z, "zero_%s", ggml_backend_name(backends[b]));

            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
            ggml_format_name(o, "one_%s", ggml_backend_name(backends[b]));

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backends[b]);
            GGML_ASSERT(buf != nullptr);

            std::fill(data.begin(), data.end(), 0.0f);
            ggml_backend_tensor_set(z, data.data(), 0, ggml_nbytes(z));

            std::fill(data.begin(), data.end(), 1.0f);
            ggml_backend_tensor_set(o, data.data(), 0, ggml_nbytes(o));

            ctxs.emplace_back(ctx);
            bufs.emplace_back(buf);
            zero.push_back(z);
            one.push_back(o);
        }
    }
};

// TODO add tests for the auto-assign logic of nodes to backends of the scheduler. Possible tests:
// - test of CPU backend with any other backend. Expectation is that GEMM-nodes (usually the first accelerated components) are assigned to the non-CPU backend
// - test of the property that tensor location influences backend assignment.
// - test of neighbor propagation logic? 3 nodes, with the middle one initially on CPU, moved to the other backend?


static test_result test_inplace_placement(ggml_backend_t gpu, ggml_backend_t cpu, bool use_device_host_buft) {
    const size_t n = 32;
    const size_t graph_size = 16;
    backend_consts inputs({ gpu, cpu }, n);
    auto sched = create_test_scheduler({ gpu, cpu }, graph_size, use_device_host_buft);
    ggml_context_ptr ctx(ggml_init({ ggml_graph_overhead_custom(graph_size, false) + graph_size * ggml_tensor_overhead(), nullptr, true }));
    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);

    ggml_tensor * base = ggml_add(ctx.get(), inputs.one[1], inputs.one[1]);
    ggml_tensor * mask = ggml_add(ctx.get(), inputs.zero[0], inputs.one[0]);
    ggml_tensor * sum  = ggml_add_inplace(ctx.get(), base, mask);
    if (!backend_supports_op(gpu, mask)) {
        return skip("device does not support ADD");
    }
    ggml_build_forward_expand(graph, sum);
    ggml_backend_sched_set_tensor_backend(sched.get(), base, cpu);
    ggml_backend_sched_set_tensor_backend(sched.get(), mask, gpu);
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) {
        return fail("failed to allocate the graph");
    }

    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), sum);
    if (!ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(sum->buffer))) {
        return fail("%s cannot write the in-place result in %s", ggml_backend_name(backend), ggml_backend_buffer_name(sum->buffer));
    }
    if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) {
        return fail("failed to compute the graph");
    }
    float data[n];
    ggml_backend_tensor_get(base, data, 0, sizeof(data));
    for (float value : data) {
        if (value != 3.0f) {
            return fail("expected the in-place result 3, got %f", value);
        }
    }
    return TEST_OK;
}

// stress test: a tensor is incremented and sent back and forth between the backends in a ping-pong pattern.
// One pass pairs every backend a with every other backend b via nested loops.
// The counter is brought to a, then bounced to b and back for every partner in turn.
// So one pass copies an activation across every ordered pair of backends.
// Every lap runs two passes: one where the nodes add the constant 1, one where they add a user input
// from the CPU backend, so that every transition is tested with and without an input next to the activation.
// The input values come from a fixed seed.
static test_result stress_test_linked_list(const std::vector<ggml_backend_t> & backends, int n_laps,
        int64_t tensor_len, bool use_device_host_buft) {
    const int n_backends = (int) backends.size();

    // per pass and backend a: one node to bring the counter to a, then two per partner for the ping-pong
    const int n_nodes_pass = n_backends*(2*n_backends - 1);
    const int n_nodes      = 2*n_laps*n_nodes_pass;
    const int n_inputs     = n_laps*n_nodes_pass; // one per node of the pass that takes user inputs

    // initial pseudo-random value draw so that the expected result is known before graph execution
    std::mt19937                       rng(42);
    std::uniform_int_distribution<int> draw_value(1, 10000);

    std::vector<int> input_value(n_inputs); // random values store
    int64_t          sum_inputs = 0;

    for (int i = 0; i < n_inputs; i++) {
        input_value[i] = draw_value(rng);
        sum_inputs    += input_value[i];
    }

    // see sched->hash_set FIXME, the set has to hold the nodes and the leafs: two constants per backend
    // plus the user inputs
    const size_t graph_size = n_nodes + 2*n_backends + n_inputs;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    // the user inputs all live on the CPU backend, with the same buffer type the scheduler uses for it
    ggml_init_params params_input = {
        /*.mem_size   =*/ n_inputs*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr        ctx_input(ggml_init(params_input));
    ggml_backend_buffer_ptr buf_input;

    std::vector<ggml_tensor *> input(n_inputs);
    for (int i = 0; i < n_inputs; i++) {
        input[i] = ggml_new_tensor_1d(ctx_input.get(), GGML_TYPE_F32, tensor_len);
        ggml_format_name(input[i], "input%d", i);
        ggml_set_input(input[i]);
    }

    // the inputs follow the buffer type the scheduler uses for the CPU backend (cf. create_test_scheduler)
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends.back());
    if (use_device_host_buft) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[0]));
        if (host != nullptr) {
            buft = host;
        }
    }

    buf_input.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_input.get(), buft));
    GGML_ASSERT(buf_input != nullptr);

    // write inputs before graph execution
    std::vector<float> data(tensor_len);
    for (int i = 0; i < n_inputs; i++) {
        std::fill(data.begin(), data.end(), float(input_value[i]));
        ggml_backend_tensor_set(input[i], data.data(), 0, ggml_nbytes(input[i]));
    }

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (n_nodes + 2)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    int64_t       sum = 0;
    ggml_tensor * out = nullptr;

    int i = 0; // next user input to consume

    // increments the counter on backend b, which makes the scheduler copy it there from the previous backend
    auto step = [&](int b, bool with_input) {
        ggml_tensor * src = out == nullptr ? consts.zero[b] : out;

        if (with_input) {
            out = g.add(ggml_add(ctx_compute.get(), src, input[i]), b);
            i++;
        } else {
            out  = g.add(ggml_add(ctx_compute.get(), src, consts.one[b]), b);
            sum += 1;
        }
    };

    for (int lap = 0; lap < n_laps; lap++) {
        for (bool with_input : { false, true }) { // test each transition with and without input
            for (int a = 0; a < n_backends; a++) {
                step(a, with_input);

                for (int b = 0; b < n_backends; b++) {
                    if (b == a) {
                        continue;
                    }

                    step(b, with_input);
                    step(a, with_input);
                }
            }
        }
    }
    ggml_set_name(out, "out");
    ggml_set_output(out);

    // every node adds either the constant 1 or its drawn user input
    const int64_t expected = sum + sum_inputs;

    note("%d of %d nodes take a user input, they contribute %" PRId64 " of %" PRId64, n_inputs, n_nodes, sum_inputs, expected);

    test_result ok;
    if (expected >= (1 << 24)) { // the counter has to stay exact in f32
        ok = fail("expected result %" PRId64 " does not fit into the f32 mantissa, lower n_laps", expected);
    } else {
        ok = run_and_check(sched.get(), g, backends, {{ out, float(expected) }}, tensor_len);
    }

    return ok;
}

// Same idea as stress_test_linked_list, but with the compute graph being a directed acyclic graph (DAG).
// n_lanes independent counters run through rounds of four shapes, so that one graph covers:
//  - lanes with different histories, so a misrouted copy shows up as a wrong count in a single lane
//  - one split producing two values followed by two splits that each consume one of them and do not depend on each other
//  - splits with no inputs at all, from lanes re-seeded out of constants that already live on the split's backend
//  - splits taking one activation per lane from the previous split, one of them from an older split instead
static test_result stress_test_dag(const std::vector<ggml_backend_t> & backends, int n_lanes, int n_rounds,
        int64_t tensor_len, bool use_device_host_buft) {

    const int n_backends = (int) backends.size();

    GGML_ASSERT(n_lanes % 2 == 0);

    // sized for the worst case
    const size_t graph_size = n_lanes*(2*n_rounds + 1) + 2*n_backends;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    std::vector<ggml_tensor *> lane(n_lanes);
    std::vector<int64_t>       value(n_lanes);
    std::vector<helper_check>  checks;

    // every lane starts at a different value, so that a misrouted copy changes a sum instead of going unnoticed
    auto seed = [&](int b, const char * prefix) {
        for (int l = 0; l < n_lanes; l++) {
            lane[l]  = g.add(ggml_add(ctx_compute.get(), l == 0 ? consts.zero[b] : lane[l - 1], consts.one[b]), b);
            value[l] = l + 1;
            ggml_format_name(lane[l], "%s%d", prefix, l);
        }
    };

    auto check_lanes = [&]() {
        for (int l = 0; l < n_lanes; l++) {
            ggml_set_output(lane[l]);
            checks.push_back({ lane[l], float(value[l]) });
        }
    };

    seed(0, "seed");

    std::vector<ggml_tensor *> older       = lane;
    std::vector<int64_t>       value_older = value;

    for (int round = 0; round < n_rounds; round++) {
        // a backend the previous node did not use, so that the round is not absorbed into the split before it
        const int b = (g.backend_id.back() + 1) % n_backends;

        const std::vector<ggml_tensor *> prev       = lane;
        const std::vector<int64_t>       value_prev = value;

        switch (round % 5) {
            case 0:
                for (int p = 0; p < n_lanes/2; p++) {
                    const int la   = 2*p;
                    const int lb   = 2*p + 1;
                    const int prod = (b + p) % n_backends;
                    const int cons = (prod + 1) % n_backends;

                    // one split producing two values ...
                    for (int l : { la, lb }) {
                        lane[l] = g.add(ggml_add(ctx_compute.get(), lane[l], consts.one[prod]), prod);
                        value[l]++;
                        ggml_format_name(lane[l], "r%d_prod%d", round, l);
                    }

                    // ... and two splits that each consume one of them, with no dependency on each other
                    lane[la] = g.add(ggml_add(ctx_compute.get(), lane[la], consts.one[cons]), cons);
                    value[la]++;
                    ggml_format_name(lane[la], "r%d_cons%d", round, la);

                    lane[lb] = g.add(ggml_add(ctx_compute.get(), lane[lb], consts.one[prod]), prod);
                    value[lb]++;
                    ggml_format_name(lane[lb], "r%d_cons%d", round, lb);
                }
                break;
            case 1:
                check_lanes();
                seed(b, "restart");
                break;
            case 2:
            case 3:
                for (int l = 0; l < n_lanes; l++) {
                    const int  partner    = (l + 1 + round) % n_lanes;
                    const bool reach_back = round >= 2 && l == round % n_lanes;

                    ggml_tensor * a  = reach_back ? older[l]       : prev[l];
                    const int64_t va = reach_back ? value_older[l] : value_prev[l];

                    lane[l]  = g.add(ggml_add(ctx_compute.get(), a, prev[partner]), b);
                    value[l] = va + value_prev[partner];
                    ggml_format_name(lane[l], "r%d_lane%d", round, l);
                }
                break;
            case 4:
                lane[0]  = g.add(ggml_add(ctx_compute.get(), prev[0], consts.one[b]), b);
                value[0] = value_prev[0] + 1;
                ggml_format_name(lane[0], "r%d_single", round);
                break;
            default:
                GGML_ABORT("unexpected round %d", round);
        }

        older       = prev;
        value_older = value_prev;
    }

    check_lanes();

    test_result ok = TEST_OK;
    for (const helper_check & c : checks) {
        if (c.expected >= float(1 << 24)) { // the counts have to stay exact in f32
            ok = fail("expected result %.0f does not fit into the f32 mantissa, lower n_rounds", c.expected);
            break;
        }
    }

    if (ok == TEST_OK) {
        ok = run_and_check(sched.get(), g, backends, checks, tensor_len);
    }

    return ok;
}

// Created in response to https://github.com/ggml-org/llama.cpp/issues/23321
// Currently, input copies to splits synchronize split execution.
// CPU split N+1 could overwrite output of split N if this was not copied to backend in time.
// Mechanism to test: GPU split with long sleep to clog CUDA stream / vk command queue,
// followed by CPU splits without input, provoking a race condition in the current setup.
//   GPU: 100ms sleep to clog stream/queue
//   CPU: produce {55}
//   GPU: request copy of {55} in CUDA stream, ADD {44}; Output should be {99}
//   CPU: produce {66}
//   GPU: increment both {99} and {66} -> {100} and {67}
//   Correct result is thus {100}, incorrect output is {111} when {55} was overwritten by {66} before the copy started.
// Note: currently only reproducible on async H2D copy (=pinned memory).
static test_result test_inputless_splits_scheduling(ggml_backend_t gpu, ggml_backend_t cpu, int64_t tensor_len, int32_t sleep_us, bool use_device_host_buft) {

    const int GPU = 0;
    const int CPU = 1;

    const std::vector<ggml_backend_t> backends = { gpu, cpu };

    const size_t graph_size = 64;

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_static = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_cpu(ggml_init(params_static));

    ggml_tensor * zero_cpu = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(zero_cpu, "zero_cpu");

    ggml_tensor * val55_cpu = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(val55_cpu, "val55_cpu");

    ggml_tensor * val66_cpu = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(val66_cpu, "val66_cpu");

    ggml_backend_buffer_ptr buf_cpu(ggml_backend_alloc_ctx_tensors(ctx_cpu.get(), cpu));
    GGML_ASSERT(buf_cpu != nullptr);

    ggml_context_ptr ctx_gpu(ggml_init(params_static));

    ggml_tensor * zero_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(zero_gpu, "zero_gpu");

    ggml_tensor * one_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(one_gpu, "one_gpu");

    ggml_tensor * val44_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(val44_gpu, "val44_gpu");

    ggml_backend_buffer_ptr buf_gpu(ggml_backend_alloc_ctx_tensors(ctx_gpu.get(), gpu));
    GGML_ASSERT(buf_gpu != nullptr);

    std::vector<float> data(tensor_len);

    std::fill(data.begin(), data.end(), 0.0f);
    ggml_backend_tensor_set(zero_cpu, data.data(), 0, ggml_nbytes(zero_cpu));
    ggml_backend_tensor_set(zero_gpu, data.data(), 0, ggml_nbytes(zero_gpu));

    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(one_gpu, data.data(), 0, ggml_nbytes(one_gpu));

    std::fill(data.begin(), data.end(), 44.0f);
    ggml_backend_tensor_set(val44_gpu, data.data(), 0, ggml_nbytes(val44_gpu));

    std::fill(data.begin(), data.end(), 55.0f);
    ggml_backend_tensor_set(val55_cpu, data.data(), 0, ggml_nbytes(val55_cpu));

    std::fill(data.begin(), data.end(), 66.0f);
    ggml_backend_tensor_set(val66_cpu, data.data(), 0, ggml_nbytes(val66_cpu));

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    // GPU: add then sleep - occupies the GPU while later splits run
    ggml_tensor * delayed = g.add(ggml_add(ctx_compute.get(), zero_gpu, one_gpu), GPU);
    ggml_set_name(delayed, "to_delay");
    delayed = g.add(ggml_sleep(ctx_compute.get(), delayed, sleep_us), GPU);
    ggml_set_name(delayed, "delayed");

    // CPU: 0 + 55 -> 55
    ggml_tensor * v55 = g.add(ggml_add(ctx_compute.get(), zero_cpu, val55_cpu), CPU);
    ggml_set_name(v55, "v55");

    // GPU: 55 + 44 -> 99
    ggml_tensor * v99 = g.add(ggml_add(ctx_compute.get(), v55, val44_gpu), GPU);
    ggml_set_name(v99, "v99");

    // CPU: 0 + 66 -> 66
    ggml_tensor * v66 = g.add(ggml_add(ctx_compute.get(), zero_cpu, val66_cpu), CPU);
    ggml_set_name(v66, "v66");

    // GPU: increment both of the previous split outputs
    ggml_tensor * out99 = g.add(ggml_add(ctx_compute.get(), v99, one_gpu), GPU);
    ggml_set_name(out99, "out99");

    ggml_tensor * out66 = g.add(ggml_add(ctx_compute.get(), v66, one_gpu), GPU);
    ggml_set_name(out66, "out66");

    ggml_set_output(delayed);
    ggml_set_output(out99);
    ggml_set_output(out66);

    const test_result ok = run_and_check(sched.get(), g, backends, {
        { delayed, 1.0f   },
        { out99,   100.0f },
        { out66,   67.0f  },
    }, tensor_len);

    // the race needs the allocator to reuse the memory of the first CPU split for the second one
    note("v55 and v66 %s (v55=%p v66=%p)", v55->data == v66->data ? "alias" : "do not alias", v55->data, v66->data);

    return ok;
}

struct copy_cb_state {
    int count = 0;
    std::set<std::string> dst_names;
    std::string bad_name;
};

static bool count_copy_cb(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph *, void * user_data) {
    auto * state = (copy_cb_state *) user_data;
    state->count++;
    state->dst_names.insert(dst->name);
    const std::string prefix = std::string(ggml_backend_name(backend)) + "#" + src->name + "#";
    if (strncmp(dst->name, prefix.c_str(), prefix.size()) != 0) {
        state->bad_name = dst->name;
    }
    return false;
}

// host weights read by every pass, like the weights of a looped layer
// each split must get its own copy: one copy callback per split, and the compute buffer does not grow with the passes
static test_result test_host_weight_read_by_several_splits(ggml_backend_t gpu, ggml_backend_t cpu, int64_t tensor_len) {
    const std::vector<ggml_backend_t> backends = { gpu, cpu };

    ggml_init_params params_static = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_cpu(ggml_init(params_static));

    ggml_tensor * wa = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(wa, "blk.12.ffn_gate_up_exps.weight");

    ggml_tensor * wb = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(wb, "wb");

    ggml_backend_buffer_ptr buf_cpu(ggml_backend_alloc_ctx_tensors(ctx_cpu.get(), cpu));
    GGML_ASSERT(buf_cpu != nullptr);
    ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (ggml_backend_supports_buft(gpu, ggml_backend_buffer_get_type(buf_cpu.get()))) {
        return skip("%s reads the CPU buffer directly, no copy is made", ggml_backend_name(gpu));
    }

    ggml_context_ptr ctx_gpu(ggml_init(params_static));

    ggml_tensor * zero_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(zero_gpu, "zero_gpu");

    ggml_backend_buffer_ptr buf_gpu(ggml_backend_alloc_ctx_tensors(ctx_gpu.get(), gpu));
    GGML_ASSERT(buf_gpu != nullptr);

    std::vector<float> data(tensor_len);

    std::fill(data.begin(), data.end(), 0.0f);
    ggml_backend_tensor_set(zero_gpu, data.data(), 0, ggml_nbytes(zero_gpu));

    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));

    std::fill(data.begin(), data.end(), 2.0f);
    ggml_backend_tensor_set(wb, data.data(), 0, ggml_nbytes(wb));

    const size_t graph_size = 64;

    size_t buf_size_one_pass = 0;

    for (int n_pass : { 1, 3 }) {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        // start from a computed tensor, so that every pass has the same live tensors
        ggml_tensor * cur = ggml_add(ctx_compute.get(), zero_gpu, zero_gpu);
        nodes.push_back(cur);
        // wa + wa reads the same weight twice in one split, it must still get one copy
        for (int p = 0; p < n_pass; p++) {
            ggml_tensor * waa = ggml_add(ctx_compute.get(), wa, wa);
            nodes.push_back(waa);
            cur = ggml_add(ctx_compute.get(), cur, waa);
            nodes.push_back(cur);
            cur = ggml_add(ctx_compute.get(), cur, wb);
            nodes.push_back(cur);
        }
        ggml_set_name(cur, "out");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("n_pass = %d: failed to allocate the graph", n_pass);
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("n_pass = %d: failed to compute the graph", n_pass);
        }

        const float expected = 4.0f*n_pass;
        ggml_backend_tensor_get(cur, data.data(), 0, ggml_nbytes(cur));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != expected) {
                return fail("n_pass = %d: out[%" PRId64 "] = %f, expected %f", n_pass, i, data[i], expected);
            }
        }

        const size_t buf_size = ggml_backend_sched_get_buffer_size(sched.get(), gpu);
        note("n_pass = %d: %s compute buffer = %zu bytes", n_pass, ggml_backend_name(gpu), buf_size);

        if (cb_state.count != 2*n_pass) {
            return fail("n_pass = %d: copy callback ran %d times, expected %d", n_pass, cb_state.count, 2*n_pass);
        }

        if ((int) cb_state.dst_names.size() != 2*n_pass) {
            return fail("n_pass = %d: got %zu distinct copy names, expected %d", n_pass, cb_state.dst_names.size(), 2*n_pass);
        }

        if (!cb_state.bad_name.empty()) {
            return fail("n_pass = %d: copy name '%s' is not <backend>#<weight>#<suffix>", n_pass, cb_state.bad_name.c_str());
        }

        if (n_pass == 1) {
            buf_size_one_pass = buf_size;
        } else if (buf_size > buf_size_one_pass) {
            return fail("n_pass = %d: compute buffer = %zu bytes, %zu bytes with one pass", n_pass, buf_size, buf_size_one_pass);
        }
    }

    // a view of a host weight must also get its own split and copy on each reader
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        ggml_tensor * wa_view = ggml_view_1d(ctx_compute.get(), wa, tensor_len, 0);
        ggml_tensor * cur = ggml_add(ctx_compute.get(), zero_gpu, zero_gpu);
        nodes.push_back(cur);
        // consecutive reads of the same host weight view must each start a new split and copy
        cur = ggml_add(ctx_compute.get(), cur, wa_view);
        nodes.push_back(cur);
        cur = ggml_add(ctx_compute.get(), cur, wa_view);
        nodes.push_back(cur);

        ggml_set_name(cur, "out_view");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("view: failed to allocate the graph");
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("view: failed to compute the graph");
        }

        ggml_backend_tensor_get(cur, data.data(), 0, ggml_nbytes(cur));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 2.0f) {
                return fail("view: out[%" PRId64 "] = %f, expected 2.000000", i, data[i]);
            }
        }

        if (ggml_backend_sched_get_n_splits(sched.get()) != 3) {
            return fail("view: got %d splits, expected 3", ggml_backend_sched_get_n_splits(sched.get()));
        }

        if (cb_state.count != 2) {
            return fail("view: copy callback ran %d times, expected 2", cb_state.count);
        }

        if (cb_state.dst_names.size() != 2) {
            return fail("view: got %zu distinct copy names, expected 2", cb_state.dst_names.size());
        }
    }

    // an active branch must not trigger the copy callback on an unselected branch reading the same host weight
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        ggml_tensor * b0 = ggml_add(ctx_compute.get(), zero_gpu, wa);
        nodes.push_back(b0);

        ggml_tensor * b1 = ggml_add(ctx_compute.get(), wa, wa);
        nodes.push_back(b1);

        ggml_tensor * branches[2] = { b0, b1 };
        ggml_tensor * out = ggml_build_forward_select(gf, branches, 2, 1);
        ggml_set_name(out, "out_select");
        ggml_set_output(out);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("select: failed to allocate the graph");
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("select: failed to compute the graph");
        }

        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 2.0f) {
                return fail("select: out[%" PRId64 "] = %f, expected 2.000000", i, data[i]);
            }
        }

        if (cb_state.count != 1) {
            return fail("select: copy callback ran %d times, expected 1", cb_state.count);
        }
    }

    // with parallel = true (n_copies > 1), host weights keep one shared copy across splits
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false, /*parallel =*/ true);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        ggml_tensor * cur = ggml_add(ctx_compute.get(), zero_gpu, zero_gpu);
        nodes.push_back(cur);
        for (int p = 0; p < 2; p++) {
            cur = ggml_add(ctx_compute.get(), cur, wa);
            nodes.push_back(cur);
            cur = ggml_add(ctx_compute.get(), cur, wb);
            nodes.push_back(cur);
        }
        ggml_set_name(cur, "out_parallel");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("parallel: failed to allocate the graph");
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("parallel: failed to compute the graph");
        }

        ggml_backend_tensor_get(cur, data.data(), 0, ggml_nbytes(cur));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 6.0f) {
                return fail("parallel: out[%" PRId64 "] = %f, expected 6.000000", i, data[i]);
            }
        }

        const int expected_cb = ggml_backend_sched_get_n_copies(sched.get()) > 1 ? 2 : 4;
        if (cb_state.count != expected_cb) {
            return fail("parallel: copy callback ran %d times, expected %d", cb_state.count, expected_cb);
        }
    }

    // changing buffer usage between alloc and recompute must still copy the split-local input
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        ggml_tensor * out = ggml_add(ctx_compute.get(), wa, wa);
        ggml_set_name(out, "out_usage_change");
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_tensor_backend(sched.get(), out, gpu);

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("usage_change: failed to allocate the graph");
        }

        std::fill(data.begin(), data.end(), 2.0f);
        ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));
        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("usage_change: failed first compute");
        }
        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 4.0f) {
                return fail("usage_change: first out[%" PRId64 "] = %f, expected 4.000000", i, data[i]);
            }
        }

        std::fill(data.begin(), data.end(), 5.0f);
        ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));
        ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
        const enum ggml_status st = ggml_backend_sched_graph_compute(sched.get(), gf);
        ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (st != GGML_STATUS_SUCCESS) {
            return fail("usage_change: failed second compute");
        }
        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 10.0f) {
                return fail("usage_change: second out[%" PRId64 "] = %f, expected 10.000000", i, data[i]);
            }
        }
    }

    return TEST_OK;
}

// Test that all async backends transmit their activations to the following async backend correctly. No user inputs tested.
static test_result test_chain_all_backends(const std::vector<ggml_backend_t> & backends, int64_t tensor_len, int32_t sleep_us,
        bool use_device_host_buft) {

    const int n_backends = (int) backends.size();

    std::vector<int> seq;

    auto push = [&](int b) {
        if (seq.empty() || seq.back() != b) {
            seq.push_back(b);
        }
    };

    for (int i = 0; i < n_backends; i++) {
        for (int j = 0; j < n_backends; j++) {
            if (i != j) {
                push(i);
                push(j);
            }
        }
    }

    const size_t n_nodes    = seq.size();
    const size_t n_sleeps   = sleep_us > 0 ? n_nodes : 0; // one sleep per split
    const size_t graph_size = n_nodes + n_sleeps + n_backends + 1; // see sched->hash_set FIXME, one "one" per backend plus the "zero" that starts the chain

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * out = nullptr;
    for (size_t k = 0; k < n_nodes; k++) {
        const int b = seq[k];

        out = g.add(ggml_add(ctx_compute.get(), k == 0 ? consts.zero[b] : out, consts.one[b]), b);

        // the sleep keeps the backend busy, so that the next one has to wait for this split
        if (sleep_us > 0) {
            out = g.add(ggml_sleep(ctx_compute.get(), out, sleep_us), b);
        }
    }
    ggml_set_name(out, "out");
    ggml_set_output(out);

    const test_result ok = run_and_check(sched.get(), g, backends, {{ out, float(n_nodes) }}, tensor_len);

    return ok;
}

// Tests data transfer between all combinations of backend pairs
// The receiving split takes one activation from the sender plus n_inputs user inputs
static test_result test_pair_user_inputs(const std::vector<ggml_backend_t> & backends, int b_send, int b_recv, int64_t tensor_len,
        int n_inputs, bool inputs_on_sender, bool parallel, bool use_device_host_buft) {

    const size_t graph_size = 64;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft, parallel);

    // placing the inputs on the sender makes the receiving split copy all of them, placing them on the
    // receiver leaves the activation as its only input
    const int b_inputs = inputs_on_sender ? b_send : b_recv;

    ggml_init_params params_inputs = {
        /*.mem_size   =*/ n_inputs*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_inputs(ggml_init(params_inputs));

    std::vector<ggml_tensor *> inputs;
    for (int k = 0; k < n_inputs; k++) {
        ggml_tensor * in = ggml_new_tensor_1d(ctx_inputs.get(), GGML_TYPE_F32, tensor_len);
        ggml_format_name(in, "in%d", k);
        ggml_set_input(in);
        inputs.push_back(in);
    }

    ggml_backend_buffer_ptr buf_inputs(ggml_backend_alloc_ctx_tensors(ctx_inputs.get(), backends[b_inputs]));
    GGML_ASSERT(buf_inputs != nullptr);

    std::vector<float> data(tensor_len);
    std::fill(data.begin(), data.end(), 1.0f);
    for (ggml_tensor * in : inputs) {
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));
    }

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * out = g.add(ggml_add(ctx_compute.get(), consts.zero[b_send], consts.one[b_send]), b_send);

    for (ggml_tensor * in : inputs) {
        out = g.add(ggml_add(ctx_compute.get(), out, in), b_recv);
    }
    ggml_set_name(out, "out");
    ggml_set_output(out);

    test_result ok = run_and_check(sched.get(), g, backends, {{ out, float(1 + n_inputs) }}, tensor_len);

    for (ggml_tensor * in : inputs) {
        if (ok != TEST_OK) {
            break;
        }
        ggml_backend_tensor_get(in, data.data(), 0, ggml_nbytes(in));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 1.0f) {
                ok = fail("%s[%" PRId64 "] = %f after compute, expected 1.000000 - the input was modified", ggml_get_name(in), i, data[i]);
                break;
            }
        }
    }

    return ok;
}

// Tests that the user can overwrite an input as soon as ggml_backend_sched_graph_compute_async returns.
// The same graph is computed twice without synchronizing in between:
//   GPU: 0 + 1 -> sleep -> + in
// The first compute keeps the GPU busy, so the copy of the input of the second compute is queued behind the sleep.
// The input is overwritten with {100} right after the second compute is submitted.
// Correct result is {1 + 2} = {3}, incorrect output is {101} when the copy read the input after it was overwritten.
static test_result test_user_input_overwrite_after_async(ggml_backend_t gpu, ggml_backend_t cpu, int64_t tensor_len,
        int32_t sleep_us, bool parallel, bool use_device_host_buft) {

    const int GPU = 0;

    const std::vector<ggml_backend_t> backends = { gpu, cpu };

    const size_t graph_size = 64;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft, parallel);

    ggml_init_params params_input = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_input(ggml_init(params_input));

    ggml_tensor * in = ggml_new_tensor_1d(ctx_input.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(in, "in");
    ggml_set_input(in);

    // the same buffer type as the CPU backend of the scheduler, pinned memory makes the copy of the input async
    ggml_backend_buffer_type_t buft_input = ggml_backend_get_default_buffer_type(cpu);
    if (use_device_host_buft) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
        if (host != nullptr) {
            buft_input = host;
        }
    }
    ggml_backend_buffer_ptr buf_input(ggml_backend_alloc_ctx_tensors_from_buft(ctx_input.get(), buft_input));
    GGML_ASSERT(buf_input != nullptr);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * delayed = g.add(ggml_add(ctx_compute.get(), consts.zero[GPU], consts.one[GPU]), GPU);
    delayed = g.add(ggml_sleep(ctx_compute.get(), delayed, sleep_us), GPU);

    ggml_tensor * out = g.add(ggml_add(ctx_compute.get(), delayed, in), GPU);
    ggml_set_name(out, "out");
    ggml_set_output(out);

    for (size_t i = 0; i < g.nodes.size(); i++) {
        if (!backend_supports_op(gpu, g.nodes[i])) {
            return skip("%s does not support %s", ggml_backend_name(gpu), ggml_op_name(g.nodes[i]->op));
        }
    }

    ggml_backend_sched_reset(sched.get());
    for (ggml_tensor * node : g.nodes) {
        ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
    }
    if (!ggml_backend_sched_alloc_graph(sched.get(), g.gf)) {
        return fail("failed to allocate the graph");
    }

    std::vector<float> data(tensor_len);

    for (float value : { 1.0f, 2.0f }) {
        std::fill(data.begin(), data.end(), value);
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));

        if (ggml_backend_sched_graph_compute_async(sched.get(), g.gf) != GGML_STATUS_SUCCESS) {
            return fail("failed to compute the graph");
        }
    }

    std::fill(data.begin(), data.end(), 100.0f);
    ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));

    ggml_backend_sched_synchronize(sched.get());

    ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
    for (int64_t i = 0; i < tensor_len; i++) {
        if (data[i] != 3.0f) {
            return fail("%s[%" PRId64 "] = %f, expected 3.000000 - the input was read after it was overwritten", ggml_get_name(out), i, data[i]);
        }
    }

    return TEST_OK;
}

// Tests Y-shaped scheduling: two parallel lanes merging into 1. Lane A and B, merging into a single split.
// The lanes join in a final split on backend_a that receives one activation from each of the two backend_b splits.
static test_result test_y_shaped_graph(const std::vector<ggml_backend_t> & backends, int backend_a, int backend_b, int64_t tensor_len,
        int32_t sleep_us, bool use_device_host_buft) {

    const size_t graph_size = 64;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * seed_a = g.add(ggml_add(ctx_compute.get(), consts.zero[backend_a], consts.one[backend_a]), backend_a);
    ggml_set_name(seed_a, "seed_a");

    // only lane a sleeps, so that lane b is scheduled while it is still running
    if (sleep_us > 0) {
        seed_a = g.add(ggml_sleep(ctx_compute.get(), seed_a, sleep_us), backend_a);
        ggml_set_name(seed_a, "seed_a_delayed");
    }

    ggml_tensor * lane_a = g.add(ggml_add(ctx_compute.get(), seed_a, consts.one[backend_b]), backend_b);
    ggml_set_name(lane_a, "lane_a");

    if (sleep_us > 0) {
        lane_a = g.add(ggml_sleep(ctx_compute.get(), lane_a, sleep_us), backend_b);
        ggml_set_name(lane_a, "lane_a_delayed");
    }

    ggml_tensor * seed_b = g.add(ggml_add(ctx_compute.get(), consts.zero[backend_a], consts.one[backend_a]), backend_a);
    ggml_set_name(seed_b, "seed_b");

    ggml_tensor * lane_b = g.add(ggml_add(ctx_compute.get(), seed_b, consts.one[backend_b]), backend_b);
    ggml_set_name(lane_b, "lane_b");

    // neither lane ends on backend_a, so both activations are inputs of the last split
    ggml_tensor * out = g.add(ggml_add(ctx_compute.get(), lane_a, lane_b), backend_a);
    ggml_set_name(out, "out");
    ggml_set_output(out);

    const test_result ok = run_and_check(sched.get(), g, backends, {{ out, 4.0f }}, tensor_len);

    return ok;
}

// on CUDA only mm_moved moves, next to mm_first; the bias MUL_MAT and the MUL_MATs after a write to their src1 stay
static test_result test_mul_mat_shared_src1(ggml_backend_t backend, ggml_backend_t cpu, bool use_device_host_buft) {
    const std::vector<ggml_backend_t> backends = { backend, cpu };

    const int     GPU        = 0;
    const int64_t ne         = 64;
    const size_t  graph_size = 64;

    backend_consts consts(backends, ne);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_context_ptr ctx_static(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * w       = ggml_new_tensor_2d(ctx_static.get(), GGML_TYPE_Q8_0, ne, ne);
    ggml_tensor * row_ids = ggml_new_tensor_1d(ctx_static.get(), GGML_TYPE_I64, 1);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx_static.get(), backend));
    GGML_ASSERT(buf != nullptr);

    // w is 127, row_ids selects row 0
    const std::vector<float> w_f32(ne*ne, 127.0f);
    std::vector<uint8_t> w_q8_0(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, w_f32.data(), w_q8_0.data(), 0, ne, ne, nullptr);
    ggml_backend_tensor_set(w, w_q8_0.data(), 0, ggml_nbytes(w));
    const int64_t row_id = 0;
    ggml_backend_tensor_set(row_ids, &row_id, 0, sizeof(row_id));

    ggml_context_ptr ctx_compute(ggml_init({ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }));
    ggml_context * ctx = ctx_compute.get();
    helper_graph g(ctx, graph_size);

    ggml_tensor * one = consts.one[GPU];
    ggml_tensor * x   = g.add(ggml_scale(ctx, one, 127.0f), GPU);

    ggml_tensor * mm_first = g.add(ggml_set_name(ggml_mul_mat(ctx, w, x), "mm_first"), GPU);
    g.add(ggml_scale(ctx, one, 3.0f), GPU);
    ggml_tensor * mm_moved = g.add(ggml_set_name(ggml_mul_mat(ctx, w, x), "mm_moved"), GPU);

    ggml_tensor * mm_bias = g.add(ggml_set_name(ggml_add(ctx, g.add(ggml_mul_mat(ctx, w, x), GPU), one), "mm_bias"), GPU);
    g.add(ggml_scale_inplace(ctx, x, 2.0f), GPU);
    ggml_tensor * mm_after_inplace = g.add(ggml_set_name(ggml_mul_mat(ctx, w, x), "mm_after_inplace"), GPU);

    ggml_tensor * base = g.add(ggml_scale(ctx, one, 127.0f), GPU);
    ggml_tensor * view = ggml_view_1d(ctx, base, ne, 0);
    ggml_tensor * mm_view = g.add(ggml_set_name(ggml_mul_mat(ctx, w, view), "mm_view"), GPU);
    g.add(ggml_set_rows(ctx, base, g.add(ggml_scale(ctx, one, 254.0f), GPU), row_ids), GPU);
    ggml_tensor * mm_after_set_rows = g.add(ggml_set_name(ggml_mul_mat(ctx, w, view), "mm_after_set_rows"), GPU);

    // exact in F32
    const float dot = 127.0f*127.0f*(float) ne;
    const std::vector<helper_check> checks = {
        { mm_first, dot }, { mm_moved, dot }, { mm_bias, dot + 1.0f }, { mm_after_inplace, 2.0f*dot }, { mm_view, dot }, { mm_after_set_rows, 2.0f*dot },
    };
    for (const helper_check & c : checks) {
        ggml_set_output(c.tensor);
    }

    const auto graph_nodes = [&]() {
        std::vector<ggml_tensor *> nodes;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); i++) {
            nodes.push_back(ggml_graph_node(g.gf, i));
        }
        return nodes;
    };
    const std::vector<ggml_tensor *> original = graph_nodes();
    // the expected order after the CUDA reorder: mm_moved right after mm_first, the other nodes in their order
    std::vector<ggml_tensor *> expected = original;
    expected.erase(std::find(expected.begin(), expected.end(), mm_moved));
    expected.insert(std::find(expected.begin(), expected.end(), mm_first) + 1, mm_moved);

    const test_result res = run_and_check(sched.get(), g, backends, checks, ne);
    if (res != TEST_OK || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend))), "CUDA") != 0) {
        return res;
    }
    const std::vector<ggml_tensor *> nodes = graph_nodes();
    if (nodes == original) {
        return skip("node order not checked: CUDA did not reorder the graph (no MMVQ groups on this GPU, or fusion disabled)");
    }
    for (size_t i = 0; i < nodes.size(); i++) {
        if (nodes[i] != expected[i]) {
            return fail("node %zu is %s '%s', expected %s '%s'", i, ggml_op_desc(nodes[i]), ggml_get_name(nodes[i]),
                    ggml_op_desc(expected[i]), ggml_get_name(expected[i]));
        }
    }
    return TEST_OK;
}

static const char * dev_type_name(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "ACCEL";
        case GGML_BACKEND_DEVICE_TYPE_META:  return "META";
    }
    return "UNKNOWN";
}

static ggml_backend_meta_split_state meta_mirrored(const ggml_tensor * /*tensor*/, void * /*user_data*/) {
    ggml_backend_meta_split_state split = {};
    split.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    split.nr[0] = 1;
    split.n_segments = 1;
    return split;
}

static ggml_backend_meta_split_state meta_single_device(const ggml_tensor * /*tensor*/, void * user_data) {
    ggml_backend_meta_split_state split = {};
    split.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
    split.ne[*static_cast<int *>(user_data)] = 1;
    split.nr[0] = 1;
    split.n_segments = 1;
    return split;
}

static test_result test_meta_copy(
        ggml_backend_t gpu0, ggml_backend_t gpu1, ggml_backend_t cpu,
        bool mirrored, int owner, int receiver, bool parallel, bool roundtrip, bool meta_async = false) {
    static int owners[] = { 0, 1 };
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_dev_t meta_device = mirrored
        ? ggml_backend_meta_device(devices, 2, meta_mirrored, nullptr)
        : ggml_backend_meta_device(devices, 2, meta_single_device, &owners[owner]);
    ggml_backend_ptr meta(ggml_backend_dev_init(meta_device, nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    const std::vector<ggml_backend_t> backends = { meta.get(), receiver == 0 ? gpu0 : gpu1, cpu };
    const int64_t n = meta_async ? 128 : 4096;
    constexpr size_t graph_size = 32;
    backend_consts consts(backends, n);
    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, false, parallel);
    ggml_backend_sched_set_meta_async_copy(sched.get(), meta_async);
    ggml_init_params params = { (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    helper_graph g(ctx.get(), graph_size);
    ggml_tensor * src = roundtrip
        ? g.add(ggml_add(ctx.get(), g.add(ggml_add(ctx.get(), consts.zero[1], consts.one[1]), 1), consts.one[0]), 0)
        : g.add(ggml_add(ctx.get(), consts.zero[0], consts.one[0]), 0);
    ggml_tensor * out = g.add(ggml_add(ctx.get(), src, consts.one[1]), 1);
    ggml_set_output(out);
    return run_and_check(sched.get(), g, backends, {{ out, roundtrip ? 3.0f : 2.0f }}, n);
}

static ggml_backend_meta_split_state meta_mat_allreduce(const ggml_tensor * tensor, void * /*user_data*/) {
    ggml_backend_meta_split_state split = {};
    if (std::strstr(tensor->name, "w_up") != nullptr) {
        split.axis = GGML_BACKEND_SPLIT_AXIS_1;
        split.ne[0] = tensor->ne[1] / 2;
        split.ne[1] = tensor->ne[1] / 2;
        split.nr[0] = 1;
        split.n_segments = 1;
        return split;
    }
    if (std::strstr(tensor->name, "w_down") != nullptr) {
        split.axis = GGML_BACKEND_SPLIT_AXIS_0;
        split.ne[0] = tensor->ne[0] / 2;
        split.ne[1] = tensor->ne[0] / 2;
        split.nr[0] = 1;
        split.n_segments = 1;
        return split;
    }
    split.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    split.nr[0] = 1;
    split.n_segments = 1;
    return split;
}

enum class meta_post { none, add, hc };

static test_result test_meta_allreduce_replay(
        ggml_backend_t gpu0, ggml_backend_t gpu1, ggml_backend_t cpu, int n_layers, meta_post post = meta_post::none,
        int64_t dim = 8, int64_t n_cols = 2, bool clear_graphs = false, bool shared_input = false) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_dev_t meta_device = ggml_backend_meta_device(devices, 2, meta_mat_allreduce, nullptr);
    ggml_backend_ptr meta(ggml_backend_dev_init(meta_device, nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    const std::vector<ggml_backend_t> backends = { meta.get(), cpu };
    const size_t graph_size = (size_t) n_layers * 4 + 16;

    ggml_backend_buffer_type_t meta_buft = ggml_backend_get_default_buffer_type(meta.get());
    ggml_init_params wparams = { (size_t) (2 * n_layers + 4) * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(wparams));

    std::vector<ggml_tensor *> w_up(n_layers);
    std::vector<ggml_tensor *> w_down(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        w_up[l] = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, dim);
        ggml_format_name(w_up[l], "w_up_%d", l);
        w_down[l] = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, dim);
        ggml_format_name(w_down[l], "w_down_%d", l);
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, n_cols);
    ggml_set_name(x, "x");
    ggml_set_input(x);
    ggml_tensor * hc_state = nullptr;
    ggml_tensor * hc_gate = nullptr;
    if (post == meta_post::hc) {
        hc_state = ggml_new_tensor_3d(ctx_w.get(), GGML_TYPE_F32, dim, 2, n_cols);
        hc_gate = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, 3, n_cols);
    }

    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), meta_buft));
    std::vector<float> w_up_data(dim * dim, 2.0f / dim);
    std::vector<float> w_down_data(dim * dim, 1.0f / dim);
    for (int l = 0; l < n_layers; ++l) {
        ggml_backend_tensor_set(w_up[l], w_up_data.data(), 0, ggml_nbytes(w_up[l]));
        ggml_backend_tensor_set(w_down[l], w_down_data.data(), 0, ggml_nbytes(w_down[l]));
    }
    if (post == meta_post::hc) {
        const std::vector<float> states(ggml_nelements(hc_state), 0.5f);
        const std::vector<float> gates = {8.0f, 0.0f, 0.0f, -8.0f, 0.0f, 0.0f};
        ggml_backend_tensor_set(hc_state, states.data(), 0, ggml_nbytes(hc_state));
        ggml_backend_tensor_set(hc_gate, gates.data(), 0, ggml_nbytes(hc_gate));
    }

    ggml_init_params gparams = { graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
    ggml_context_ptr ctx_g(ggml_init(gparams));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_g.get(), graph_size, false);
    ggml_tensor * cur = x;
    float scale = 1.0f;
    for (int l = 0; l < n_layers; ++l) {
        ggml_tensor * h = ggml_mul_mat(ctx_g.get(), w_up[l], cur);
        ggml_tensor * down = ggml_mul_mat(ctx_g.get(), w_down[l], h);
        cur = post == meta_post::add ? ggml_add(ctx_g.get(), cur, down) : down;
        scale *= post == meta_post::add ? 3.0f : 2.0f;
    }
    if (post == meta_post::hc) {
        auto * view = ggml_view_2d(ctx_g.get(), hc_gate, 2, n_cols, hc_gate->nb[1], sizeof(float));
        auto * gate = ggml_scale(ctx_g.get(), ggml_sigmoid(ctx_g.get(), view), 2.0f);
        cur = ggml_dsv4_hc_post(ctx_g.get(), cur, hc_state, gate, nullptr);
    }
    cur = ggml_relu(ctx_g.get(), cur);
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, false);
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        return fail("failed to allocate graph");
    }

    std::vector<float> in_data(dim * n_cols);
    std::vector<float> out_data(ggml_nelements(cur));
    for (int step = 1; step <= 6; ++step) {
        const float v = (float) step;
        std::fill(in_data.begin(), in_data.end(), v);
        ggml_backend_tensor_set(x, in_data.data(), 0, ggml_nbytes(x));
        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("compute failed at step %d", step);
        }
        ggml_backend_tensor_get(cur, out_data.data(), 0, ggml_nbytes(cur));
        const float expected = v * scale + (post == meta_post::hc ? 0.5f : 0.0f);
        for (size_t k = 0; k < out_data.size(); ++k) {
            if (out_data[k] != expected) {
                return fail("step %d out[%zu] = %f, expected %f", step, k, out_data[k], expected);
            }
        }
    }

    if (clear_graphs && !ggml_backend_meta_clear_graphs(meta.get())) {
        return skip("graph cache clearing unavailable");
    }

    // Queue input and output copies around several replays on both Meta streams.
    if (auto * host_buft = ggml_backend_dev_host_buffer_type(devices[0])) {
        ggml_backend_ptr producer;
        ggml_backend_event_ptr written, consumed;
        if (shared_input) {
            auto dev = ggml_backend_meta_device(devices, 2, meta_mirrored, nullptr);
            if (dev == meta_device || !ggml_backend_dev_supports_buft(dev, meta_buft)) {
                return fail("expected distinct Meta devices with compatible CUDA ranks");
            }
            producer.reset(ggml_backend_dev_init(dev, nullptr));
            written.reset(ggml_backend_event_new(dev));
            consumed.reset(ggml_backend_event_new(dev));
            if (!producer || !written || !consumed) {
                return fail("cannot initialize shared input streams");
            }
        }
        constexpr int queued = 6;
        const size_t in_count = in_data.size();
        const size_t out_count = out_data.size();
        ggml_backend_buffer_ptr host(ggml_backend_buft_alloc_buffer(host_buft, queued*(in_count + out_count)*sizeof(float)));
        if (!host) {
            return fail("failed to allocate replay transfer buffer");
        }
        auto * inputs = static_cast<float *>(ggml_backend_buffer_get_base(host.get()));
        auto * outputs = inputs + queued*in_count;
        for (int step = 0; step < queued; ++step) {
            float * input = inputs + step*in_count;
            std::fill_n(input, in_count, (float) (step + 1));
            if (producer && step > 0) {
                ggml_backend_event_wait(producer.get(), consumed.get());
            }
            ggml_backend_tensor_set_async(producer ? producer.get() : meta.get(), x, input, 0, ggml_nbytes(x));
            if (producer) {
                ggml_backend_event_record(written.get(), producer.get());
                ggml_backend_event_wait(meta.get(), written.get());
            }
            if (ggml_backend_sched_graph_compute_async(sched.get(), gf) != GGML_STATUS_SUCCESS) {
                ggml_backend_sched_synchronize(sched.get());
                return fail("queued compute failed at step %d", step);
            }
            if (producer) {
                ggml_backend_event_record(consumed.get(), meta.get());
            }
            ggml_backend_tensor_get_async(meta.get(), cur, outputs + step*out_count, 0, ggml_nbytes(cur));
        }
        ggml_backend_sched_synchronize(sched.get());
        for (int step = 0; step < queued; ++step) {
            const float expected = (float) (step + 1)*scale + (post == meta_post::hc ? 0.5f : 0.0f);
            for (size_t k = 0; k < out_count; ++k) {
                if (outputs[step*out_count + k] != expected) {
                    return fail("queued step %d out[%zu] = %f, expected %f", step, k, outputs[step*out_count + k], expected);
                }
            }
        }
    }
    return TEST_OK;
}

static test_result test_meta_allreduce_shape_switch(
        ggml_backend_t gpu0, ggml_backend_t gpu1, ggml_backend_t cpu) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_dev_t meta_device = ggml_backend_meta_device(devices, 2, meta_mat_allreduce, nullptr);
    ggml_backend_ptr meta(ggml_backend_dev_init(meta_device, nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    const std::vector<ggml_backend_t> backends = { meta.get(), cpu };
    constexpr int64_t dim = 8;
    constexpr int n_layers = 2;
    const size_t graph_size = 24;

    ggml_backend_buffer_type_t meta_buft = ggml_backend_get_default_buffer_type(meta.get());
    ggml_init_params wparams = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(wparams));

    ggml_tensor * w_up[n_layers] = {};
    ggml_tensor * w_down[n_layers] = {};
    for (int l = 0; l < n_layers; ++l) {
        w_up[l] = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, dim);
        ggml_format_name(w_up[l], "w_up_%d", l);
        w_down[l] = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, dim);
        ggml_format_name(w_down[l], "w_down_%d", l);
    }
    ggml_tensor * x2 = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, 2);
    ggml_tensor * x4 = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, dim, 4);
    ggml_set_input(x2);
    ggml_set_input(x4);

    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), meta_buft));
    std::vector<float> w_up_data(dim * dim, 0.25f);
    std::vector<float> w_down_data(dim * dim, 0.125f);
    for (int l = 0; l < n_layers; ++l) {
        ggml_backend_tensor_set(w_up[l], w_up_data.data(), 0, ggml_nbytes(w_up[l]));
        ggml_backend_tensor_set(w_down[l], w_down_data.data(), 0, ggml_nbytes(w_down[l]));
    }

    auto run_shape = [&](ggml_backend_sched_t sched, ggml_tensor * x, int64_t n_cols, float val) -> bool {
        ggml_init_params gparams = { graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
        ggml_context_ptr ctx_g(ggml_init(gparams));
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g.get(), graph_size, false);
        ggml_tensor * cur = x;
        for (int l = 0; l < n_layers; ++l) {
            cur = ggml_mul_mat(ctx_g.get(), w_down[l], ggml_mul_mat(ctx_g.get(), w_up[l], cur));
        }
        cur = ggml_relu(ctx_g.get(), cur);
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            return false;
        }
        std::vector<float> in_data((size_t) (dim * n_cols), val);
        ggml_backend_tensor_set(x, in_data.data(), 0, ggml_nbytes(x));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        std::vector<float> out_data((size_t) (dim * n_cols));
        ggml_backend_tensor_get(cur, out_data.data(), 0, ggml_nbytes(cur));
        const float expected = val * 4.0f;
        for (float v : out_data) {
            if (v != expected) {
                return false;
            }
        }
        return true;
    };

    ggml_backend_sched_ptr sched2 = create_test_scheduler(backends, graph_size, false);
    ggml_backend_sched_ptr sched4 = create_test_scheduler(backends, graph_size, false);

    // Warm up and capture both shapes, rebuild to flip stc_compute, then alternate shapes.
    for (int step = 1; step <= 3; ++step) {
        if (!run_shape(sched2.get(), x2, 2, (float) step)) {
            return fail("sched2 failed during warmup step %d", step);
        }
        if (!run_shape(sched4.get(), x4, 4, (float) step)) {
            return fail("sched4 failed during warmup step %d", step);
        }
    }
    for (int step = 4; step <= 8; ++step) {
        ggml_backend_sched_ptr & s = (step & 1) ? sched2 : sched4;
        ggml_tensor * x = (step & 1) ? x2 : x4;
        const int64_t cols = (step & 1) ? 2 : 4;
        if (!run_shape(s.get(), x, cols, (float) step)) {
            return fail("shape switch failed at step %d (cols=%d)", step, (int) cols);
        }
    }

    return TEST_OK;
}

static ggml_backend_meta_split_state meta_topk_split(const ggml_tensor * tensor, void * /*user_data*/) {
    ggml_backend_meta_split_state split = {};
    if (std::strstr(tensor->name, "w_out") != nullptr) {
        split.axis = GGML_BACKEND_SPLIT_AXIS_1;
        split.ne[0] = tensor->ne[1] / 2;
        split.ne[1] = tensor->ne[1] / 2;
        split.nr[0] = 1;
        split.n_segments = 1;
        return split;
    }
    if (std::strstr(tensor->name, "bias_vals") != nullptr) {
        split.axis = GGML_BACKEND_SPLIT_AXIS_1;
        split.ne[0] = tensor->ne[1] / 2;
        split.ne[1] = tensor->ne[1] / 2;
        split.nr[0] = 1;
        split.n_segments = 1;
        return split;
    }
    if (std::strstr(tensor->name, "bias_idxs") != nullptr || std::strstr(tensor->name, "shard_off") != nullptr) {
        split.axis = GGML_BACKEND_SPLIT_AXIS_0;
        split.ne[0] = tensor->ne[0] / 2;
        split.ne[1] = tensor->ne[0] / 2;
        split.nr[0] = 1;
        split.n_segments = 1;
        return split;
    }
    split.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    split.nr[0] = 1;
    split.n_segments = 1;
    return split;
}

static test_result test_meta_failed_reserve() {
    // Meta caches device pointers for the lifetime of the process.
    static ggml_backend_device dev = {};
    static ggml_backend_buffer_type buft = {};
    static int calls, live;
    calls = live = 0;
    dev.iface.get_name = dev.iface.get_description = [](ggml_backend_dev_t) { return "mock"; };
    dev.iface.get_buffer_type = [](ggml_backend_dev_t) { return &buft; };
    buft.device = &dev;
    buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "mock"; };
    buft.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return alignof(float); };
    buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t size) -> ggml_backend_buffer_t {
        if (++calls == 2) {
            return nullptr;
        }
        ++live;
        ggml_backend_buffer_i iface = {};
        iface.get_base = [](ggml_backend_buffer_t buf) { return buf->context; };
        iface.free_buffer = [](ggml_backend_buffer_t buf) {
            delete[] static_cast<char *>(buf->context);
            --live;
        };
        return ggml_backend_buffer_init(type, iface, new char[size], size);
    };
    ggml_backend_dev_t devices[] = { &dev, &dev };
    auto * type = ggml_backend_dev_buffer_type(ggml_backend_meta_device(devices, 2, meta_mirrored, nullptr));
    ggml_context_ptr ctx(ggml_init({ ggml_graph_overhead() + 2*ggml_tensor_overhead(), nullptr, true }));
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, ggml_sqr(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16)));
    auto * alloc = ggml_gallocr_new(type);
    const bool failed = !ggml_gallocr_reserve(alloc, graph) && calls == 2 && live == 0;
    const bool retried = failed && ggml_gallocr_alloc_graph(alloc, graph) && calls == 4 && live == 2;
    ggml_gallocr_free(alloc);
    if (!retried || live != 0) {
        return fail("Meta allocation cleanup or retry failed");
    }
    calls = 0;
    ggml_context_ptr weights(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    auto * weight = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 16);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), type));
    if (buffer || weight->data || weight->buffer || live != 0 || calls != 2) {
        return fail("Meta weight allocation did not roll back");
    }
    buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), type));
    return buffer && live == 2 ? TEST_OK : fail("Meta weight allocation retry failed");
}

// a stale entry drops the split state cache, the tensors before it must then be resolved without deep recursion
static test_result test_meta_split_state_deep_chain(ggml_backend_t cpu) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(cpu), ggml_backend_get_device(cpu) };
    ggml_backend_dev_t meta_device = ggml_backend_meta_device(devices, 2, meta_mirrored, nullptr);
    constexpr int n_ops = 4000;
    ggml_context_ptr ctx(ggml_init({ (n_ops + 1) * ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * cur = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    for (int i = 0; i < n_ops; ++i) {
        cur = ggml_sqr(ctx.get(), cur);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(meta_device)));
    if (!buffer) {
        return fail("failed to allocate Meta tensors");
    }
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_set_name(cur, "stale");
    ggml_backend_meta_split_state split = {};
    if (!ggml_backend_meta_tensor_split_state(cur, &split, nullptr)) {
        return fail("not a Meta tensor");
    }
    return split.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED ? TEST_OK : fail("wrong split axis %d", (int) split.axis);
}

static test_result test_meta_many_external_views(ggml_backend_t gpu0, ggml_backend_t gpu1) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_ptr meta(ggml_backend_dev_init(ggml_backend_meta_device(devices, 2, meta_mirrored, nullptr), nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }
    constexpr int n_views = 600;
    ggml_context_ptr weights(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * weight = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), ggml_backend_get_default_buffer_type(meta.get())));
    if (!buffer) {
        return fail("failed to allocate Meta tensor");
    }
    const float data[] = { 1, 2, 3, 4 };
    ggml_backend_tensor_set(weight, data, 0, sizeof(data));
    ggml_context_ptr views(ggml_init({ n_views * ggml_tensor_overhead(), nullptr, true }));
    std::vector<ggml_tensor *> tensors;
    for (int i = 0; i < n_views; ++i) {
        ggml_tensor * view = ggml_view_1d(views.get(), weight, 1, (i % 4) * sizeof(float));
        if (ggml_backend_view_init(view) != GGML_STATUS_SUCCESS) {
            return fail("failed to initialize view %d", i);
        }
        tensors.push_back(view);
    }
    for (int i = 0; i < n_views; ++i) {
        float value = 0;
        ggml_backend_tensor_get(tensors[i], &value, 0, sizeof(value));
        if (value != data[i % 4]) {
            return fail("view %d returned %f", i, value);
        }
    }
    return TEST_OK;
}

static test_result test_meta_cached_graph_views(ggml_backend_t gpu0, ggml_backend_t gpu1, ggml_backend_t cpu) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_ptr meta(ggml_backend_dev_init(ggml_backend_meta_device(devices, 2, meta_topk_split, nullptr), nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    const std::vector<ggml_backend_t> backends = { meta.get(), cpu };
    const float data[] = { 1.0f, 2.0f, 3.0f, 4.0f };
    ggml_context_ptr weights(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * weight = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), ggml_backend_get_default_buffer_type(meta.get())));
    ggml_backend_tensor_set(weight, data, 0, sizeof(data));

    struct slot {
        ggml_context_ptr ctx;
        ggml_backend_sched_ptr sched;
        std::unique_ptr<ggml_backend_meta_graph_storage, decltype(&ggml_backend_meta_graph_storage_free)> storage{
            nullptr, ggml_backend_meta_graph_storage_free};
        ggml_cgraph * graph = nullptr;
        ggml_tensor * output = nullptr;
    } slots[3];

    constexpr size_t graph_size = 16;
    for (int step = 0; step < 9; ++step) {
        const int index = step % 3;
        auto & slot = slots[index];
        if (!slot.graph) {
            slot.ctx.reset(ggml_init({ graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }));
            slot.sched = create_test_scheduler(backends, graph_size, false);
            slot.storage.reset(ggml_backend_meta_graph_storage_new());
            slot.graph = ggml_new_graph_custom(slot.ctx.get(), graph_size, false);
            ggml_tensor * view = ggml_view_1d(slot.ctx.get(), weight, index + 1, sizeof(float));
            slot.output = ggml_scale(slot.ctx.get(), view, 2.0f);
            ggml_set_output(slot.output);
            ggml_build_forward_expand(slot.graph, slot.output);
            if (!ggml_backend_meta_sched_alloc_graph(slot.sched.get(), slot.graph, slot.storage.get())) {
                return fail("cannot allocate cached graph %d", index);
            }
        }
        if (ggml_backend_sched_graph_compute(slot.sched.get(), slot.graph) != GGML_STATUS_SUCCESS) {
            return fail("cannot compute cached graph %d", index);
        }
        float out[3];
        ggml_backend_tensor_get(slot.output, out, 0, ggml_nbytes(slot.output));
        for (int i = 0; i <= index; ++i) {
            if (out[i] != data[i + 1] * 2.0f) {
                return fail("wrong result after switching to cached graph %d", index);
            }
        }
    }
    return TEST_OK;
}

static ggml_backend_meta_split_state meta_async_upload_split(const ggml_tensor * tensor, void * user_data) {
    auto split = meta_topk_split(tensor, user_data);
    if (std::strstr(tensor->name, "repeated") != nullptr) {
        split.ne[0] /= 2;
        split.ne[1] /= 2;
        split.nr[0] = 2;
    }
    return split;
}

static test_result test_meta_async_upload(ggml_backend_t gpu0, ggml_backend_t gpu1) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_ptr meta(ggml_backend_dev_init(ggml_backend_meta_device(devices, 2, meta_async_upload_split, nullptr), nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    ggml_context_ptr ctx(ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * tensors[] = {
        ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4), "bias_idxs"),
        ggml_set_name(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 2, 4, 4), "bias_vals"),
        ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4), "bias_idxs_repeated"),
        ggml_set_name(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 2, 4, 4), "bias_vals_repeated"),
    };
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_get_default_buffer_type(meta.get())));
    if (!buffer) {
        return fail("cannot allocate Meta upload test tensors");
    }

    float input[32];
    float patch[16];
    for (int i = 0; i < 32; ++i) {
        input[i] = (float) i;
    }
    for (int i = 0; i < 16; ++i) {
        patch[i] = (float) (100 + i);
    }

    // Small CUDA uploads must release the host input before the scheduler reuses it.
    ggml_backend_buffer_ptr staging;
    if (ggml_backend_meta_device_all_cuda(ggml_backend_get_device(meta.get()))) {
        if (auto * host = ggml_backend_dev_host_buffer_type(devices[0])) {
            staging.reset(ggml_backend_buft_alloc_buffer(host, sizeof(input)));
        }
    }
    for (ggml_tensor * tensor : tensors) {
        if (staging) {
            void * src = ggml_backend_buffer_get_base(staging.get());
            std::memcpy(src, input, sizeof(input));
            ggml_backend_tensor_set_async(meta.get(), tensor, src, 0, sizeof(input));
            std::memcpy(src, patch, sizeof(patch));
            ggml_backend_tensor_set_async(meta.get(), tensor, src, 8 * sizeof(float), sizeof(patch));
            std::memset(src, 0, sizeof(input));
        } else {
            ggml_backend_tensor_set_async(meta.get(), tensor, input, 0, sizeof(input));
            ggml_backend_tensor_set_async(meta.get(), tensor, patch, 8 * sizeof(float), sizeof(patch));
        }
    }
    ggml_backend_synchronize(meta.get());
    for (ggml_tensor * tensor : tensors) {
        float output[32];
        ggml_backend_tensor_get(tensor, output, 0, sizeof(output));
        for (int i = 0; i < 32; ++i) {
            const float expected = i >= 8 && i < 24 ? patch[i - 8] : input[i];
            if (output[i] != expected) {
                return fail("wrong value at index %d in %s", i, tensor->name);
            }
        }
    }
    return TEST_OK;
}

static test_result test_meta_input_delta(ggml_backend_t gpu0, ggml_backend_t gpu1, ggml_backend_t cpu) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_ptr meta(ggml_backend_dev_init(ggml_backend_meta_device(devices, 2, meta_async_upload_split, nullptr), nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }
    constexpr size_t graph_size = 32;
    constexpr int n = 32;
    ggml_context_ptr ctx(ggml_init({ graph_size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }));
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    auto * bias = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    auto * out = ggml_add(ctx.get(), ggml_add(ctx.get(), input, bias), bias);
    ggml_backend_input_delta delta;
    ggml_set_input(input);
    ggml_set_output(input);
    input->flags |= GGML_TENSOR_FLAG_INPUT_DELTA;
    input->extra = &delta;
    ggml_set_input(bias);
    ggml_set_output(out);
    auto * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    ggml_build_forward_expand(graph, out);
    ggml_backend_sched_ptr sched = create_test_scheduler({ meta.get(), cpu }, graph_size, false);
    ggml_backend_sched_set_tensor_backend(sched.get(), input, cpu);
    ggml_backend_sched_set_tensor_backend(sched.get(), bias, cpu);
    ggml_backend_sched_set_tensor_backend(sched.get(), out->src[0], meta.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), out, meta.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) {
        return fail("cannot allocate input delta graph");
    }

    float values[n] = {};
    float bias_values[n];
    std::fill_n(bias_values, n, 1.0f);
    ggml_backend_tensor_set(input, values, 0, sizeof(values));
    ggml_backend_tensor_set(bias, bias_values, 0, sizeof(bias_values));
    delta.set(0, sizeof(values));
    auto change = [&](int i, float value) {
        values[i] = value;
        ggml_backend_tensor_set(input, &values[i], i*sizeof(float), sizeof(float));
        delta.set(i*sizeof(float), sizeof(float));
    };
    for (int step = 0; step < 4; ++step) {
        if (step == 2) {
            change(3, 2.0f);
        } else if (step == 3) {
            change(10, 4.0f);
            change(27, 8.0f);
        }
        if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) {
            return fail("input delta compute failed at step %d", step);
        }
        float actual[n];
        ggml_backend_tensor_get(out, actual, 0, sizeof(actual));
        for (int i = 0; i < n; ++i) {
            if (actual[i] != values[i] + 2.0f) {
                return fail("input delta mismatch at step %d index %d", step, i);
            }
        }
    }
    return TEST_OK;
}

static test_result test_meta_distributed_topk_and_split_state(
        ggml_backend_t gpu0, ggml_backend_t gpu1, ggml_backend_t cpu) {
    ggml_backend_dev_t devices[] = { ggml_backend_get_device(gpu0), ggml_backend_get_device(gpu1) };
    ggml_backend_dev_t meta_device = ggml_backend_meta_device(devices, 2, meta_topk_split, nullptr);
    ggml_backend_ptr meta(ggml_backend_dev_init(meta_device, nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    const std::vector<ggml_backend_t> backends = { meta.get(), cpu };
    constexpr int64_t n_embd  = 64;
    constexpr int64_t n_vocab = 1024;
    constexpr int64_t n_rows  = 3;
    const size_t graph_size = 64;

    ggml_backend_buffer_type_t meta_buft = ggml_backend_get_default_buffer_type(meta.get());
    ggml_init_params wparams = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(wparams));

    ggml_tensor * w_out     = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, n_embd, n_vocab);
    ggml_tensor * x         = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, n_embd, n_rows);
    ggml_tensor * bias_vals = ggml_new_tensor_3d(ctx_w.get(), GGML_TYPE_F32, 1, 2, n_rows);
    ggml_tensor * bias_idxs = ggml_new_tensor_1d(ctx_w.get(), GGML_TYPE_I32, 2);
    ggml_tensor * shard_off = ggml_new_tensor_1d(ctx_w.get(), GGML_TYPE_F32, 2);
    ggml_set_name(w_out,     "w_out");
    ggml_set_name(x,         "x");
    ggml_set_name(bias_vals, "bias_vals");
    ggml_set_name(bias_idxs, "bias_idxs");
    ggml_set_name(shard_off, "shard_off");
    ggml_set_input(x);
    ggml_set_input(bias_vals);
    ggml_set_input(bias_idxs);
    ggml_set_input(shard_off);

    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), meta_buft));

    ggml_backend_meta_split_state ss = {};
    size_t n_devs = 0;
    if (!ggml_backend_meta_tensor_split_state(w_out, &ss, &n_devs) ||
            n_devs != 2 || ss.axis != GGML_BACKEND_SPLIT_AXIS_1 ||
            ss.ne[0] != n_vocab / 2 || ss.ne[1] != n_vocab / 2) {
        return fail("unexpected w_out split state (axis=%d n_devs=%zu ne=%lld,%lld)",
                (int) ss.axis, n_devs, (long long) ss.ne[0], (long long) ss.ne[1]);
    }

    // Use exact binary floats (multiples of 0.125) so CPU and GPU matmul sums match bit-for-bit.
    std::vector<float> w_data((size_t) (n_embd * n_vocab), 0.0f);
    for (int64_t t = 0; t < n_vocab; ++t) {
        w_data[(size_t) t * n_embd + 0] = 0.125f * (float) ((t * 5 + 1) % 31);
        w_data[(size_t) t * n_embd + 1] = 0.125f * (float) (((t / 7) * 3) % 29);
        w_data[(size_t) t * n_embd + 2] = 0.125f * (float) (((n_vocab - t) * 11) % 23);
    }
    // Force highest pre-bias scores on biased tokens (10 in shard 0, 900 in shard 1).
    w_data[10  * n_embd + 0] = 64.0f;
    w_data[900 * n_embd + 1] = 64.0f;
    // Plant high scores across both shards for different rows.
    const int64_t hot_shard0[6] = { 17, 123, 255, 301, 412, 509 };
    const int64_t hot_shard1[6] = { 515, 620, 744, 811, 933, 1019 };
    for (int i = 0; i < 6; ++i) {
        w_data[(size_t) hot_shard0[i] * n_embd + (i % 3)] = 10.0f + 0.5f * (float) i;
        w_data[(size_t) hot_shard1[i] * n_embd + ((i + 1) % 3)] = 10.25f + 0.5f * (float) i;
    }
    ggml_backend_tensor_set(w_out, w_data.data(), 0, ggml_nbytes(w_out));

    std::vector<float> bvals_data(2 * n_rows, -INFINITY);
    ggml_backend_tensor_set(bias_vals, bvals_data.data(), 0, ggml_nbytes(bias_vals));
    const int32_t bidxs_data[2] = { 10, (int32_t) (900 - n_vocab / 2) };
    ggml_backend_tensor_set(bias_idxs, bidxs_data, 0, ggml_nbytes(bias_idxs));
    const float soff_data[2] = { 0.0f, (float) (n_vocab / 2) };
    ggml_backend_tensor_set(shard_off, soff_data, 0, ggml_nbytes(shard_off));

    auto run_case = [&](int k) -> test_result {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, false);
        for (int step = 0; step < 4; ++step) {
            ggml_init_params gparams = { graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
            ggml_context_ptr ctx_g(ggml_init(gparams));
            ggml_cgraph * gf = ggml_new_graph_custom(ctx_g.get(), graph_size, false);

            ggml_tensor * logits = ggml_mul_mat(ctx_g.get(), w_out, x);
            ggml_tensor * logits_3d = ggml_reshape_3d(ctx_g.get(), logits, 1, n_vocab, n_rows);
            ggml_tensor * bias_buf  = ggml_fill(ctx_g.get(), logits_3d, 0.0f);
            bias_buf = ggml_set_rows(ctx_g.get(), bias_buf, bias_vals, bias_idxs);
            ggml_tensor * biased    = ggml_reshape_2d(ctx_g.get(), ggml_add(ctx_g.get(), logits_3d, bias_buf), n_vocab, n_rows);

            ggml_tensor * local_idx = ggml_top_k(ctx_g.get(), biased, 2 * k);
            ggml_tensor * local_val = ggml_reshape_2d(ctx_g.get(),
                    ggml_get_rows(ctx_g.get(), ggml_reshape_3d(ctx_g.get(), biased, 1, n_vocab, n_rows), local_idx),
                    2 * k, n_rows);
            ggml_tensor * local_gid = ggml_add(ctx_g.get(), ggml_cast(ctx_g.get(), local_idx, GGML_TYPE_F32), shard_off);
            ggml_tensor * packed    = ggml_concat(ctx_g.get(), local_val, local_gid, 2);
            ggml_tensor * gathered  = ggml_backend_meta_allgather_axis0(ctx_g.get(), packed);

            ggml_tensor * merged_val = ggml_reshape_2d(ctx_g.get(),
                    ggml_view_2d(ctx_g.get(), gathered, 2 * k, n_rows, gathered->nb[1], 0), 2 * k, n_rows);
            ggml_tensor * merged_gid = ggml_cast(ctx_g.get(),
                    ggml_reshape_2d(ctx_g.get(),
                            ggml_view_2d(ctx_g.get(), gathered, 2 * k, n_rows, gathered->nb[1], gathered->nb[2]),
                            2 * k, n_rows),
                    GGML_TYPE_I32);

            ggml_tensor * sel_k    = ggml_top_k(ctx_g.get(), merged_val, k);
            ggml_tensor * out_vals = ggml_reshape_2d(ctx_g.get(),
                    ggml_get_rows(ctx_g.get(), ggml_reshape_3d(ctx_g.get(), merged_val, 1, 2 * k, n_rows), sel_k),
                    k, n_rows);
            ggml_tensor * out_ids  = ggml_reshape_2d(ctx_g.get(),
                    ggml_get_rows(ctx_g.get(), ggml_reshape_3d(ctx_g.get(), merged_gid, 1, 2 * k, n_rows), sel_k),
                    k, n_rows);
            ggml_tensor * arg      = ggml_argmax(ctx_g.get(), merged_val);
            ggml_tensor * arg_id   = ggml_reshape_1d(ctx_g.get(),
                    ggml_get_rows(ctx_g.get(), ggml_reshape_3d(ctx_g.get(), merged_gid, 1, 2 * k, n_rows), ggml_reshape_2d(ctx_g.get(), arg, 1, n_rows)),
                    n_rows);

            ggml_set_output(out_vals);
            ggml_set_output(out_ids);
            ggml_set_output(arg_id);
            ggml_build_forward_expand(gf, out_vals);
            ggml_build_forward_expand(gf, out_ids);
            ggml_build_forward_expand(gf, arg_id);

            ggml_backend_sched_reset(sched.get());
            if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                return fail("sched alloc failed for k=%d step=%d", k, step);
            }

            if (step == 0) {
                ggml_backend_meta_split_state lss = {};
                size_t lnd = 0;
                if (!ggml_backend_meta_tensor_split_state(logits, &lss, &lnd) ||
                        lnd != 2 || lss.axis != GGML_BACKEND_SPLIT_AXIS_0 ||
                        lss.ne[0] != n_vocab / 2 || lss.ne[1] != n_vocab / 2) {
                    return fail("unexpected logits split state (axis=%d n_devs=%zu ne=%lld,%lld)",
                            (int) lss.axis, lnd, (long long) lss.ne[0], (long long) lss.ne[1]);
                }
            }

            std::vector<float> x_data((size_t) (n_embd * n_rows), 0.0f);
            for (int64_t r = 0; r < n_rows; ++r) {
                x_data[(size_t) r * n_embd + 0] = 0.5f * (float) ((r + step) % 3 + 1);
                x_data[(size_t) r * n_embd + 1] = 0.5f * (float) ((r + step + 1) % 3 + 1);
                x_data[(size_t) r * n_embd + 2] = 0.5f * (float) ((r + step + 2) % 3 + 1);
            }
            ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));

            if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
                return fail("graph compute failed for k=%d step=%d", k, step);
            }

            std::vector<float>   got_vals((size_t) (k * n_rows));
            std::vector<int32_t> got_ids((size_t) (k * n_rows));
            std::vector<int32_t> got_arg((size_t) n_rows);
            ggml_backend_tensor_get(out_vals, got_vals.data(), 0, ggml_nbytes(out_vals));
            ggml_backend_tensor_get(out_ids,  got_ids.data(),  0, ggml_nbytes(out_ids));
            ggml_backend_tensor_get(arg_id,   got_arg.data(),  0, ggml_nbytes(arg_id));

            for (int64_t r = 0; r < n_rows; ++r) {
                std::vector<std::pair<float, int32_t>> ref;
                ref.reserve(n_vocab);
                for (int64_t t = 0; t < n_vocab; ++t) {
                    float s = 0.0f;
                    for (int64_t d = 0; d < n_embd; ++d) {
                        s += w_data[(size_t) t * n_embd + d] * x_data[(size_t) r * n_embd + d];
                    }
                    if (t == 10 || t == 900) {
                        s = -INFINITY;
                    }
                    ref.push_back({ s, (int32_t) t });
                }
                std::sort(ref.begin(), ref.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) {
                        return a.first > b.first;
                    }
                    return a.second < b.second;
                });

                if (got_arg[r] != ref[0].second && got_vals[(size_t) r * k] != ref[0].first) {
                    return fail("argmax mismatch k=%d step=%d row=%d: got %d expected %d",
                            k, step, (int) r, got_arg[r], ref[0].second);
                }

                // Verify top-k set matches reference scores bit-exactly and honors biased exclusions.
                std::vector<std::pair<float, int32_t>> got_row;
                for (int m = 0; m < k; ++m) {
                    const int32_t id = got_ids[(size_t) r * k + m];
                    if (id == 10 || id == 900 || id < 0 || id >= n_vocab) {
                        return fail("invalid or biased token id=%d at k=%d step=%d row=%d", id, k, step, (int) r);
                    }
                    float expected_score = 0.0f;
                    for (int64_t d = 0; d < n_embd; ++d) {
                        expected_score += w_data[(size_t) id * n_embd + d] * x_data[(size_t) r * n_embd + d];
                    }
                    if (got_vals[(size_t) r * k + m] != expected_score) {
                        return fail("score mismatch k=%d step=%d row=%d id=%d: got=%g expected=%g",
                                k, step, (int) r, id, got_vals[(size_t) r * k + m], expected_score);
                    }
                    got_row.push_back({ got_vals[(size_t) r * k + m], id });
                }
                std::sort(got_row.begin(), got_row.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) {
                        return a.first > b.first;
                    }
                    return a.second < b.second;
                });
                for (int m = 0; m < k; ++m) {
                    if (got_row[m].first != ref[m].first) {
                        return fail("topk value rank mismatch k=%d step=%d row=%d m=%d: got=%g expected=%g",
                                k, step, (int) r, m, got_row[m].first, ref[m].first);
                    }
                }
            }
        }
        return TEST_OK;
    };

    if (test_result tr = run_case(8); tr != TEST_OK) {
        return tr;
    }
    return run_case(1);
}

static ggml_backend_meta_split_state meta_mirrored_output_split(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state split = {};
    split.nr[0] = 1;
    split.n_segments = 1;
    if (std::strcmp(t->name, "w_split") == 0) {
        split.axis = GGML_BACKEND_SPLIT_AXIS_0;
        split.ne[0] = t->ne[0] / 2;
        split.ne[1] = t->ne[0] / 2;
        return split;
    }
    split.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return split;
}

static test_result test_meta_mirrored_output(ggml_backend_t b0, ggml_backend_t b1, ggml_backend_t cpu) {
    ggml_backend_dev_t devices[2] = { ggml_backend_get_device(b0), ggml_backend_get_device(b1) };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devices, 2, meta_mirrored_output_split, nullptr);
    ggml_backend_ptr meta(ggml_backend_dev_init(meta_dev, nullptr));
    if (!meta) {
        return skip("meta backend unavailable");
    }

    std::vector<ggml_backend_t> backends = { meta.get(), cpu };
    constexpr size_t graph_size = 64;
    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, false);

    constexpr int64_t n_cols = 272;
    constexpr int64_t n_rows = 16;
    ggml_backend_buffer_type_t meta_buft = ggml_backend_get_default_buffer_type(meta.get());
    ggml_context_ptr ctx_w(ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * w_split = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, n_cols, n_rows);
    ggml_tensor * inp     = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_F32, n_cols, n_rows);
    ggml_set_name(w_split, "w_split");
    ggml_set_name(inp,     "inp");
    ggml_set_input(inp);
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), meta_buft));
    if (!buf_w) {
        return fail("failed to allocate weights on meta backend");
    }

    std::vector<float> inp_data((size_t) (n_cols * n_rows), 0.0f);
    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = inp_data.data() + r * n_cols;
        for (int j = 0; j < 16; ++j) {
            row[j] = float(r * 100 + j);
        }
        for (int pred = 0; pred < 16; ++pred) {
            const int best = (pred + (int) r + 3) % 16;
            row[16 + pred * 16 + best] = 10.0f;
        }
    }
    ggml_backend_tensor_set(w_split, inp_data.data(), 0, ggml_nbytes(w_split));
    ggml_backend_tensor_set(inp,     inp_data.data(), 0, ggml_nbytes(inp));

    const ggml_tensor * local = nullptr;
    if (ggml_backend_meta_mirrored_output(b0, inp, &local) != nullptr ||
            ggml_backend_meta_mirrored_output(meta.get(), inp, nullptr) != nullptr ||
            ggml_backend_meta_mirrored_output(meta.get(), w_split, &local) != nullptr) {
        return fail("invalid or non-mirrored tensor unwrapped unexpectedly");
    }

    ggml_context_ptr ctx_g(ggml_init({ graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_g.get(), graph_size, false);
    ggml_tensor * scaled = ggml_scale(ctx_g.get(), inp, 1.0f);
    ggml_set_output(scaled);
    ggml_build_forward_expand(gf, scaled);

    ggml_backend_sched_reset(sched.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        return fail("failed to allocate mirrored output graph");
    }
    if (ggml_backend_sched_graph_compute_async(sched.get(), gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_synchronize(sched.get());
        return fail("failed to compute mirrored output graph");
    }

    ggml_backend_t local_backend = ggml_backend_meta_mirrored_output(meta.get(), scaled, &local);
    if (!local_backend || !local || !ggml_are_same_shape(local, scaled) || local->type != scaled->type ||
            ggml_backend_get_device(local_backend) != ggml_backend_get_device(b0)) {
        ggml_backend_sched_synchronize(sched.get());
        return fail("failed to unwrap mirrored output tensor");
    }

    using select_fn = bool (*)(ggml_backend_t, const ggml_tensor *, int32_t *, int32_t);
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(local_backend));
    auto greedy   = reg ? reinterpret_cast<select_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dflash_greedy"))   : nullptr;
    auto adaptive = reg ? reinterpret_cast<select_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dflash_adaptive")) : nullptr;

    int32_t pred = 0;
    int32_t expected[15] = {};
    for (int step = 0; step < 15; ++step) {
        const int best = (pred + (step + 1) + 3) % 16;
        expected[step] = (step + 1) * 100 + best;
        pred = best;
    }

    if (greedy && adaptive) {
        int32_t ids_greedy[16] = {};
        int32_t ids_adapt[16]  = {};
        if (!greedy(local_backend, local, ids_greedy, 15) || !adaptive(local_backend, local, ids_adapt, 15)) {
            ggml_backend_sched_synchronize(sched.get());
            return fail("dflash cuda selector failed on unwrapped mirrored output");
        }
        ggml_backend_sched_synchronize(sched.get());
        if (ids_adapt[15] != 15) {
            return fail("adaptive selector returned unexpected width %d", ids_adapt[15]);
        }
        for (int i = 0; i < 15; ++i) {
            if (ids_greedy[i] != expected[i] || ids_adapt[i] != expected[i]) {
                return fail("selector mismatch at step %d: greedy=%d adapt=%d expected=%d",
                        i, ids_greedy[i], ids_adapt[i], expected[i]);
            }
        }
    } else {
        std::vector<float> got((size_t) (n_cols * n_rows), 0.0f);
        ggml_backend_tensor_get_async(local_backend, local, got.data(), 0, ggml_nbytes(local));
        ggml_backend_sched_synchronize(sched.get());
        if (std::memcmp(got.data(), inp_data.data(), ggml_nbytes(local)) != 0) {
            return fail("unwrapped mirrored output contents mismatch");
        }
    }

    return TEST_OK;
}

static bool initialize_backends(std::vector<ggml_backend_ptr> & backends) {

    // cf. GGML_SCHED_MAX_BACKENDS
    const size_t max_backends = 16;

    for (size_t i = 0; i < ggml_backend_dev_count() && backends.size() + 1 < max_backends; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        log_maybe("device %2zu: %-10s %-5s (%s)\n", i, ggml_backend_dev_name(dev),
                dev_type_name(ggml_backend_dev_type(dev)), ggml_backend_dev_description(dev));

        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        // Exclude ACCEL devices as they run in tandem with the CPU backend and only implement matmul, the tests here require ADD
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            printf("failed to initialize %s, skipping it\n", ggml_backend_dev_name(dev));
            continue;
        }

        backends.emplace_back(backend);
    }

    if (backends.empty()) {
        printf("no non-CPU backend found, skipping\n");
        return false;
    }

    // ggml_backend_sched_new requires the CPU backend to be the last one
    backends.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(backends.back() != nullptr);

    for (const ggml_backend_ptr & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());

        log_maybe("backend: %-10s host_buft = %d (%s)\n", ggml_backend_name(backend.get()),
                ggml_backend_dev_host_buffer_type(dev) != nullptr, ggml_backend_dev_description(dev));
    }
    log_maybe("\n");
    return true;
}


int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            print_log = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [-v|--verbose]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            fprintf(stderr, "Usage: %s [-v|--verbose]\n", argv[0]);
            return 1;
        }
    }

    ggml_backend_load_all();

    std::vector<ggml_backend_ptr> backends;

    // nothing to test with synchronous CPU backend only
    if (!initialize_backends(backends)) {
        return 0;
    }

    // the tests only borrow the backends, the ownership stays with this vector
    std::vector<ggml_backend_t> backend_ptrs;
    for (const ggml_backend_ptr & backend : backends) {
        backend_ptrs.push_back(backend.get());
    }

    ggml_backend_t cpu = backend_ptrs.back();
    const size_t n_non_cpu_backends = backend_ptrs.size() - 1;

    case_begin("test_meta_failed_reserve");
    case_end(test_meta_failed_reserve());
    case_begin("test_meta_split_state_deep_chain");
    case_end(test_meta_split_state_deep_chain(cpu));

    // Test cases for single backends against CPU backend
    for (size_t b_id = 0; b_id < n_non_cpu_backends; b_id++) {
        ggml_backend_t backend      = backend_ptrs[b_id];
        const char *   name_backend = ggml_backend_name(backend);

        for (bool use_device_host_buft : { false, true }) {
            // without a host buffer type this case is a duplicate of the pageable one
            if (use_device_host_buft && ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) == nullptr) {
                continue;
            }

            log_maybe("=== Backend: %s, CPU sched buft: %s ===\n\n", name_backend, use_device_host_buft ? "device_host" : "pageable");

            case_begin("test_inplace_placement %-8s", name_backend);
            case_end(test_inplace_placement(backend, cpu, use_device_host_buft));

            case_begin("test_mul_mat_shared_src1              %-8s", name_backend);
            case_end(test_mul_mat_shared_src1(backend, cpu, use_device_host_buft));

            for (int32_t sleep_us : {50, 60, 70, 80,  400, 500, 600, 700, 1000, 10000}) {
                for (int tensor_len : { 2, 2048, 4096, 8192, 1600}) {
                    case_begin("test_inputless_splits_scheduling      %-8s sleep_us = %6d, tensor_len = %4d", name_backend, sleep_us, tensor_len);
                    case_end(test_inputless_splits_scheduling(backend, cpu, tensor_len, sleep_us, use_device_host_buft));
                }
            }

            if (!use_device_host_buft) {
                for (int tensor_len : { 2, 4096 }) {
                    case_begin("test_host_weight_read_by_several_splits %-8s tensor_len = %4d", name_backend, tensor_len);
                    case_end(test_host_weight_read_by_several_splits(backend, cpu, tensor_len));
                }
            }

            for (bool parallel : { false, true }) {
                for (int32_t sleep_us : { 1000, 10000 }) {
                    for (int tensor_len : { 2, 4096 }) {
                        case_begin("test_user_input_overwrite_after_async %-8s parallel = %d, sleep_us = %5d, tensor_len = %4d",
                                name_backend, parallel, sleep_us, tensor_len);
                        case_end(test_user_input_overwrite_after_async(backend, cpu, tensor_len, sleep_us, parallel, use_device_host_buft));
                    }
                }
            }

            log_maybe("\n");
        }
    }

    if (backend_ptrs.size() >= 3) {
        for (bool roundtrip : { false, true }) {
            for (int receiver : { 0, 1 }) {
                for (bool parallel : { false, true }) {
                    case_begin("test_meta_copy mirrored = 1, receiver = %d, parallel = %d, roundtrip = %d", receiver, parallel, roundtrip);
                    case_end(test_meta_copy(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), true, 0, receiver, parallel, roundtrip));
                    for (int owner : { 0, 1 }) {
                        case_begin("test_meta_copy owner = %d, receiver = %d, parallel = %d, roundtrip = %d", owner, receiver, parallel, roundtrip);
                        case_end(test_meta_copy(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), false, owner, receiver, parallel, roundtrip));
                    }
                }
            }
        }
        for (bool mirrored : { false, true }) {
            for (int receiver : { 0, 1 }) {
                for (int owner : { 0, 1 }) {
                    case_begin("test_meta_async_copy mirrored = %d, owner = %d, receiver = %d", mirrored, owner, receiver);
                    case_end(test_meta_copy(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), mirrored, owner, receiver, false, true, true));
                }
            }
        }
        for (int n_layers : { 1, 4, 20 }) {
            case_begin("test_meta_allreduce_replay       n_layers = %d", n_layers);
            case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), n_layers));
        }
        case_begin("test_meta_allreduce_clear_graphs_replay");
        case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), 3, meta_post::none, 8, 2, true));
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_ptrs[0]));
        auto set_peer_slots = reinterpret_cast<void (*)(bool)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_ar_peer_slots"));
        if (set_peer_slots) {
            set_peer_slots(true);
            case_begin("test_meta_allreduce_peer_slots_replay");
            case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), 3, meta_post::none, 128, 128));
            case_begin("test_meta_allreduce_peer_slots_replay_208k");
            case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), 3, meta_post::none, 256, 416));
            case_begin("test_meta_allreduce_peer_slots_208k_shared_input_recapture");
            case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), 5, meta_post::none, 256, 416, true, true));
            set_peer_slots(false);
        }
        case_begin("test_meta_allreduce_shape_switch");
        case_end(test_meta_allreduce_shape_switch(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back()));
        case_begin("test_meta_allreduce_residual_replay");
        case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), 3, meta_post::add));
        case_begin("test_meta_allreduce_hc_replay");
        case_end(test_meta_allreduce_replay(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back(), 1, meta_post::hc));
        case_begin("test_meta_many_external_views");
        case_end(test_meta_many_external_views(backend_ptrs[0], backend_ptrs[1]));
        case_begin("test_meta_cached_graph_views");
        case_end(test_meta_cached_graph_views(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back()));
        case_begin("test_meta_async_upload");
        case_end(test_meta_async_upload(backend_ptrs[0], backend_ptrs[1]));
        case_begin("test_meta_input_delta");
        case_end(test_meta_input_delta(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back()));
        case_begin("test_meta_distributed_topk_and_split_state");
        case_end(test_meta_distributed_topk_and_split_state(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back()));
        case_begin("test_meta_mirrored_output");
        case_end(test_meta_mirrored_output(backend_ptrs[0], backend_ptrs[1], backend_ptrs.back()));
    }

    // Test cases for all present backend subsets
    for (bool use_device_host_buft : { false, true }) {
        // create_test_scheduler takes the host buffer type from the first backend
        if (use_device_host_buft && ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend_ptrs[0])) == nullptr) {
            continue;
        }

        log_maybe("=== all backends, CPU sched buft: %s ===\n\n", use_device_host_buft ? "device_host" : "pageable");

        for (int n_lanes : { 8, 16 }) {
            for (int n_rounds : { 5, 13, 64 }) {
                for (int tensor_len : { 2, 4096 }) {
                    case_begin("stress_test_dag        n_lanes = %2d, n_rounds = %2d, tensor_len = %4d", n_lanes, n_rounds, tensor_len);
                    case_end(stress_test_dag(backend_ptrs, n_lanes, n_rounds, tensor_len, use_device_host_buft));
                }
            }
        }

        log_maybe("\n");

        for (int tensor_len : { 2, 4096 }) {
            for (int32_t sleep_us : { 0, 80 }) {
                case_begin("test_chain_all_backends sleep_us = %4d, tensor_len = %4d", sleep_us, tensor_len);
                case_end(test_chain_all_backends(backend_ptrs, tensor_len, sleep_us, use_device_host_buft));
            }
        }

        log_maybe("\n");

        for (int n_laps : { 1, 4, 64 }) {
            for (int tensor_len : { 2, 4096 }) {
                case_begin("stress_test_linked_list n_laps = %3d, tensor_len = %4d", n_laps, tensor_len);
                case_end(stress_test_linked_list(backend_ptrs, n_laps, tensor_len, use_device_host_buft));
            }
        }

        log_maybe("\n");

        // every ordered pair of backends is the sender and the receiver of a copy
        for (size_t backend_a = 0; backend_a < backend_ptrs.size(); backend_a++) {
            for (size_t backend_b = 0; backend_b < backend_ptrs.size(); backend_b++) {
                if (backend_a == backend_b) {
                    continue;
                }

                const char * name_a = ggml_backend_name(backend_ptrs[backend_a]);
                const char * name_b = ggml_backend_name(backend_ptrs[backend_b]);

                for (bool inputs_on_sender : { false, true }) {
                    for (bool parallel : { false, true }) {
                        for (int tensor_len : { 1, 4096 }) {
                            case_begin("test_pair_user_inputs     %-8s -> %-8s inputs on %-8s parallel = %d, tensor_len = %4d",
                                    name_a, name_b, inputs_on_sender ? "sender" : "receiver", parallel, tensor_len);
                            case_end(test_pair_user_inputs(backend_ptrs, (int) backend_a, (int) backend_b, tensor_len,
                                    /*n_inputs =*/ 4, inputs_on_sender, parallel, use_device_host_buft));
                        }
                    }
                }

                for (int tensor_len : { 1, 4096 }) {
                    for (int32_t sleep_us : { 0, 80 }) {
                        case_begin("test_y_shaped        %-8s -> %-8s sleep_us = %4d, tensor_len = %4d", name_a, name_b, sleep_us, tensor_len);
                        case_end(test_y_shaped_graph(backend_ptrs, (int) backend_a, (int) backend_b, tensor_len, sleep_us, use_device_host_buft));
                    }
                }
            }
        }

        log_maybe("\n");
    }

    if (print_log || n_ok + n_skip != n_test) {
        printf("%d/%d tests passed", n_ok, n_test);
        if (n_skip > 0) {
            printf(", %d skipped", n_skip);
        }
        printf("\n");
    }

    return n_ok + n_skip == n_test ? 0 : 1;
}
