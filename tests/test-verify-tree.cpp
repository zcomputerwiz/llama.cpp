// Verifies a draft tree in one batch and compares the logits of each node with a plain decode of the path to that node.
// Needs a model with draft tree support (muse-glimmer), for example:
//   test-verify-tree -m muse.gguf -ngl 999 -sm tensor -c 40960 -ub 2048

#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr int N = 16;
static constexpr int32_t parents[N] = { -1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 8, 8, 9, 12 };
static constexpr int32_t chain  [N] = { -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };

enum verify_mode { VERIFY_SYNC, VERIFY_ASYNC };

struct tree_test {
    llama_context * ctx;
    int32_t         n_vocab;
    llama_tokens    vocab_ids; // tokens for the prompt and the nodes
    int32_t         depths[N] = {};
    llama_token     tokens[N] = {};

    using logits_t = std::vector<float>;

    void fail(const char * msg) const {
        fprintf(stderr, "%s\n", msg);
        exit(1);
    }

    void rewind(llama_pos pos) const {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1)) {
            fail("failed to remove cells");
        }
    }

    logits_t row(int i) const {
        const float * p = llama_get_logits_ith(ctx, i);
        if (p == nullptr) {
            fail("no logits");
        }
        return { p, p + n_vocab };
    }

    // tokens from the root to node i
    std::vector<int> path(int i) const {
        std::vector<int> res;
        for (; i >= 0; i = parents[i]) {
            res.insert(res.begin(), i);
        }
        return res;
    }

    void decode_prompt(int32_t n) const {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int32_t n_batch = llama_n_batch(ctx);
        for (int32_t i = 0; i < n; i += n_batch) {
            common_batch batch(ctx);
            const int32_t n_cur = std::min(n_batch, n - i);
            for (int32_t j = i; j < i + n_cur; ++j) {
                batch.add(vocab_ids[j % vocab_ids.size()], j, 0, j == n - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                fail("failed to decode the prompt");
            }
        }
    }

    // logits of all tokens of a plain decode at pos0
    std::vector<logits_t> decode_chain(const llama_tokens & toks, llama_pos pos0) const {
        common_batch batch(ctx);
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.add(toks[i], pos0 + i, 0, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fail("failed to decode a path");
        }
        std::vector<logits_t> res;
        for (size_t i = 0; i < toks.size(); ++i) {
            res.push_back(row(i));
        }
        return res;
    }

    std::vector<logits_t> decode_tree(verify_mode mode, llama_pos pos0, bool & overlapped) const {
        llama_pos pos[N];
        for (int i = 0; i < N; ++i) {
            pos[i] = pos0 + depths[i];
        }
        overlapped = false;
        int32_t rc = 0;
        if (mode == VERIFY_ASYNC) {
            // the tree is not known yet when the graph is prepared
            common_batch batch(ctx);
            for (int i = 0; i < N; ++i) {
                batch.add(i == 0 ? tokens[0] : 0, pos0 + i, 0, true);
            }
            llama_set_verify_tree(ctx, chain, N);
            overlapped = llama_decode_prepare(ctx, batch.get());
            if (overlapped) {
                rc = llama_decode_launch_tree(ctx, tokens, pos, parents, N);
            }
        }
        if (!overlapped) {
            common_batch batch(ctx);
            for (int i = 0; i < N; ++i) {
                batch.add(tokens[i], pos[i], 0, true);
            }
            llama_set_verify_tree(ctx, parents, N);
            rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        if (rc != 0) {
            fail("failed to decode the tree");
        }
        llama_synchronize(ctx);
        std::vector<logits_t> res;
        for (int i = 0; i < N; ++i) {
            res.push_back(row(i));
        }
        return res;
    }

    static double nmse(const logits_t & a, const logits_t & b) {
        double mean = 0.0;
        for (float v : a) {
            mean += v;
        }
        mean /= a.size();
        double err = 0.0;
        double var = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            err += (a[i] - b[i])*(a[i] - b[i]);
            var += (a[i] - mean)*(a[i] - mean);
        }
        return err/var;
    }

    bool run(int32_t n_prompt) {
        for (int i = 0; i < N; ++i) {
            depths[i] = i == 0 ? 0 : depths[parents[i]] + 1;
            tokens[i] = vocab_ids[(size_t) (n_prompt + 37*i + 11) % vocab_ids.size()];
        }
        decode_prompt(n_prompt);

        std::vector<logits_t> expected(N);
        for (int i = 0; i < N; ++i) {
            if (!expected[i].empty() || std::find(parents, parents + N, i) != parents + N) {
                continue; // only leaves, a path has the logits of all its nodes
            }
            const auto nodes = path(i);
            llama_tokens toks;
            for (int n : nodes) {
                toks.push_back(tokens[n]);
            }
            auto res = decode_chain(toks, n_prompt);
            for (size_t k = 0; k < nodes.size(); ++k) {
                expected[nodes[k]] = std::move(res[k]);
            }
            rewind(n_prompt);
        }

        // the next token after the accepted path 0 1 4 8 12 15
        const auto accepted = path(N - 1);
        const llama_token next = vocab_ids[5];
        llama_tokens toks;
        for (int n : accepted) {
            toks.push_back(tokens[n]);
        }
        toks.push_back(next);
        const auto expected_next = decode_chain(toks, n_prompt).back();
        rewind(n_prompt);

        bool ok = true;
        for (const auto mode : { VERIFY_SYNC, VERIFY_ASYNC }) {
            bool overlapped;
            const auto res = decode_tree(mode, n_prompt, overlapped);
            double worst = 0.0;
            int n_top = 0;
            for (int i = 0; i < N; ++i) {
                worst = std::max(worst, nmse(expected[i], res[i]));
                n_top += std::max_element(expected[i].begin(), expected[i].end()) - expected[i].begin() ==
                         std::max_element(res[i].begin(), res[i].end()) - res[i].begin();
            }
            uint32_t mask = 0;
            for (int n : accepted) {
                mask |= 1u << n;
            }
            llama_commit_verify_tree(ctx, 0, mask);
            const auto res_next = decode_chain({ next }, n_prompt + (llama_pos) accepted.size()).back();
            const double err_next = nmse(expected_next, res_next);
            rewind(n_prompt);

            const bool pass = worst < 0.01 && err_next < 0.01;
            printf("prompt %6d %s: worst node nmse %.2e, same top token %2d/%d, after commit %.2e: %s\n", n_prompt,
                    mode == VERIFY_SYNC ? "sync      " : overlapped ? "overlapped" : "fallback  ",
                    worst, n_top, N, err_next, pass ? "OK" : "FAIL");
            fflush(stdout);
            ok &= pass;
        }
        return ok;
    }
};

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    const auto set_default_env = [](const char * key, const char * value) {
        if (std::getenv(key) == nullptr) {
#ifdef _WIN32
            _putenv_s(key, value);
#else
            setenv(key, value, 1);
#endif
        }
    };
    set_default_env("LLAMA_MUSE_DRAFT_TREE",  "1");
    set_default_env("LLAMA_MUSE_CAUSAL_MASK", "1");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.warmup = false;
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx   = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "failed to load the model\n");
        return 1;
    }
    char arch[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    if (std::strcmp(arch, "muse-glimmer") != 0) {
        printf("skipped: no draft tree support for %s\n", arch);
        return 0;
    }

    tree_test test = { ctx, llama_vocab_n_tokens(llama_model_get_vocab(model)), {} };
    std::string text;
    for (int i = 0; i < 200; ++i) {
        text += "Item " + std::to_string(i*7919 % 1000) + " was moved from shelf " + std::to_string(i*31 % 97) + " to a blue box near the old window. ";
    }
    test.vocab_ids = common_tokenize(ctx, text, true);

    bool ok = true;
    for (int32_t n_prompt : { 40, 600, 3000, 9000, 34000, 116000 }) {
        if (n_prompt + 64 <= (int32_t) llama_n_ctx_seq(ctx)) {
            ok &= test.run(n_prompt);
        }
    }
    printf("%s\n", ok ? "all tests passed" : "FAILED");
    return ok ? 0 : 1;
}
