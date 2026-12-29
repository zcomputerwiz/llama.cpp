#include "arg.h"
#include "common.h"
#include "download.h"
#include "llama.h"
#include "speculative.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

static void test_config_and_data_dirs() {
    namespace fs = std::filesystem;

    struct env_guard {
        std::string name;
        std::string prev;
        env_guard(const std::string & n) : name(n), prev(common_get_env(n)) {}
        ~env_guard() { common_set_env(name, prev); }
    };

    std::random_device rd;
    const fs::path root = fs::temp_directory_path() / ("llama-test-dirs-" + std::to_string(rd()));
    fs::create_directories(root);
    struct dir_guard {
        fs::path path;
        ~dir_guard() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};

    env_guard g_xdg("XDG_CONFIG_HOME");
    env_guard g_appdata("APPDATA");
    env_guard g_llama_home("LLAMA_HOME");

    const fs::path cfg_root = root / "cfg";
    common_set_env("XDG_CONFIG_HOME", cfg_root.string());
    common_set_env("APPDATA",         cfg_root.string());

    // getters are pure and do not create directories or move files
    const fs::path legacy_dir = fs_get_legacy_config_directory();
    const fs::path new_dir    = fs_get_config_directory();
    assert(legacy_dir == cfg_root / "llama.cpp");
    assert(new_dir    == cfg_root / "llama");
    assert(!fs::exists(new_dir));

    // LLAMA_HOME overrides the data directory
    const fs::path custom_home = root / "custom-home";
    common_set_env("LLAMA_HOME", custom_home.string());
    assert(fs_get_data_directory() == custom_home);
    common_set_env("LLAMA_HOME", "");

    auto parse_only_config = []() {
        common_params p;
        std::vector<std::string> argv_s = {"binary_name", "-m", "model_file.gguf"};
        std::vector<char *> argv;
        for (auto & s : argv_s) {
            argv.push_back(s.data());
        }
        assert(common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_COMMON));
        return p;
    };

    // legacy config.ini is moved to the new directory on first parse and applied
    fs::create_directories(legacy_dir);
    {
        std::ofstream f(legacy_dir / "config.ini");
        f << "threads = 77\n";
    }
    assert(fs_get_config_directory() == new_dir);
    assert(fs::exists(legacy_dir / "config.ini")); // getter alone did not move it
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 77);
        assert(!fs::exists(legacy_dir / "config.ini"));
        assert(fs::exists(new_dir / "config.ini"));
    }

    // when both exist, the new config.ini is kept and wins
    {
        std::ofstream f(legacy_dir / "config.ini");
        f << "threads = 55\n";
    }
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 77);
        assert(fs::exists(legacy_dir / "config.ini"));
    }

#if !defined(_WIN32)
    // a dangling symlink at the destination is not overwritten, and legacy is still read
    fs::remove(new_dir / "config.ini");
    fs::create_symlink(root / "does-not-exist.ini", new_dir / "config.ini");
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 55);
        assert(fs::is_symlink(fs::symlink_status(new_dir / "config.ini")));
        assert(fs::exists(legacy_dir / "config.ini"));
    }
#endif
}

static void test(void) {
    test_config_and_data_dirs();

    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }

        base.moe_cache_fit = true;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(!draft.moe_cache_fit); // the MoE cache is only used by the target context
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    {
        common_params loop_params;
        const auto defaults = llama_context_default_params();
        assert(loop_params.meta_mtp_cache == defaults.meta_mtp_cache);
        assert(loop_params.batch_candidates == defaults.batch_candidates);

        argv = {"binary_name", "-m", "model.gguf", "--loop", "1", "-p", "test prompt",
                "--loop-file", "loop.gguf", "--loop", "2", "--loop-cd", "0.25", "--no-loop-pp",
                "--no-meta-mtp-cache", "--no-batch-candidates",
                "--no-cuda-fa-stream-k-shared", "--cuda-ar-fuse-add"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), loop_params, LLAMA_EXAMPLE_COMMON));
        assert(loop_params.prompt == "test prompt");
        assert(std::find(loop_params.model.shards.begin(), loop_params.model.shards.end(), "loop.gguf") != loop_params.model.shards.end());
        const auto & kv = loop_params.kv_overrides;
        const auto count = std::find_if(kv.begin(), kv.end(), [](const auto & item) {
            return std::strcmp(item.key, "qwen4exp.loop.count") == 0;
        });
        assert(count != kv.end() && count->val_i64 == 2);
        const auto cparams = common_context_params_to_llama(loop_params);
        assert(!cparams.meta_mtp_cache && !cparams.batch_candidates);
        assert(loop_params.cuda_fa_stream_k_shared == false);
        assert(loop_params.cuda_ar_fuse_add == true);
    }

    {
        const auto old_prefix = common_get_env("LLAMA_DFLASH_STATE_PREFIX");
        const auto old_early = common_get_env("LLAMA_DMTP_DEVICE_STATE_EARLY");
        const auto old_p2p = common_get_env("GGML_CUDA_P2P");
        const auto old_queues = common_get_env("CUDA_SCALE_LAUNCH_QUEUES");
        std::vector<std::pair<const char *, std::string>> old_speed;
        for (const char * key : {"LLAMA_MUSE_CAUSAL_MASK", "LLAMA_MUSE_DRAFT_TREE", "LLAMA_MUSE_TREE_MLP", "GGML_CUDA_AR_PEER_POLL", "GGML_CUDA_AR_REUSE_LOCAL"}) {
            old_speed.emplace_back(key, common_get_env(key));
            common_set_env(key, "");
        }
        common_set_env("LLAMA_DFLASH_STATE_PREFIX", "");
        argv = {"binary_name", "-m", "model.gguf", "-ngl", "999", "--host", "--no-dflash-state-prefix",
                "--spec-type", "draft-dflash2", "-sm", "tensor"};
        common_params automatic;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), automatic, LLAMA_EXAMPLE_SERVER));
        assert(automatic.sampling.backend_sampling && automatic.meta_mtp_cache);
        assert(automatic.dflash_meta_async_copy && automatic.qwen4_indexer_indirect);
        assert(automatic.cuda_ar_peer_slots && automatic.cuda_ar_fuse_add == true && automatic.kv_swa_f16);
        assert(automatic.speculative.draft.n_max == 15 && automatic.n_parallel == 1);
        assert(common_get_env("LLAMA_MUSE_DRAFT_TREE") == "1" && common_get_env("GGML_CUDA_AR_PEER_POLL") == "51");
        assert(common_get_env("GGML_CUDA_AR_REUSE_LOCAL") == "1");
        assert(common_get_env("LLAMA_DFLASH_STATE_PREFIX") == "1");
        assert(automatic.hostnames.at(0) == "--no-dflash-state-prefix");

        argv.push_back("--no-tensor-dflash-defaults");
        common_params legacy;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), legacy, LLAMA_EXAMPLE_SERVER));
        assert(!legacy.sampling.backend_sampling && !legacy.dflash_meta_async_copy);
        assert(!legacy.qwen4_indexer_indirect && legacy.cuda_moe_grouped_min == -1);
        assert(!legacy.cuda_ar_peer_slots && !legacy.cuda_ar_fuse_add.has_value() && !legacy.kv_swa_f16);
        assert(legacy.speculative.draft.n_max == 3 && legacy.n_parallel == -1);
        assert(legacy.startup_env.empty());
        argv.pop_back();

        argv.insert(argv.end(), {"--no-backend-sampling", "--no-meta-mtp-cache", "--no-dflash-meta-async-copy",
                                 "--no-qwen4-indexer-indirect", "--cuda-moe-grouped-min", "0",
                                 "--no-dflash-state-prefix", "--no-dmtp-device-state-early",
                                 "--no-cuda-ar-peer-slots", "--no-cuda-ar-fuse-add", "--no-kv-swa-f16",
                                 "--spec-draft-n-max", "7", "-np", "2"});
        common_params disabled;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), disabled, LLAMA_EXAMPLE_SERVER));
        assert(!disabled.sampling.backend_sampling && !disabled.meta_mtp_cache);
        assert(!disabled.dflash_meta_async_copy && !disabled.qwen4_indexer_indirect);
        assert(disabled.cuda_moe_grouped_min == 0);
        assert(!disabled.cuda_ar_peer_slots && disabled.cuda_ar_fuse_add == false && !disabled.kv_swa_f16);
        assert(disabled.speculative.draft.n_max == 7 && disabled.n_parallel == 2);
        assert(common_get_env("LLAMA_DFLASH_STATE_PREFIX") == "0");
        assert(common_get_env("LLAMA_DMTP_DEVICE_STATE_EARLY") == "0");

        common_set_env("LLAMA_DFLASH_STATE_PREFIX", old_prefix);
        common_set_env("LLAMA_DMTP_DEVICE_STATE_EARLY", old_early);
        common_set_env("GGML_CUDA_P2P", old_p2p);
        common_set_env("CUDA_SCALE_LAUNCH_QUEUES", old_queues);
        for (const auto & [key, value] : old_speed) {
            common_set_env(key, value);
        }
    }

    {
        const char * keys[] = {
            "GGML_CUDA_GDN_PREPARE",
            "GGML_CUDA_HC_POST_PACK",
            "LLAMA_DFLASH_GPU_GREEDY",
            "LLAMA_DFLASH_REPEAT_MASK",
            "LLAMA_MUSE_DRAFT_TP",
            "LLAMA_MUSE_DRAFT_PREFIX",
            "LLAMA_MUSE_TREE_EARLY",
            "LLAMA_MUSE_GPU_TREE",
            "LLAMA_DFLASH_DEVICE_MASK",
            "LLAMA_DFLASH_NARROW_READ",
            "GGML_CUDA_AR_REUSE_LOCAL",
            "LLAMA_MUSE_VERIFIER",
            "LLAMA_QWEN4_PLE_SKIP_PREFETCH",
            "GGML_CUDA_FA_BALANCE",
            "GGML_CUDA_FA_MASK_BITS",
            "GGML_CUDA_EXPERT_PACK",
            "GGML_CUDA_MMVQ_SPLIT_GATE",
            "GGML_CUDA_META_SHARED_BRANCH",
            "GGML_CUDA_MMQ_FEW_SINGLE_STAGE",
            "GGML_SCHED_PINNED_GROWTH",
            "GGML_META_SYNC_HOST_INPUT",
            "GGML_META_SHARE_SPLIT_STATE",
            "GGML_CUDA_QWEN4_EXPERT_CACHE",
            "GGML_CUDA_EXPERT_LAYOUT",
            "GGML_CUDA_EXPERT_REUSE",
            "GGML_CUDA_EXPERT_PREFETCH",
            "GGML_CUDA_EXPERT_HISTORY",
            "GGML_CUDA_EXPERT_EARLY",
            "GGML_CUDA_EXPERT_SERIAL",
            "GGML_CUDA_EXPERT_HOT_FIRST",
            "GGML_CUDA_EXPERT_PREDICTOR",
            "GGML_CUDA_EXPERT_FUSE_FEEDBACK",
            "LLAMA_MOE_PREDICTOR_THREADS",
            "GGML_CUDA_EXPERT_STATS",
            "GGML_CUDA_EXPERT_TRACE",
            "LLAMA_META_MTP_CACHE_MIB",
            "LLAMA_QWEN4_QSA_ROWS",
            "LLAMA_QWEN4_LOOP_FINAL_TAPS",
            "GGML_CUDA_AR_GRAPH_PEER_READ_BYTES",
        };
        std::vector<std::pair<std::string, std::string>> saved;
        for (const char * key : keys) {
            saved.emplace_back(key, common_get_env(key));
            common_set_env(key, "");
        }

        const std::string layout =
            "224,210,216,161,185,194,160,160,166,193,"
            "160,170,180,204,224,160,166,189,224,160,"
            "160,199,222,217,160,182,219,181,164,187,"
            "201,187,167,212,199,216,220,199,207,224";

        argv = {
            "binary_name", "-m", "model.gguf",
            "--cuda-gdn-prepare",
            "--cuda-hc-post-pack",
            "--dflash-gpu-greedy",
            "--dflash-repeat-mask",
            "--muse-verifier", "8", "--muse-draft-prefix", "--muse-draft-tp", "ffn",
            "--qwen4-ple-skip-prefetch",
            "--cuda-fa-balance",
            "--cuda-fa-mask-bits",
            "--cuda-expert-pack",
            "--cuda-mmvq-split-gate",
            "--cuda-meta-shared-branch",
            "--no-cuda-mmq-few-single-stage",
            "--no-sched-pinned-growth",
            "--meta-sync-host-input",
            "--no-meta-share-split-state",
            "--cuda-qwen4-expert-cache", "160",
            "--cuda-expert-layout", layout,
            "--no-cuda-expert-reuse",
            "--no-cuda-expert-prefetch",
            "--cuda-expert-history",
            "--cuda-expert-early",
            "--cuda-expert-serial",
            "--cuda-expert-hot-first",
            "--cuda-expert-predictor", "pred.moepred",
            "--cuda-expert-fuse-feedback",
            "--moe-predictor-threads", "6",
            "--cuda-expert-stats",
            "--cuda-expert-trace", "routes.bin",
            "--meta-mtp-cache-mib", "3072",
            "--qwen4-qsa-rows", "prefill",
            "--qwen4-loop-final-taps",
            "--cuda-ar-peer-read-bytes", "32768",
        };
        common_params enabled;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), enabled, LLAMA_EXAMPLE_SERVER));
        assert(common_get_env("GGML_CUDA_GDN_PREPARE") == "1");
        assert(common_get_env("GGML_CUDA_HC_POST_PACK") == "1");
        assert(common_get_env("LLAMA_DFLASH_GPU_GREEDY") == "1");
        assert(common_get_env("LLAMA_DFLASH_REPEAT_MASK") == "1");
        assert(common_get_env("LLAMA_MUSE_VERIFIER") == "8");
        assert(common_get_env("LLAMA_MUSE_DRAFT_PREFIX") == "1");
        assert(common_get_env("LLAMA_MUSE_DRAFT_TP") == "ffn");
        common_params tp;
        tp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        tp.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
        assert(common_base_params_to_speculative(tp).split_mode == LLAMA_SPLIT_MODE_TENSOR);
        tp.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        assert(common_base_params_to_speculative(tp).split_mode == LLAMA_SPLIT_MODE_NONE);
        tp.speculative.types.pop_back();

        assert(common_get_env("LLAMA_QWEN4_PLE_SKIP_PREFETCH") == "1");
        assert(common_get_env("GGML_CUDA_FA_BALANCE") == "1");
        assert(common_get_env("GGML_CUDA_FA_MASK_BITS") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_PACK") == "1");
        assert(common_get_env("GGML_CUDA_MMVQ_SPLIT_GATE") == "1");
        assert(common_get_env("GGML_CUDA_META_SHARED_BRANCH") == "1");
        assert(common_get_env("GGML_CUDA_MMQ_FEW_SINGLE_STAGE") == "0");
        assert(common_get_env("GGML_SCHED_PINNED_GROWTH") == "0");
        assert(common_get_env("GGML_META_SYNC_HOST_INPUT") == "1");
        assert(common_get_env("GGML_META_SHARE_SPLIT_STATE") == "0");
        assert(common_get_env("GGML_CUDA_QWEN4_EXPERT_CACHE") == "160");
        assert(common_get_env("GGML_CUDA_EXPERT_LAYOUT") == layout);
        assert(common_get_env("GGML_CUDA_EXPERT_REUSE") == "0");
        assert(common_get_env("GGML_CUDA_EXPERT_PREFETCH") == "0");
        assert(common_get_env("GGML_CUDA_EXPERT_HISTORY") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_EARLY") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_SERIAL") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_HOT_FIRST") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_PREDICTOR") == "pred.moepred");
        assert(common_get_env("GGML_CUDA_EXPERT_FUSE_FEEDBACK") == "1");
        assert(common_get_env("LLAMA_MOE_PREDICTOR_THREADS") == "6");
        assert(common_get_env("GGML_CUDA_EXPERT_STATS") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_TRACE") == "routes.bin");
        assert(common_get_env("LLAMA_META_MTP_CACHE_MIB") == "3072");
        assert(common_get_env("LLAMA_QWEN4_QSA_ROWS") == "prefill");
        assert(common_get_env("LLAMA_QWEN4_LOOP_FINAL_TAPS") == "1");
        assert(common_get_env("GGML_CUDA_AR_GRAPH_PEER_READ_BYTES") == "32768");

        argv = { "binary_name", "-m", "model.gguf", "--muse-draft-tp", "gather", "--muse-tree-early", "--muse-gpu-tree", "--muse-device-tree-verify", "--muse-device-tree-scatter", "--dflash-device-mask", "--dflash-narrow-read", "--cuda-ar-reuse-local" };
        common_params gather;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), gather, LLAMA_EXAMPLE_SERVER));
        assert(common_get_env("LLAMA_MUSE_DRAFT_TP") == "gather");
        assert(common_get_env("LLAMA_MUSE_TREE_EARLY") == "1");
        assert(common_get_env("LLAMA_MUSE_GPU_TREE") == "1");
        assert(common_get_env("LLAMA_MUSE_DEVICE_TREE_VERIFY") == "1");
        assert(common_get_env("GGML_CUDA_DFLASH_TREE_SCATTER") == "1");
        assert(common_get_env("LLAMA_DFLASH_DEVICE_MASK") == "1");
        assert(common_get_env("LLAMA_DFLASH_NARROW_READ") == "1");
        assert(common_get_env("GGML_CUDA_AR_REUSE_LOCAL") == "1");
        assert(common_base_params_to_speculative(tp).split_mode == LLAMA_SPLIT_MODE_TENSOR);

        argv = {
            "binary_name", "-m", "model.gguf",
            "--no-cuda-gdn-prepare",
            "--no-cuda-hc-post-pack",
            "--no-dflash-gpu-greedy",
            "--no-dflash-repeat-mask",
            "--no-muse-draft-prefix", "--muse-draft-tp", "off", "--no-muse-tree-early", "--no-muse-gpu-tree", "--no-muse-device-tree-verify", "--no-muse-device-tree-scatter", "--no-dflash-device-mask", "--no-dflash-narrow-read", "--no-cuda-ar-reuse-local",
            "--no-qwen4-ple-skip-prefetch",
            "--no-cuda-fa-balance",
            "--no-cuda-fa-mask-bits",
            "--no-cuda-expert-pack",
            "--no-cuda-mmvq-split-gate",
            "--no-cuda-meta-shared-branch",
            "--cuda-mmq-few-single-stage",
            "--sched-pinned-growth",
            "--no-meta-sync-host-input",
            "--meta-share-split-state",
            "--cuda-qwen4-expert-cache", "0",
            "--cuda-expert-layout", "",
            "--cuda-expert-reuse",
            "--cuda-expert-prefetch",
            "--no-cuda-expert-history",
            "--no-cuda-expert-early",
            "--no-cuda-expert-serial",
            "--no-cuda-expert-hot-first",
            "--cuda-expert-predictor", "",
            "--no-cuda-expert-fuse-feedback",
            "--no-cuda-expert-stats",
            "--cuda-expert-trace", "",
            "--meta-mtp-cache-mib", "0",
            "--qwen4-qsa-rows", "off",
            "--no-qwen4-loop-final-taps",
            "--cuda-ar-peer-read-bytes", "0",
        };
        common_params reset;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), reset, LLAMA_EXAMPLE_SERVER));
        assert(common_get_env("GGML_CUDA_GDN_PREPARE") == "0");
        assert(common_get_env("GGML_CUDA_HC_POST_PACK") == "0");
        assert(common_get_env("LLAMA_DFLASH_GPU_GREEDY") == "0");
        assert(common_get_env("LLAMA_DFLASH_REPEAT_MASK") == "0");
        assert(common_get_env("LLAMA_MUSE_DRAFT_PREFIX") == "0");
        assert(common_get_env("LLAMA_MUSE_DRAFT_TP") == "off");
        assert(common_get_env("LLAMA_MUSE_TREE_EARLY") == "0");
        assert(common_get_env("LLAMA_MUSE_GPU_TREE") == "0");
        assert(common_get_env("LLAMA_MUSE_DEVICE_TREE_VERIFY") == "0");
        assert(common_get_env("GGML_CUDA_DFLASH_TREE_SCATTER") == "0");
        assert(common_get_env("LLAMA_DFLASH_DEVICE_MASK") == "0");
        assert(common_get_env("LLAMA_DFLASH_NARROW_READ") == "0");
        assert(common_get_env("GGML_CUDA_AR_REUSE_LOCAL") == "0");
        assert(common_base_params_to_speculative(tp).split_mode == LLAMA_SPLIT_MODE_NONE);
        assert(common_get_env("LLAMA_QWEN4_PLE_SKIP_PREFETCH") == "0");
        assert(common_get_env("GGML_CUDA_FA_BALANCE") == "0");
        assert(common_get_env("GGML_CUDA_FA_MASK_BITS") == "0");
        assert(common_get_env("GGML_CUDA_EXPERT_PACK") == "0");
        assert(common_get_env("GGML_CUDA_MMVQ_SPLIT_GATE") == "0");
        assert(common_get_env("GGML_CUDA_META_SHARED_BRANCH") == "0");
        assert(common_get_env("GGML_CUDA_MMQ_FEW_SINGLE_STAGE") == "1");
        assert(common_get_env("GGML_SCHED_PINNED_GROWTH") == "1");
        assert(common_get_env("GGML_META_SYNC_HOST_INPUT") == "0");
        assert(common_get_env("GGML_META_SHARE_SPLIT_STATE") == "1");
        assert(std::getenv("GGML_CUDA_QWEN4_EXPERT_CACHE") == nullptr);
        assert(std::getenv("GGML_CUDA_EXPERT_LAYOUT") == nullptr);
        assert(common_get_env("GGML_CUDA_EXPERT_REUSE") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_PREFETCH") == "1");
        assert(common_get_env("GGML_CUDA_EXPERT_HISTORY") == "0");
        assert(common_get_env("GGML_CUDA_EXPERT_EARLY") == "0");
        assert(common_get_env("GGML_CUDA_EXPERT_SERIAL") == "0");
        assert(common_get_env("GGML_CUDA_EXPERT_HOT_FIRST") == "0");
        assert(std::getenv("GGML_CUDA_EXPERT_PREDICTOR") == nullptr);
        assert(common_get_env("GGML_CUDA_EXPERT_FUSE_FEEDBACK") == "0");
        assert(std::getenv("GGML_CUDA_EXPERT_STATS") == nullptr);
        assert(std::getenv("GGML_CUDA_EXPERT_TRACE") == nullptr);
        assert(common_get_env("LLAMA_META_MTP_CACHE_MIB") == "0");
        assert(std::getenv("LLAMA_QWEN4_QSA_ROWS") == nullptr);
        assert(common_get_env("LLAMA_QWEN4_LOOP_FINAL_TAPS") == "0");
        assert(common_get_env("GGML_CUDA_AR_GRAPH_PEER_READ_BYTES") == "0");

        common_params loop_break_p;
        argv = {"binary_name", "-m", "model.gguf", "--reasoning-loop-break", "--reasoning-loop-pivot", "--reasoning-loop-temp", "1.4"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), loop_break_p, LLAMA_EXAMPLE_SERVER));
        assert(loop_break_p.sampling.reasoning_loop_break == true);
        assert(loop_break_p.sampling.reasoning_loop_pivot == true);
        assert(std::fabs(loop_break_p.sampling.reasoning_loop_temp - 1.4f) < 1e-5f);
        argv.push_back("--no-reasoning-loop-break");
        argv.push_back("--no-reasoning-loop-pivot");
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), loop_break_p, LLAMA_EXAMPLE_SERVER));
        assert(loop_break_p.sampling.reasoning_loop_break == false);
        assert(loop_break_p.sampling.reasoning_loop_pivot == false);

        for (const auto & entry : saved) {
            common_set_env(entry.first, entry.second);
        }
    }

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    argv = {"binary_name", "--cuda-qwen4-expert-cache", "128"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    argv = {"binary_name", "--cuda-expert-layout", "160,160"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    argv = {"binary_name", "--meta-mtp-cache-mib", "-1"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    argv = {"binary_name", "--moe-predictor-threads", "0"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    argv = {"binary_name", "--qwen4-qsa-rows", "invalid"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // --ignore-eos is not supported with a grammar
    {
        common_params grammar_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\""};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_params, LLAMA_EXAMPLE_COMMON));

        common_params grammar_eos_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_eos_params, LLAMA_EXAMPLE_COMMON));
    }

    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // --moe-cache-fit keeps the arguments that are given
    {
        common_params fit_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-fit", "-t", "4", "-ub", "256"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), fit_params, LLAMA_EXAMPLE_COMMON));
        assert(fit_params.moe_cache_fit);
        assert(fit_params.moe_cache_fit_keep.threads && fit_params.moe_cache_fit_keep.n_ubatch);
        assert(!fit_params.moe_cache_fit_keep.threads_batch && !fit_params.moe_cache_fit_keep.load_mode && !fit_params.moe_cache_fit_keep.cpu_share);
        assert(!fit_params.moe_cache_fit_keep.n_batch);

        common_params lm_params;
        argv = {"binary_name", "-m", "model_file.gguf", "-tb", "4", "-lm", "dio", "--moe-cache-cpu-share", "0.5", "-b", "1024"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), lm_params, LLAMA_EXAMPLE_COMMON));
        assert(!lm_params.moe_cache_fit);
        assert(lm_params.moe_cache_fit_keep.threads_batch && lm_params.moe_cache_fit_keep.load_mode && lm_params.moe_cache_fit_keep.cpu_share);
        assert(lm_params.moe_cache_fit_keep.n_batch);
        assert(!lm_params.moe_cache_fit_keep.threads && !lm_params.moe_cache_fit_keep.n_ubatch);
    }

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    {
        std::string ts_exact;
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            ts_exact += (i > 0 ? "," : "") + std::to_string(i + 1);
        }
        common_params p_ts;
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_ts.tensor_split[i] == static_cast<float>(i + 1));
        }

        common_params p_fitt;
        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_fitt.fit_params_target[i] == static_cast<size_t>(i + 1) * 1024 * 1024);
        }

        std::string ts_too_many = ts_exact + ",99";
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(void) {
    try {
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
