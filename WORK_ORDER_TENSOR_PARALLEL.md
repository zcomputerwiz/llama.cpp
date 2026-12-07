# Work Order: Tensor-Parallel (`-sm tensor`) Optimizations

## 0. Current State & Handoff Summary (`2dd84fe3e` code baseline)

### Committed & Pushed Milestones (`origin/cuda-allreduce-p2p`)
- `01da0c16b`: WO-2 (`allreduce.cu` PTX `st.release.sys` / `ld.acquire.sys` + small-tensor register cache) + `topk_moe` bounds + DMTP draft `n_ubatch` cap.
- `65a2c4b1f`: WO-3 (D2D `t1_hidden` handoff via `h_nextn_dev` + Meta `_simple` events).
- `0c54ec626`: WO-5 (unified per-GPU CUDA graph capture across AllReduces).
- `af32693d3`: Cap `DFlash2` scored tail slots to active `n_max`.
- `72c959763`: Cache multiple allocated graphs for small contexts (`gf_cache`).
- `16b30f778`, `d62feafaa`, `2dd84fe3e`: WO-4 (Meta split-state query, sharded `TOP_K`, exact axis-0 `allgather`, async `simple -> Meta` D2D/P2P copy, sharded zero-output `PAD`, vocab-sharded `output.weight` `SPLIT_AXIS_1`, distributed two-stage GPU `top_k`/`greedy`/`logit_bias` sampling with automatic host fallback, and `dflash2` sharded selector).

### Calm-CPU Benchmarks (`CUDA_SCALE_LAUNCH_QUEUES=4x`, 2x RTX 3090)

| Case | `8d56d7816` Initial | `72c959763` Pre-WO4 | `2dd84fe3e` Current (pushed) | Notes |
| --- | --- | --- | --- | --- |
| `nodraft` (`-sm tensor`, `-n 256`) | - | `91.14 t/s` (`2798.0 ms`) | **`92.91 / 94.77 t/s`** (`2744.6 / 2690.8 ms`) | `+2.0% to +4.0%`, `0/0` reallocs |
| `tensor_n4_greedy` (`-n 512`, `acc=2.92`) | `100.24 t/s` | `122.13 t/s` (`dur(g)=968.8 ms`) | **`123.82 / 122.64 t/s`** (`dur(g)=954.4 / 967.1 ms`) | `acc=2.92`, `0/0` slot reallocs |
| `tensor_n4_prob` (`-n 512`, `acc=3.10`) | `95.71 - 98.94 t/s` | `116.17 t/s` (`dur(g)=1014.8 ms`) | **`121.86 / 126.14 t/s`** (`dur(g)=971.6 / 927.8 ms`) | `+4.9% to +8.6%`, `acc=3.10` |
| `tensor_n7_greedy` (`-n 512`, `acc=3.17`) | `95.07 t/s` | `112.79 t/s` (`dur(g)=970.9 ms`) | `109.44 t/s` (`dur(g)=978.0 ms`) | `acc=3.17`, `0/0` slot reallocs |
| `layer_n4_devd1` (`-sm layer`, `acc=3.04`) | `99.46 t/s` | `103.40 - 116.57 t/s` | `114.56 t/s` (`dur(g)=851.1 ms`) | `acc=3.04`, no regression |

- `Meta()` model VRAM: `12239 MiB` (`-199 MiB` per GPU vs `12438 MiB` on `72c959763`).
- `test-backend-sched.exe -v`: `448/448` passed.
- `llama-server.exe` smoke (`-sm tensor --backend-sampling --spec-type draft-dflash2 --spec-draft-n-max 4 --reasoning off`): `HTTP 200`, `48` tokens (`104.29 t/s`, `36/44` drafts accepted), clean shutdown.

### December 6, 2026 profiling and prefill

The `2dd84fe3e` Windows build ran Qwen4-35B-A3B with DFlash2 depth 4 on two NVLink-connected RTX 3090s. The four runs evaluated the same 15,993-token prompt with tensor split, a 32K context, and `CUDA_SCALE_LAUNCH_QUEUES=4x`. Only `GGML_CUDA_AR_P2P` changed. The logs confirmed direct copies with `1` and host staging with `0`. Host CPU is whole-machine utilization sampled once per second during prompt evaluation.

| Run | AllReduce copies | Prompt tok/s | Host CPU mean / peak |
| --- | --- | ---: | ---: |
| 1 | Direct | 2582.88 | 37.0% / 45.6% |
| 2 | Host staged | 2383.40 | 28.2% / 36.4% |
| 3 | Host staged | 2415.65 | 30.1% / 37.1% |
| 4 | Direct | 2679.41 | 32.4% / 37.0% |

Direct copies improved mean prompt throughput by **9.65%** over host staging. The layer-split control reached 2399.83 tok/s at 49.5% mean host CPU. It also placed the draft on CUDA0, so the split-mode effect remains unresolved.

Nsight Systems 2026.6.1 with `--trace=cuda,nvtx --cuda-graph-trace=node` captured both GPUs. Captured BF16 AllReduce accounted for 18.3% of cumulative GPU kernel time in the depth-7 baseline, the largest single kernel category. The Windows build used the internal CUDA AllReduce. Source review found that the NCCL path can narrow large exact candidate gathers to BF16 and round global token IDs. Verify this separately on an NCCL build.

The Windows backend scheduler passed 448/448 tests, the CUDA backend sampler suite passed, and the build was restored to the `2dd84fe3e` code after the experiments. Host-local artifacts are in `%TEMP%` under `dmtp-peer-pp-*.log`, `dmtp-peer-pp-*.cpu.json`, `dmtp-2dd-n7-nodes.nsys-rep`, and `dmtp-pack-n7-nodes.nsys-rep`.

### Reverted / Tested-and-Rejected Experiments
- **DFlash2 verifier candidate batching**: The first prototype bypassed the batch with `--ignore-eos` because that option adds a logit bias. The revised prototype applied the shared bias and kept per-row top-k kernels. It reduced captured FP32 AllReduce launches from 5732 to 1462 at depth 7. At depth 4 it reached 119.83 and 125.30 tok/s vs 110.37 for the control, with 38.5-52.9% mean host CPU. It changed generated text and shifted draft acceptance from 695/1310 to 727/1182. Treat these as different decode workloads. The experiment is saved in `%TEMP%\llama-dflash2-batched-candidates.patch`. Small text differences are acceptable if quality holds. Check quality separately from throughput when draft acceptance changes.
- **WO-1 (`ggml_backend_meta_graph_optimize` + `qwen4exp` shared-expert split)**: Qwen4 `blk.0..39` uses `Q4_K` routed experts vs `Q8_0` shared experts, blocking `ggml_cuda_match_shared_expert` on 40/41 layers. `gopt_shexp` regressed (`nd 88.4-88.6 t/s`, `n4 114.6-115.6 t/s`), and `gopt_only` regressed per-step latency (`nd +4.2%`, `n4 +5.7%` ms/step) despite shifting greedy `acc` (`2.92 -> 3.15`). Reverted.
- **Target 2 (`Meta` `plan_cache` + multi-slot `stc_compute` + CUDA `unified_by_uid`)**: tested on `72c959763`; did not beat `72c959763` on `n4_greedy` (`dur(g) 970..1010 ms` vs `968.8 ms`) and still logged `15` `ctx_mtp` reallocs on `n7`. Reverted.

### Stage-1 MTP cache and candidate batching retest

The retest used the same Windows binary for all four configurations, at depth 7 with 2,048 generated tokens and per-second host CPU samples. The experimental patch reused the existing small-graph cache for a single-sequence Qwen4 MTP context. `LLAMA_TEST_META_MTP_CACHE` and `LLAMA_TEST_BATCH_CANDIDATES` enabled the two changes independently.

| Coding workload | Decode tok/s | Host CPU mean | Draft rounds | Decode ms per draft round |
| --- | ---: | ---: | ---: | ---: |
| Baseline run 1 | 129.68 | 32.5% | 519 | 30.42 |
| Baseline run 2 | 138.85 | 23.9% | 519 | 28.41 |
| Batching run 1 | 139.08 | 25.6% | 499 | 29.50 |
| Batching run 2 | 144.42 | 18.8% | 499 | 28.40 |

Both MTP-cache-only runs and both combined runs stopped at `GGML_ASSERT(bcj.nodes[i])` in `ggml_backend_meta_graph_compute`. The combined quality run stopped at the same assertion. Meta rotates two sets of external-view mappings per buffer. A graph retained by the context cache can outlive the active mapping for its views. Backend sampler input tensors also need graph-specific ownership before making this cache reusable across shapes. The CUDA unified graph cache already retains up to 32 entries by shape, so a second CUDA cache alone would leave the Meta lifetime issue unresolved.

The two coding outputs were repeatable within each configuration. Batching generated different code and reduced the number of draft rounds, with no consistent gain in time per round. A separate interval-merge task produced identical C++20 in both configurations, and that code passed six independent assertions. Both 4,096-token ring-buffer outputs were incomplete and their extracted classes failed to compile.

A numeric-sequence prompt produced identical text in all four 2,048-token runs and draft acceptance was at least 99.8%. The baseline reached 215.25 and 222.90 tok/s at about 100% mean host CPU. Batching reached 242.49 and 241.50 tok/s at 47.2% and 44.1% mean host CPU. The CPU imbalance prevents attributing the difference to batching. Both experimental changes were removed from the working source after testing.

Host-local artifacts are in `%TEMP%` under `dmtp-combo-*` and `llama-mtp-cache-and-dflash-batching.patch`.

### Meta graph lifetime repair

The cache now allocates per-device tensor metadata with each cached graph. Shared weight and KV buffers still own their device allocations, and the cache slot owns the views that refer to those allocations. Each sampling graph restores its own shard-offset tensor. The experimental cache only accepts a single-sequence Qwen4 MTP context and sampler chains with no mutable sampler-specific graph inputs. Cache eviction synchronizes before releasing the slot's graph storage.

The acceptance test switches among three allocated graphs with external views into one shared Meta buffer and checks their outputs after reuse. Live testing uses the same depth-7 workload and independent opt-in environment switches as the first retest. Compare each cache configuration to its corresponding control, with candidate batching either enabled or disabled in both runs.

The six-slot repaired cache completed all runs. Without batching it reached 115.91-119.83 tok/s versus 126.54-128.81 for the baseline. With batching it reached 119.93-121.05 versus 133.39-134.10 for batching alone. The smaller Stage-1 graph logged 76-77 reallocations with caching versus 20-31 in the controls.

| Twelve-slot retest configuration | Decode tok/s | Host CPU mean | Time per draft round |
| --- | ---: | ---: | ---: |
| Baseline | 126.22 | 49.9% | 31.25 ms |
| MTP cache | 124.94 | 29.6% | 31.57 ms |
| Candidate batching | 124.78 | 61.7% | 32.88 ms |
| MTP cache and candidate batching | 124.52 | 50.2% | 32.94 ms |

The twelve-slot variants reported 428-447 graph reuses, 59-60 reallocations, and 70.08-70.44 MiB of MTP compute buffers across backends. Enabling the cache preserved generated text and draft acceptance within each batching setting, for both limits. The larger cache reduced reallocations and brought throughput close to the controls. These runs show a lifetime repair and no isolated throughput gain. The runtime switches remain opt-in. The scheduler suite passed 449/449 cases, including the new external-view regression test.

Retest logs and CPU samples are in `%TEMP%` under `dmtp-lifetime-*` and `dmtp-lifetime12-*`.

### Target Q8_0 projection breakdown with both features enabled

Matched the per-device target graph's Q8_0 tensor shapes and order to 400,464 launches across 486 paired depth-7 target graph executions. Every launch matched its expected grid. Times below sum GPU durations across both ranks in the kernel trace.

| Projection | Sum of GPU time | Share of target Q8_0 kernel time |
| --- | ---: | ---: |
| Hyper-connection up projections in attention and FFN blocks | 1,343 ms | 29.1% |
| Hyper-connection down and injection projections in the same blocks | 782 ms | 16.9% |
| Linear-attention QKV and gate projection | 812 ms | 17.6% |
| Shared-expert gate, up and down projections | 722 ms | 15.6% |
| Linear-attention output projection | 368 ms | 8.0% |

The hyper-connection and shared-expert projections already run on both GPUs. The linear-attention projection is head-sharded and its output reduction combines different contributions. Replicating just that projection's weights would still require the other rank's activations. The first local-compute trial selected generic MMQ for the GA10x Q8_0 hyper-connection up projection with K=256, M=8192, and 5-8 columns.

The trial replaced all 81 matching kernels per rank in each full target graph. Median kernel time fell from 17.1-17.2 us to 6.7 us on both ranks, about 61%. End-to-end decode remained at 121.84-125.15 tok/s versus 121.79-125.79 for the default kernel. Mean host CPU was 43.4-52.6% for the trial and 36.9-57.0% for controls. The generated text changed and draft rounds rose from 499 to 512. The CUDA dispatch experiment was removed and the default rebuilt. Its patch is in `%TEMP%\llama-hc-mmq-experiment.patch` and the trial trace is in `%TEMP%\dmtp-hc-mmq-profile.nsys-rep`.

The tensor inventory is in `%TEMP%\dmtp-q8-target-tensors.tsv` and the source trace is `%TEMP%\dmtp-both-next-bottleneck.nsys-rep`.

### Opt-in Qwen4 hyper-connection kernels

- `GGML_CUDA_QWEN4_HC_MMQ=1` retains the faster standalone MMQ dispatch for the Q8_0 hyper-connection up-projection shape on GA10x.
- `GGML_CUDA_QWEN4_HC_FUSE=1` enables the tensor-core fusion for eligible gated hyper-connection graphs. Set both switches to use MMQ on projections that the fusion skips. The default paths remain available with the switches unset or set to `0`.

The fusion replaces the projection, its view, and the gated stream mean with one tensor-core kernel after input quantization. The four streams accumulate on the same block and only the mixed output is written to global memory. The matcher checks the shape, precision, intermediate uses, and output aliasing before skipping any nodes. It applies to batches of 5-8 tokens on GA10x. In the depth-7 trace it fused 64-72 of 80 eligible block projections per rank, depending on the allocated graph.

The first DP4A version took about 12.3 us per fused projection. The tensor-core version lowered the median to 6.53 us on CUDA0 and 8.48 us on CUDA1. The earlier standalone MMQ and gated reduction took 6.69 us and 2.34 us respectively. The direct F32 output comparison against the separate CUDA path had a maximum absolute error of 1.94e-7 over the supported 5-8 token window.

All three configurations produced the same 2,048-token numeric sequence. With depth-7 DFlash2 candidate batching and the Stage-1 MTP cache enabled, default kernels reached 238.51 tok/s at 34.0% mean host CPU, MMQ reached 242.22-248.37 at 21.0-29.2%, and MMQ plus fusion reached 256.93-259.56 at 17.1-18.6%. The host CPU imbalance limits attribution of the wall-clock difference. The default, MMQ, and final tensor-core fusion runs also produced identical C++ for the interval-merge task, and that code passed six independent assertions.

The reverse-order run with the final switches reached 254.24 tok/s with fusion at 30.5% mean host CPU, versus 239.51 tok/s with MMQ alone at 26.3%. The output and 1790/1792 draft acceptance matched exactly. The focused projection tests passed all six shapes on both GPUs. The scheduler suite passed 449/449 tests.

Profiles and host CPU samples are in `%TEMP%` under `dmtp-hc-next-*`, `dmtp-hc-mma-*`, and `dmtp-hc-final-*`.

### Runtime CLI Flags (wired for opt-in features)

All four opt-in features are exposed as runtime CLI flags (and `llama_context_params` / `common_params` fields), while keeping the legacy environment variables as fallbacks:
- `--batch-candidates` / `--no-batch-candidates` (`LLAMA_ARG_BATCH_CANDIDATES`, legacy `LLAMA_TEST_BATCH_CANDIDATES`): batch multi-row vocabulary-sharded backend sampling candidates.
- `--meta-mtp-cache` / `--no-meta-mtp-cache` (`LLAMA_ARG_META_MTP_CACHE`, legacy `LLAMA_TEST_META_MTP_CACHE`): cache allocated Meta graphs (up to 12 slots, with graph-owned Meta views) for single-sequence Qwen4 MTP contexts.
- `--qwen4-hc-mmq` / `--no-qwen4-hc-mmq` (`LLAMA_ARG_QWEN4_HC_MMQ`, legacy `GGML_CUDA_QWEN4_HC_MMQ`): use MMQ dispatch for Q8_0 Qwen4 hyper-connection up-projections on GA10x CUDA.
- `--qwen4-hc-fuse` / `--no-qwen4-hc-fuse` (`LLAMA_ARG_QWEN4_HC_FUSE`, legacy `GGML_CUDA_QWEN4_HC_FUSE`): fuse Q8_0 Qwen4 gated hyper-connection projections on GA10x CUDA.
- `--cuda-fa-stream-k-shared` / `--no-cuda-fa-stream-k-shared` (`LLAMA_ARG_CUDA_FA_STREAM_K_SHARED`, legacy `GGML_CUDA_FA_STREAM_K_SHARED`) shares softmax merge factors across lanes in the uniform 256-dimension Stream-K fixup on SM86. It works with the existing Q4_0 keys and Q8_0 values. The normal fixup handles nonuniform splits and other head sizes.
- `--cuda-ar-fuse-add` / `--no-cuda-ar-fuse-add` (`LLAMA_ARG_CUDA_AR_FUSE_ADD`, legacy `GGML_CUDA_AR_FUSE_ADD`) fuses a contiguous, single-consumer F32 reduction with a residual add or eligible Qwen4 hyper-connection output in captured two-GPU P2P graphs. The wire precision follows the existing AllReduce policy. Set `GGML_CUDA_GRAPH_DEBUG=1` to see the count during graph capture.
- The [llamAmpere Flash Attention fixup](https://github.com/JakeATX/llamAmpere/blob/56cec26e1f/ggml/src/ggml-cuda/q4-fa-fixup-fast.cu) and [AllReduce fusion](https://github.com/JakeATX/llamAmpere/blob/56cec26e1f/ggml/src/ggml-cuda/allreduce-fuse.cuh) are the references for these opt-in paths.
- Dual RTX 3090 synthetic Qwen4-style HC graph, 5 tokens and width 2048, with the default BF16 wire policy. Nsight measured a median of 30.94 us from AllReduce start through HC output before fusion and 28.38 us after fusion, over 2,014 captured rank executions per arm. The output bytes matched. Host CPU utilization was 94-96% before these captures.
- RTX 3090 synthetic attention A/B/B/A with one tensor shard's 8 query heads and 1 KV head, head size 256, Q4_0/Q8_0 cache, 32,768 cached positions and 5 queries. The parallel scan cut median fixup time from 23.42-23.46 us to 12.90 us and median GPU attention time including dequantization from 164.54-166.08 us to 149.22-149.38 us. Output bytes matched. Host CPU utilization was 24-86% before the captures. The live server occupied both cards, so no full-model A/B ran.

### Full-model Ampere A/B on Windows

Two RTX 3090s with NVLink, Unsloth Qwen4-35B-A3B UD-Q4_K_XL, Q4_0/Q8_0 KV, context 32,768 and tensor split. Used two loop passes with `--no-loop-pp`, DFlash2 depth 4, greedy backend sampling, seed 42 and 1,024 generated tokens per request. Held the HC and sampling optimizations fixed. Ran baseline, FA, AllReduce, both, then the reverse order. Each cell shows the two runs in execution order, in tok/s.

| Setting | Short decode, 69 input tokens | Long decode, 9,427 input tokens | Long prefill |
|---|---:|---:|---:|
| Baseline | 100.56 / 99.06 | 89.10 / 95.40 | 2,063 / 2,074 |
| Shared FA fixup | 103.00 / 99.96 | 101.53 / 101.19 | 2,170 / 1,893 |
| AllReduce fusion | 98.51 / 97.98 | 96.31 / 96.31 | 2,110 / 1,934 |
| Both | 97.49 / 96.67 | 97.72 / 99.08 | 2,132 / 2,037 |

Each prompt produced identical output bytes and token IDs across all eight requests. Draft acceptance was 704/1,275 on the short prompt and 716/1,225 on the long prompt. Mean host CPU during individual decode runs was 21.1-41.8%. FA alone led on the long decode workload. The short decode and long prefill differences were small or inconsistent, and the AllReduce fusion did not improve on FA alone. Both switches remain opt-in.

The separate 128-token Nsight traces confirmed that the common 256-dimension Stream-K fixup ran 1,667 times in each arm and averaged 21.47 us with the stock implementation and 14.07 us with shared factors. CUDA graph replay selected the fused Qwen4 hyper-connection path 4,318 times across GPU ranks. NVLink data TX advanced by about 4.19 GiB on each GPU in each capture. During the last active second of each trace, CUDA recorded about 4,500-5,000 stream waits and 171-192 graph launches. API duration includes waiting on GPU work. Ranked GPU time still put small quantized matmuls, routed expert matvecs and AllReduce first during that interval.

Server logs, CPU samples, the benchmark recipe and both Nsight traces are in `%TEMP%\llama-ampere-model-20261207-093547`.

### Sampling synchronization and grouped experts

- Sampling getters wait once for the batch's pending readbacks. An explicit `llama_synchronize()` still waits for the backend. In matching full-model traces with both Ampere switches enabled, the last active second went from 5,037 to 3,925 CUDA stream synchronizations, with 192 CUDA graph launches in each capture.
- The full model exercised both positive CLI flags with the legacy variables set to zero. With `--no-cuda-ar-fuse-add` and `GGML_CUDA_AR_FUSE_ADD=1`, fused AllReduce launches fell from 4,318 to zero. The shared attention fixup remained at 1,810 launches.
- `GGML_CUDA_MOE_GROUPED_MIN` is an experimental minimum verifier batch size from 2 to 8 on SM86. It selects grouped few-row MMQ for eligible narrow Q5_K and Q6_K down projections. The Q5_K down projection uses a single 256-value block per row under this tensor split. The specialized launch handles that width without repacking the model. Unset or zero uses the normal dispatch.
- The routed gate/up tensors in the Unsloth GGUF are Q4_K or Q5_K with shape [2048, 512, 256]. Routed down tensors are Q5_K or Q6_K with shape [512, 2048, 256]. CUDA correctness cases exercised gate/up [2048, 256] and down [256, 2048] per-rank shapes with five tokens.
- The broad trial grouped both gate/up and down projections for verifier batches of four or more tokens. It replaced the fused gate/up path, changed generated token IDs and reduced short-prompt decode from 101.35-102.73 tok/s to 92.22-93.81 tok/s. The experiment was narrowed to down projections to retain the fused gate/up path.
- `GGML_CUDA_MOE_GROUPED_GLU_MIN` optionally selects fused few-row MMQ for matching Q4_K or Q5_K routed gate/up weights on SM86. Set it to a minimum verifier batch size from 2 to 8. The kernel builds one expert routing list, packs the activations once, and applies SwiGLU to the paired MMA accumulators before writeback. Both projection types passed the CUDA fusion comparison at the model's per-rank shape. Router weighting already runs in the fused weighted expert reduction downstream of the down projection.
- In the 128-token full-model capture, the fused few-row gate/up kernel ran 2,376 times for Q4_K (32.15 us mean) and 1,362 times for Q5_K (35.65 us mean). The existing fused MMVQ averaged 29.15 and 35.53 us respectively in the down-grouping-only capture. The large-batch MMQ prototype was slower for the short verifier batches. Nsight artifacts and CPU samples are under `%TEMP%\llama-ampere-few-glu-20261207`.
- The paired two-GPU DFlash2 runs used 1,024 generated tokens, two model loops, both Ampere switches, and `GGML_CUDA_MOE_GROUPED_MIN=4` in every arm. The table changes only `GGML_CUDA_MOE_GROUPED_GLU_MIN`. Overall host CPU averaged 11.9-14.7% during decode. Short-prefill CPU ranged from 11.6% to 37.9%, so its throughput is sensitive to concurrent load.

| Prompt tokens | GLU grouping | Decode tok/s | Prompt tok/s | Accepted drafts | Mean host CPU during decode |
|---:|---|---:|---:|---:|---:|
| 69 | Off | 100.97-101.75 | 79.5-86.5 | 693/1318 | 13.0-14.7% |
| 69 | Min 4 | 98.06-98.42 | 76.5-80.9 | 677/1382 | 12.9-14.4% |
| 9427 | Off | 100.78-101.22 | 2262.7-2275.7 | 699/1292 | 11.9-12.7% |
| 9427 | Min 4 | 105.00-105.40 | 2235.3-2260.7 | 715/1231 | 11.9-12.1% |

The 3.1% short decode regression and 4.2% long decode gain track changes in the number of accepted drafts. Token IDs are stable within each setting and differ between settings. Grouped GLU stays opt-in.

Use the 9,427-prompt-token, 8,192-generated-token comparison for the sustained throughput result. Four runs in grouped / existing / existing / grouped order used the same DFlash2 settings and grouped down projections in both arms.

| Routed gate/up | Decode tok/s | Prompt tok/s | Accepted drafts | Mean host CPU during decode |
|---|---:|---:|---:|---:|
| Existing fused MMVQ | 107.57-108.10 | 1909.7-1956.7 | 5758/9729 (59.2%) | 13.4-13.7% |
| Grouped fused MMQ at min 4 | 115.34 in both runs | 1893.9-1943.0 | 5937/9015 (65.9%) | 13.0-13.6% |

The grouped path generated 7.0% more tokens per second on this workload. It accepted more drafts while taking about 31.5 ms per verification step versus 31.1-31.3 ms for the existing path, estimated from output tokens minus accepted drafts. The outputs diverged at token 6 and repeated within each setting. The existing path returned a complete C++ block that passed MSVC's C++20 syntax check. The grouped path was still writing tests at the output limit. The output check does not establish a general quality difference. Keep the grouped path opt-in. Raw runs and half-second CPU samples are under `%TEMP%\llama-ampere-few-glu-long-20261207`.

In the last active second of the grouped GLU capture, few-row quantized matmuls accounted for 300.8 ms of summed GPU kernel time and captured AllReduce for 195.2 ms across both ranks. These times include concurrent device work. They point to the broader small-matmul and collective paths as the main remaining GPU costs in this configuration.

### Late-decode AllReduce trace

Nsight capture was triggered at output token 4,800 of the same 9,427-prompt-token, 8,192-output-token workload and collected about 3.5 seconds of device activity. The runs used loop 2 with prefill looping skipped, DFlash2, both expert grouping thresholds at 4, and the shared attention fixup. Only the AllReduce writeback path varied. The token IDs and draft acceptance (5,937/9,015) matched across all three paths.

| Captured BF16 path at the hyper-connection site | Median from collective start to next RMS norm | 90th percentile |
|---|---:|---:|
| Unfused collective, sigmoid, scale and HC post | 18.18 us | 19.58 us |
| Original fused HC post | 18.98 us | 20.64 us |
| Vectorized fused HC post | 13.02 us | 14.78 us |

The vectorized epilogue handles aligned residual and output rows in four-float operations, sharing the lane's row calculation and gate broadcasts across each wire vector. It preserves the existing BF16 rounding and peer signaling. Unaligned rows use the scalar epilogue. CUDA scheduler and replay tests passed. The reports and comparison scripts are under `%TEMP%\llama-ampere-live-profile-20261207`.

The unprofiled long-decode comparison used vector / scalar / scalar / vector order with AllReduce fusion on in all four runs. Decode averaged 116.69 vs. 115.09 tok/s (+1.39%) with identical tokens and acceptance. Mean host CPU during decode was 12.4-12.9% for vector and 12.9-13.5% for scalar. Prefill was 1,890-1,916 tok/s for vector and 1,923-1,972 tok/s for scalar amid variable CPU load.

CUDA API correlation links the long waits in the node-level trace to the sequential host graph launches. In the lower-overhead graph-level capture, the median GPU start skew was 0.81 ms among 100 paired graphs that ran at least 5 ms per rank, and only three exceeded 1 ms. This capture still decoded at 105.46 tok/s against 116.69 tok/s unprofiled, so production launch latency remains unmeasured. Dispatch is kept as-is.

### Host graph dispatch without Nsight

Temporary CPU timers measured the same 9,427-token prompt and 8,192-token generation with the vectorized writeback and the same two-GPU loop and DFlash2 settings. Across three timing runs, decode was 116.71-116.96 tok/s, mean host CPU during decode was 12.1-12.9%, and every output token and acceptance count matched the prior unprofiled runs.

In the run that recorded the KV dimension, 6,400 sampled graph pairs took 248 ms total for both host submissions and both stream queries. A warm verifier graph submitted in 23 us at the median and 54 us at p99. These timings measure CPU calls and do not measure inter-device execution skew. The timings do not justify a worker thread for parallel submission on this workload.

The verifier graph was captured 32 times, once at every padded KV length from 9,472 to 17,408 in steps of 256. Prepare and capture took 33.58 ms at the median and 1.10 s in total. First submissions after capture took another 80 ms in total and accounted for the multi-millisecond submission outliers. A larger KV bucket for long-context CUDA graph decode could reduce recapture frequency at the cost of more masked attention work. Benchmark that trade-off with the same long workload before changing the bucket. Timings and scripts are under `%TEMP%\llama-ampere-dispatch-20261207`. The temporary probes were removed.

### KV bucket and CUDA graph preparation

- Qwen4 tensor split defaults to 512-token KV buckets. Set `LLAMA_QWEN4_KV_BUCKET=256` to restore the previous extent. In single-sequence runs, the indexer's pooled extent follows the KV bucket while retaining its sentinel slot. Shared draft KV views follow the source cache.
- `GGML_CUDA_META_PARALLEL_CAPTURE=1` prepares the two ranks concurrently for large unified graphs. Both ranks must finish preparation before replay. `GGML_CUDA_META_PREP_STATS=1` with `--log-verbosity 4` reports capture, instantiation, and the caller's wait for deferred preparation.
- `GGML_CUDA_META_PREPARE_WARMUP=1` records the new shape after its first eager pass is queued and prepares those graph executables on the host in the background. The next compatible replay consumes the prepared pair. The cache joins pending preparation before destroying an entry or checking its captured buffer generations for reuse.
- `LLAMA_QWEN4_KV_LOOKAHEAD=1` selects the next 512-token extent up to 16 occupied cells early so the same warmup path can prepare it before the nominal boundary. This uses the larger masked extent during those steps. It does not build a separate future llama scheduler graph while replaying the smaller extent.
- Standalone Windows `llama-server` now requests Above Normal at startup. `--prio 0` explicitly requests Normal.

Before the pooled indexer was aligned to the KV bucket, the 512-token trial decoded at 126.20-126.48 tok/s versus 116.24 tok/s at 256, with different tokens and speculative acceptance. That intermediate trial still captured 33 large verifier graphs because the indexer changed shape independently. Parallel rank preparation reduced median wall time per large capture from 64.95 ms to 46.38 ms under approximately 68% host CPU load. The final aligned build and long comparison are under `%TEMP%\llama-ampere-buckets-20261207\final`. Full-model measurements of the aligned build and live priority verification were pending at this checkpoint.

### Potential Next Optimizations
1. **Profile captured BF16 AllReduce**: measure its cost per verifier step with fixed input and one-second host CPU samples. If revisiting candidate batching, compare per-row IDs and scores on identical logits before rerunning generation throughput.
2. **Verify the performance of the MTP cache with graph-owned Meta views**: track draft-round latency and scheduler reallocations independently of output and acceptance changes. The cache remains experimental.
3. **Mixed-type routed+shared expert fusion**: investigate `Q4_K` routed + `Q8_0` shared expert fusion in `fusion.cu` only if profiling shows `ffn_shexp` is a top residual bottleneck.
4. **Pre-PR cleanup**: remove `WORK_ORDER_TENSOR_PARALLEL.md` before opening any upstream PR.

---

## 1. Repository, Branch, and Workspace Rules

- **Workspace**: `d:\DeepThought\Projects\llama.cpp`
- **Target Branch**: `cuda-allreduce-p2p` on the `zcomputerwiz/llama.cpp` fork.
- **Base Commit (`2dd84fe3e`)**:
  All validated DFlash / DMTP / Meta backend / WO-2 / WO-3 / WO-4 / WO-5 optimizations are committed at `2dd84fe3e` on `cuda-allreduce-p2p`. Branch from or work directly on top of `2dd84fe3e` and preserve those changes.
- **Repository Rules (`AGENTS.md`)**:
  - Ask the user for confirmation before `git commit`, `git push`, or PR/issue creation.
  - Keep code and comments strictly ASCII (no unicode dashes or arrows; use `-`, `->`, `...`).
  - Keep code comments concise (1-2 lines), explaining non-obvious invariants only.
  - Exclude this fork handoff from upstream PRs.

---

## 2. Build, Test, and Benchmark Environment

- **Hardware**: 2x NVIDIA GeForce RTX 3090 (24 GiB each, `sm_86`, Windows WDDM, direct GPU<->GPU P2P enabled via `ggml_cuda_ar_pipeline_init`).
- **Build Directory**: `d:\DeepThought\Projects\llama.cpp\build-p2p` (Ninja + MSVC 2022)
- **Incremental Build Command**:
  ```powershell
  cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cmake --build d:\DeepThought\Projects\llama.cpp\build-p2p --target llama-cli llama-server test-backend-sched --parallel'
  ```
- **Unit Test Command** (baseline = 448/448):
  ```powershell
  d:\DeepThought\Projects\llama.cpp\build-p2p\bin\test-backend-sched.exe -v
  ```
- **Safety & Noise Checks Before Benchmarking**:
  - Never run two Qwen4 GPU processes concurrently (~13 GiB VRAM per GPU on 24 GiB cards). Check `nvidia-smi` first.
  - Check host CPU load before running benchmarks (`(Get-CimInstance Win32_Processor).LoadPercentage` should be low; background `vmmemwsl` spikes caused ~9-10% decode variance on `-sm tensor` in prior runs).
  - Always set `$env:CUDA_SCALE_LAUNCH_QUEUES = "4x"` in the benchmark environment.

### Benchmark Suite (`Qwen4-35B-A3B` + `DFlash2` DMTP)

- **Binary**: `d:\DeepThought\Projects\llama.cpp\build-p2p\bin\llama-cli.exe`
- **Target Model (`MODEL`)**:
  `C:\Users\Owner\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`
- **Draft Model (`DRAFT`)**:
  `C:\Users\Owner\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-Q4_K_XL\Qwen4-35B-A3B-DFlash-b8-Q8_0.gguf`
- **Prompt**:
  `"Write a complete, self-contained C++20 implementation of a lock-free SPSC ring buffer with unit tests."`
- **Common Base Args**:
  `-m <MODEL> -c 32768 -ngl 999 -fa 1 -t 4 -ctk q4_0 -ctv q8_0 -b 2048 -ub 2048 --perf -lv 4 -st --simple-io --no-display-prompt --seed 42 -p "<PROMPT>"`
- **5 Benchmark Cases**:
  1. `tensor_n4_greedy`: `-n 512 --reasoning off --temp 0 -sm tensor --backend-sampling -md <DRAFT> --spec-type draft-dflash2 --spec-draft-n-max 4`
  2. `tensor_n7_greedy`: same with `--spec-draft-n-max 7`
  3. `tensor_n4_prob`: `-n 512 --reasoning off --temp 0.6 --top-p 0.95 --top-k 20 --spec-draft-sampling probabilistic -sm tensor --backend-sampling -md <DRAFT> --spec-type draft-dflash2 --spec-draft-n-max 4`
  4. `tensor_n4_think`: `-n 256 --temp 0 -sm tensor --backend-sampling -md <DRAFT> --spec-type draft-dflash2 --spec-draft-n-max 4`
  5. `layer_n4_devd1` (regression guard): `-n 512 --reasoning off --temp 0 -sm layer --backend-sampling -md <DRAFT> -devd CUDA1 --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-n-ubatch 64`

### Reference Baselines to Preserve / Beat

| Case | Reference Decode (`t/s`) | Reference Prompt (`t/s`) | Expected `#mean acc len` |
| --- | --- | --- | --- |
| `layer_n4_devd1` | `99.46` (`splits=3`) | `44.25` | `3.04` |
| `tensor_n4_greedy` | `100.24` (quiet CPU) | `33.21` - `47.57` | `2.92` |
| `tensor_n7_greedy` | `95.07` (quiet CPU) | `39.19` | `3.17` |
| `tensor_n4_prob` | `95.71` - `98.94` | `46.68` | `3.10` |
| `tensor_n4_think` | `79.21` | `52.58` | `2.82` |

---

## 3. Work Orders (Implement and Verify Sequentially)

Complete, build, unit-test, and benchmark each WO before starting the next. Keep `git diff --check` clean at every step.

---

### WO-1: Split `qwen4exp` Shared Experts and Wire `ggml_backend_meta_graph_optimize`

#### Problem
1. In `src/llama-model.cpp` (`L639-L647`), `ffn_up_shexp`, `ffn_gate_shexp`, and `ffn_down_shexp` are only split across GPUs for `is_dsv4 || is_glm5_next`. For `LLM_ARCH_QWEN4EXP`, they stay `GGML_BACKEND_SPLIT_AXIS_MIRRORED`, causing both GPUs to redundantly store and compute 100% of the shared experts on all 41 layers, and blocking `ggml_cuda_match_shared_expert` (`ggml/src/ggml-cuda/fusion.cu:224-225`) due to mismatched `ne[1]`.
2. In `ggml/src/ggml-backend-meta.cpp` (`L3071-L3074`), `graph_optimize` is `nullptr`. Because `ggml_backend_sched_alloc_graph` never calls `ggml_cuda_fusion_add_alloc_deps` (`ggml/src/ggml-cuda/fusion.cu:2485-2603`) on `Meta()` graphs, memory-aliasing constraints required by key CUDA MoE fusions are missing:
   - Top-K MoE router fusion (`SOFT_MAX -> ARGSORT -> GET_ROWS -> SUM_ROWS -> DIV`)
   - MoE weighted reduction fusion (`MUL + 8x VIEW + 7x ADD`)
   - Fused `gate`/`up`/`GLU` MMQ
   - Fused routed + shared expert `mul_mat_vec_q` (`fusion.cu:1966-1984`, `L2500-L2519`)

#### Implementation Tasks
1. **Split `qwen4exp` shared experts** in `src/llama-model.cpp` (`L639-L647`):
   - Include `ud->model->arch == LLM_ARCH_QWEN4EXP` alongside `is_dsv4 || is_glm5_next` for `pattern_ffn_up_shexp_weight` (`SPLIT_AXIS_1` aligned with `ffn_down_shexp.weight`), `pattern_ffn_gate_shexp_weight` (`SPLIT_AXIS_1`), and `pattern_ffn_down_shexp_weight` (`SPLIT_AXIS_0`).
   - Verify `qwen4exp`'s `ffn_gate_inp_shexp` remains `MIRRORED` and verify `get_i_delayed` (`ggml/src/ggml-backend-meta.cpp:2545-L2597`) still skips the mirrored `shared_gate` + `sigmoid`, absorbs `MUL(ffn_shexp, shared_gate)`, and merges `AllReduce(moe_out) + AllReduce(ffn_shexp_gated)` into one AllReduce (0 new splits).
2. **Implement `ggml_backend_meta_graph_optimize`** in `ggml/src/ggml-backend-meta.cpp`:
   - Map Meta graph nodes to simple backend subgraphs (or run simple backend `graph_optimize` callbacks over simple graphs/views) and translate `add_alloc_dep(user_data, simple_src, simple_dst)` calls back onto the parent Meta tensors in `cgraph` via `params->add_alloc_dep`.
   - Handle `std::rotate` in `fusion.cu:2512` (routed+shared expert grouping) carefully: either apply consistent node reordering back onto `cgraph` BEFORE `get_i_delayed` runs, or ensure reordering does not desynchronize `cgraph->nodes[i]` vs `bcj.nodes[i]` or break `get_i_delayed` matching.

#### Acceptance Criteria
- `sched_reserve: graph: ... splits` on `ctx_tgt` stays unchanged (`splits = 2`, 0 extra AllReduces).
- CUDA MoE fusions (`topk_moe`, `moe_weighted_reduction`, gate/up GLU, routed+shared `mul_mat_vec_q`) fire on `-sm tensor`.
- `test-backend-sched.exe -v` passes 100%, `#mean acc len` matches baseline, and decode speed improves over baseline.

---

### WO-2: Micro-Optimize P2P `ggml_cuda_ar_kernel` (`ggml/src/ggml-cuda/allreduce.cu`)

#### Problem
Each target forward pass executes ~80 chunked AllReduce kernel launches (`L109-L202`) plus 2 in MTP:
1. `ggml_cuda_ar_kernel` issues 3x `__threadfence_system()` per call (`L151`, `L162`, `L179`) alongside `volatile` stores/loads on `arrival_mine` / `arrival_other`.
2. For small tensors (`tg` verify uses `5 * 2048` floats = `20 KB` BF16 -> `<= 2` 16B vectors per thread across `3` blocks), Phase 1 loads `sendbuf`, casts to `T_wire`, and discards the registers; Phase 3 then reloads `sendbuf` and repeats the cast to `T_wire`.

#### Implementation Tasks
1. **PTX System-Scope Release/Acquire Signaling (`sm_70+`)** in `ggml/src/ggml-cuda/allreduce.cu` (`L62-L67`, `L150-L180`):
   - On `__CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA` (non-HIP), replace the `volatile` store + `__threadfence_system()` in `ggml_cuda_ar_signal_set` (`L161-L162`) with `st.release.sys.global.b32` (after the Phase 1 `__threadfence_system()`/`__syncthreads()`, or verify whether Phase 1 `host_mine` writes require keeping the first `__threadfence_system()` before `st.release.sys`). Keep the first `__threadfence_system()` if needed for CTA-wide visibility before thread 0 signals, and use `ld.acquire.sys.global.b32` in the spin loop (`L164`) so the post-loop `__threadfence_system()` (`L179`) can be removed cleanly.
   - Keep HIP (`GGML_USE_HIP`) and older arch paths intact.
2. **Small-Tensor Register Caching Fast Path** in `ggml_cuda_ar_kernel`:
   - When `count_vec <= gnt` (single-vector-per-thread regime covering decode/verify batches up to small `T`), cache the Phase 1 `T_wire wire[ELEMS_PER_VEC]` registers across Phase 2 so Phase 3 reads `d_low` directly from registers instead of reloading `sendbuf` and re-casting.

#### Acceptance Criteria
- Both GPUs produce bit-identical results (greedy tokens and `#mean acc len` unchanged).
- `test-backend-sched.exe -v` passes.
- Measurable reduction in `ctx_tgt` decode/verify step time under `-sm tensor`.

---

### WO-3: Async Device Handoff for DMTP `t1_hidden` + Draft `n_ubatch` Sizing

#### Problem
In `common/speculative.cpp` (`common_speculative_impl_draft_dmtp::draft`, `L2770-L2840`):
1. `mtp->get_t1_hidden(seq_id)` (`L2799`) reads `2048` floats D2H from `ctx_mtp` into CPU `block_state` (`L2821-L2827`), and `llama_process(ctx_dft, ...)` copies `block_state` H2D to `ctx_dft` (`CUDA0`) on every draft step, inserting a GPU->CPU->GPU sync between Stage 1 (`ctx_mtp`) and Stage 2 (`ctx_dft`).
2. Under `-sm tensor`, `ctx_dft` currently runs with `n_ubatch = 2048` (reserving `422.13 MiB` `CUDA0` + `160.10 MiB` `CUDA_Host` compute buffers vs `13.00 MiB` + `5.28 MiB` at `n_ubatch = 64`).

#### Implementation Tasks
1. **Device-to-Device `t1_hidden` Handoff (`src/llama-context.h`, `src/llama-context.cpp`, `common/speculative.cpp`)**:
   - Mirror the existing `h_nextn_dev` / `layer_inp_dev` pattern in `src/llama-context.cpp` (with `_simple` Meta event sync/record so `ctx_mtp` running on `Meta(CUDA0, CUDA1)` hands the `CUDA0`-resident slice/mirrored `t1_hidden` tensor directly into `ctx_dft`'s input slot for `i == 1` on `CUDA0` without touching host memory).
   - Keep a zero-filled device slice or skip H2D upload for `i != 1` (currently `block_state` zero-pads unused rows on CPU and uploads `8 * 2048 * 4` bytes = `64 KB` every draft step).
2. **Draft `n_ubatch` Sizing**:
   - Inspect why `-sm tensor` did not use `n_ubatch = 64` for `ctx_dft` (DFlash2 draft block size is 8; in `common/speculative.cpp` or DMTP setup, check if `ctx_dft` can safely cap `n_ubatch` to e.g. `max(64, n_parallel * block_size)` when `--spec-draft-n-ubatch` is unset, or benchmark with `--spec-draft-n-ubatch 64`).

#### Acceptance Criteria
- DMTP `dur(g)` in `-sm tensor` drops toward `-sm layer`'s `6.81 ms/call`.
- `ctx_dft` compute/host buffer footprint drops cleanly with no acceptance-rate change (`#mean acc len` exact match).

---

### WO-4: Split `output.weight` (`SPLIT_AXIS_1`) with Distributed GPU Top-K Sampling

#### Problem
Commit `6aa603c40` switched `output.weight` and `output.bias` in `src/llama-model.cpp` (`L745-L755`, `L1152-L1163`) from `SPLIT_AXIS_1` to `SPLIT_AXIS_NONE` so `--backend-sampling` could run on `CUDA0`. As a result, `CUDA1` is completely idle during the `248,320 x 2048` LM-head projection for all 5 verify tokens in `ctx_tgt` and in `ctx_mtp`.

#### Implementation Tasks
1. **Restore Vocab-Sharded LM Head for `-sm tensor`** in `src/llama-model.cpp` (when `SPLIT_AXIS_1` is compatible with the architecture / sampling mode).
   - Check interaction with `src/models/dflash.cpp` (`unwrap_shared_meta_tensor` assumes single-device `simple_tensor` when `ctx_dft` runs on `CUDA0` and shares target `output.weight` or `token_embd.weight` — keep `dflash` working cleanly if `output.weight` is split, either by unwrapping/reconstructing or running a shared projection helper).
2. **Distributed Two-Stage GPU Backend Sampling** (`src/llama-context.cpp`, `src/llama-sampler.cpp`, `ggml/src/ggml-backend-meta.cpp` / `ggml/src/ggml-cuda/`):
   - When `output.weight` is `SPLIT_AXIS_1` across `N` GPUs and backend sampling uses Top-K (`top_k > 0`) or greedy (`argmax`), run local per-shard Top-K / argmax on each GPU's logit slice, keeping the `(value, global_token_id)` candidate pairs (`N * k` entries, e.g. `40` floats + `40` ints = `320 B/token` for `top_k = 20`, `2` GPUs).
   - Gather the `N * k` candidates onto the primary sampling GPU and run the rest of the sampler chain (`temp`, `top_p`, `min_p` if approximate or fallback, `dist`).
   - Retain a clean automatic fallback (or full gather / `SPLIT_AXIS_NONE` mode) for samplers requiring exact full-vocabulary statistics when `top_k <= 0` (`typical`, unconstrained `min_p`, `mirostat`, grammar constraints, or `logits` output requests). Apply `logit_bias` on each shard (or before local Top-K).

#### Acceptance Criteria
- Both `CUDA0` and `CUDA1` execute 50% of `output.weight` in `ctx_tgt` and `ctx_mtp` with `--backend-sampling` enabled (both greedy and `top_k=20` probabilistic).
- `dflash2` DMTP draft + verify work identically without regressions in `-sm layer` or `-sm tensor`.

---

### WO-5: Unified Per-GPU CUDA Graph Capture Across AllReduces + Stable Graph Keys

#### Problem
1. `ggml_backend_meta_graph_compute` (`ggml/src/ggml-backend-meta.cpp:2855-L2884`) splits Qwen4-35B-A3B into ~81 subgraphs separated by ~80 AllReduces and executes a host loop calling `ggml_backend_graph_compute_async` (~162 CUDA graph launches + ~160 separate `ggml_cuda_ar_kernel` launches = **~320 Windows WDDM host submissions per target forward pass**, vs 2 in `-sm layer`). This makes `-sm tensor` require `CUDA_SCALE_LAUNCH_QUEUES=4x` and suffer severe latency jitter whenever host CPU is busy.
2. In `ggml_backend_meta_graph_compute` (`ggml-backend-meta.cpp:2409`), `stc_compute_index_next = stc_compute_index ^ 1` allocates new simple tensor wrappers every rebuild, changing `cgraph->nodes[0]` (`ggml_cuda_graph_get_key` at `ggml-cuda.cu:3133-3135`) and forcing `ggml_backend_cuda_graph_compute` (`ggml-cuda.cu:3550-3575`) to re-warmup and re-capture CUDA graphs unnecessarily.

#### Implementation Tasks
1. **Eliminate Host-Varying Kernel Args in `ggml_cuda_ar_kernel`** (`ggml/src/ggml-cuda/allreduce.cu`):
   - `token` and `slot = call_count % 2` currently vary on the host across calls, blocking static CUDA graph capture.
   - Give each AR site in a captured graph its own staging buffer / arrival slice (or per-graph-site monotonic `int * token_dev` in device memory incremented inside the kernel, deriving `slot = token & 1` on device) so kernel parameters are 100% invariant across graph replays.
   - Handle the `peer_ok == true` chunked path first (`<= 1 MB` per call covers all `tg` / verify AllReduces in Qwen4), leaving a clean non-captured fallback if `use_copy_engine` or dynamic multi-chunking is needed.
2. **Capture Subgraphs + AllReduces in Unified Per-GPU CUDA Graphs** (`ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`):
   - Allow `ggml_backend_cuda_graph_compute` (or a dedicated Meta<->CUDA capture/launch hook) to keep CUDA stream capture open across the ~81 subgraphs and ~80 in-stream `ggml_cuda_ar_kernel` calls, yielding 1 (or chunked-512) executable CUDA Graph(s) per GPU per forward pass.
   - Ensure initial stream capture warmup completes cleanly without deadlocking between the two GPUs' spin-wait kernels (first warmup run executes directly; subsequent capture/replay launches both GPUs' streams before host sync).
3. **Stabilize Meta Simple-Tensor Keys Across Rebuilds**:
   - Prevent `stc_compute_index` flip-flopping from invalidating `ggml_cuda_graph_get_key` (`cgraph->nodes[0]`) when the underlying Meta graph structure is unchanged or during alternating context calls.

#### Acceptance Criteria
- `GGML_CUDA_GRAPH_DEBUG=1` confirms unified CUDA graph capture & reuse across AllReduce boundaries without per-step re-warmup.
- Host submission count drops by >10x, eliminating sensitivity to `vmmemwsl` / host CPU spikes and improving `-sm tensor` decode throughput above `-sm layer`.
- `test-backend-sched.exe -v` passes 100%, all 5 DMTP benchmark cases pass with unchanged acceptance rates.
