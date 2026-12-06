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
- **DFlash2 verifier candidate batching**: The first prototype bypassed the batch with `--ignore-eos` because that option adds a logit bias. The revised prototype applied the shared bias and kept per-row top-k kernels. It reduced captured FP32 AllReduce launches from 5732 to 1462 at depth 7. At depth 4 it reached 119.83 and 125.30 tok/s vs 110.37 for the control, with 38.5-52.9% mean host CPU. It changed generated text and shifted draft acceptance from 695/1310 to 727/1182. Treat these as different decode workloads. The experiment is saved in `%TEMP%\llama-dflash2-batched-candidates.patch`. Resolve the output divergence before retrying it.
- **WO-1 (`ggml_backend_meta_graph_optimize` + `qwen4exp` shared-expert split)**: Qwen4 `blk.0..39` uses `Q4_K` routed experts vs `Q8_0` shared experts, blocking `ggml_cuda_match_shared_expert` on 40/41 layers. `gopt_shexp` regressed (`nd 88.4-88.6 t/s`, `n4 114.6-115.6 t/s`), and `gopt_only` regressed per-step latency (`nd +4.2%`, `n4 +5.7%` ms/step) despite shifting greedy `acc` (`2.92 -> 3.15`). Reverted.
- **Target 2 (`Meta` `plan_cache` + multi-slot `stc_compute` + CUDA `unified_by_uid`)**: tested on `72c959763`; did not beat `72c959763` on `n4_greedy` (`dur(g) 970..1010 ms` vs `968.8 ms`) and still logged `15` `ctx_mtp` reallocs on `n7`. Reverted.

### Potential Next Optimizations
1. **Profile captured BF16 AllReduce**: measure its cost per verifier step with fixed input and one-second host CPU samples. If revisiting candidate batching, compare per-row IDs and scores on identical logits before rerunning generation throughput.
2. **Re-evaluate `ctx_mtp` multi-graph caching (Target 2 variant) on top of `2dd84fe3e`**: `ctx_mtp` (`nodes = 222`, `11 MiB`) still logs `7-10` small-context `sched_graph_realloc`s because `gf_cache_enabled` gates on `(!has_meta || model.arch == LLM_ARCH_DFLASH)`.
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
