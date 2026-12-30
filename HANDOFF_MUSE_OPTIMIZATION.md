# Handoff: Muse Glimmer 1.5 30B optimization (dual RTX 3090, `-sm tensor`, DFlash2 n_max=15)

Repo: `D:\DeepThought\Projects\llama.cpp`, branch `cuda-allreduce-p2p-loop`, `HEAD 5b92e4fd9` (pushed to `origin`).
Status as of 2026-12-24 10:20 local: P1/P2A/P2B-4 (`4509ea983`), `mmq-few` split-K `Q4_K` (`350b8fa6e`), 16-slot DFlash2 draft tree verifier + Model 1B MLP (`83ef208b4`), optional `>=5`-gram bypass (`81b723833`), `ft600-q8_0` MLP recalibration (`0d4cafc03`), packed `m16n8k32` `Q2_K` `mmq-few` kernel + `qat-q4q8` MLP recalibration (`cd36dbc92`), zero-alloc stack `frontier[64]` in `build_draft_tree_from_lattice` (`d8ebe8442`), and vectorized `uint4` BF16 peer allreduce add kernel (`5b92e4fd9`) are all committed, pushed, and built in `build-p2p\bin\llama-server.exe`.

Build: `scratch\build_p2p.cmd` (in the Antigravity brain dir `...\bafdabc8-8e70-4baf-bde7-fd02e9acffce\scratch\`). It builds `llama-server`, `test-arg-parser`, `test-dflash-greedy`, `test-backend-sched`, `test-backend-ops` into `build-p2p\bin`.
Bench: `python scratch\bench_muse_long_p2p_opt.py unprofiled-swa-f16` (116K prompt, 8192 tokens out). Trace variant: `trace-swa-f16` (nsys). Output in `scratch\muse_bench_out\`.

## Changes in the working tree

### P1: native Q4_0/Q8_0 KV in the MMA flash attention (DONE, VERIFIED)
- Files: `ggml/src/ggml-cuda/fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, `template-instances/generate_cu_files.py`, plus 32 new `fattn-mma-f16-instance-{tk}-{tv}-dkq128-dv128-ncols_{8,16,32,64}.cu`.
- Loads quantized K/V tiles straight into shared memory (DKQ=128, DV=128, `Q->ne[1] <= 32`). Removes the `to_fp16` KV conversion at decode (371 ms -> 0 ms in a 5 s trace). Full-layer FA + dequant time -23.3%.
- Gated to `Q->ne[1] <= 32` because prefill got slower with per-tile dequant. Env toggle `GGML_CUDA_FA_MMA_QKV=0` disables it.
- Verified: `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` 4675/4675 (rerun after the latest changes, still passing); token hash and acceptance identical with toggle on/off.

### P2A: 1024-token KV bucket for Muse + host fast paths (DONE, VERIFIED)
- `src/llama-kv-cache.cpp`: `get_kv_bucket_size()` uses 1024 for `LLM_ARCH_MUSE_GLIMMER` under tensor split with `get_size() >= 128K`. Single-ubatch fast path in `prepare()`. `thread_local` `seq_idxs` and coalesced `causal_pos` memcpy.
- Result: decode graph captures 32 -> 8, max GPU idle gap 26.5 ms -> 1.20 ms, decode 91.74 -> 99.85 t/s (at matched host CPU load, run 131253).

### P2B-4 (NEW, this session): host/GPU overlap. Status: UNVERIFIED
All items below compile; unit and op tests passed; the end-to-end benchmark has not yet passed on them.

1. **Async DFlash2 draft + target verify prep** (the main item).
   - `src/llama-ext.h`, `src/llama-context.{h,cpp}`: `llama_decode_dflash_greedy_n_start/_finish` split the old blocking call. `llama_decode_prepare(ctx, batch)` builds the target ubatch, KV slots, masks, graph and `set_inputs` while the draft runs. `llama_decode_launch(ctx, tokens, n)` patches the 16 token IDs and launches. `process_ubatch` got a `compute` flag.
   - `common/speculative.{h,cpp}`: `common_speculative_draft_async_start/_finish`, `draft_async_start/_finish` on the DFlash2 impl, shared helpers `build_draft_batch`, `finish_draft_block`, `common_speculative_finalize_draft`.
   - `tools/server/server-context.cpp`: when 1 slot, 1 drafting slot, partial seq_rm on both contexts, no loop-prefill tail, the draft is launched async, the target batch is built with placeholder draft tokens (`handle_last_sampled_token(batch, defer=true)`), prepared, then the draft is joined, the real IDs are patched in, and `llama_decode_launch` runs.
   - Expected win: hides the ~480 us `draft -> verify` host path and part of the ~310 us `target -> draft` path (about 85 ms and 37 ms per 5 s in trace 131551).
   - **First run crashed**: `GGML_ASSERT(slot.spec_draft.size() == draft_async_n)` at `server-context.cpp:4312`. Cause: the placeholder vector was not cleared before `finish_draft_block` appended the real IDs (so size doubled), and `dp.n_max < params.n_max` (draft truncated near context end) was not guarded. Fixed in `common/speculative.cpp` (`dparams[0].result->clear()` in `draft_async_finish`; async refused when `dp.n_max > 0 && dp.n_max < params.n_max`). Rebuilt. **The re-run is in progress.**
   - Risks to check: token hash must equal the previous run (`734880b0...` for run 131253, same seed) and `draft_n_accepted` must match (6029 / 32415). The `decode_launch` path skips parts of `decode()` (h_nextn device buffer, shadow check, output reorder); `decode_prepare` bails out (returns false) for those cases, but this was reasoned, not tested. If hash differs, disable the async path first (it is isolated behind `can_overlap_draft` in `server-context.cpp` around line 4638).
2. **Staging buffer** (`ggml/src/ggml-cuda/common.cuh`): `H2D_STAGE_CHUNK_BYTES` 512K -> 2M, `H2D_STAGE_MAX_COPY` 256K -> 1M so the 467 KB `causal_pos` upload is staged (was a pageable cudaMemcpyAsync, ~40 us plus a sync-like cost).
3. **GPU-side SWA mask** (`ggml/src/ggml-cuda/internal-ops.cu`, `src/llama-graph.cpp`, `src/llama-kv-cache.cpp`): `--muse-causal-mask` now also builds the SWA mask on the GPU (`causal_mask_f16` takes `n_swa` via op_params). The SWA path is used when swa n_kv >= 1024 and ubatch >= 8. Replaces the 73728 B mask upload per round. **Needs a numerical check** (hash parity) and a prefill check since ubatch 2048 also takes this path with `--muse-causal-mask`.

## Verification status

| Check | Result |
|---|---|
| `test-arg-parser`, `test-dflash-greedy`, `test-backend-sched` | pass |
| `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` | 4675/4675 pass |
| 116K benchmark with P2B-4 (run 135844, 79% CPU) | **parity pass**: tokens_sha256 `734880b0...`, 6029/32415, prefill 1,692.9 t/s, decode 98.17 t/s |
| 116K nsys trace with P2B-4 (run 144946, 21.8% CPU) | **pass**: prefill 1,718.3 t/s, decode **103.66 t/s**, GPU active **84.32%** (was 81.25%), `draft->verify` gap 84.21 -> **4.11 ms/5s (-95.5%)**, `target->draft` gap 37.00 -> **16.69 ms/5s (-55%)** |
| 116K unprofiled with P2B-4 (run 145310, 16.6% CPU) | **pass (new peak)**: prefill **1,728.4 t/s**, decode **107.41 t/s** (`9.31 ms/tok`, `35.29 ms/round`), tokens_sha256 `734880b0...`, 6029/32415, all 3 needles |
| 1-token no-draft peak (short 29-tok ctx, 1024 out, `-c 8192`) | **56.55 t/s** (`17.68 ms/tok`, `draft_n=0`) |

Both P2B-4 wins are now confirmed on quiet CPU: async draft overlap eliminated 95.5% of the `draft -> verifier` gap (`84.2 -> 4.1 ms/5s`), cut total gaps `>= 500 us` by 83.3% (`252.1 -> 42.1 ms/5s`), and drove decode to **107.41 t/s** (up from 100.6 t/s peak). The #1 remaining gap is `M:73728B_k1 -> K:k_get_rows_kq` (`68.23 ms/5s`, med `466.8 us`, WDDM `cudaGraphLaunch`). On GPU kernels (`144946`), `mul_mat_q_few` is **57.1%** (`2,289.6 ms`, `62,573x`, `36.6 us` avg) and `flash_attn_ext_f16` is **17.4%** (`698.7 ms`, `7,688x`, `90.9 us` avg). Note: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` is **100% uniform `Q4_K`** (418 `q4_K` + 313 `f32` tensors).

Reference baseline (P1 + P2A, run 131253): prefill 1,670 t/s, decode 99.85 t/s, 6029/32415 accepted, tokens_sha256 `734880b078076d4efda0802026b2c33767d69faa7f4d8751dc8b7967702cbdc9`. Host CPU was 53-71% busy from Taskmgr/MSIAfterburner/iCUE/GPU-Z during these runs; close them for clean numbers (they inflate serial host gaps).

## Open / Recent Work: `mmq-few.cu` Small-M `Q4_K` Split-K (UNCOMMITTED)

`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` is **100% uniform `Q4_K`** (418 `q4_K` + 313 `f32` tensors). Profiling `144946` showed:
- `mul_mat_q_few` = **57.1%** of Device 0 GPU time (`2,289.6 ms`, `62,573x`).
- `output` (`grid=3157`, 378 MB) hits **755 GB/s** and `ffn_down` (`grid=208`, 37.4 MB) hits **532-757 GB/s** (already near 3090 HBM2e peak, so Sneo's FP16 MMA rewrite for `Q4_K` won't double them).
- `wk`/`wv` (`128 x 6656`, `grid=8`, 0.48 MB) ran at only **48 GB/s** (`9.9-10.2 us`, **139.1 ms/5s**, 8 CTAs on 82 SMs).

Implemented `mul_mat_q_few_split_k` + `mul_mat_q_few_split_k_reduce` in `ggml/src/ggml-cuda/mmq-few.cu` (env `GGML_CUDA_MMQ_FEW_SPLIT_K`, default ON on `sm_86`, `ne01 <= 512`, `ncg == 2`, `!ids && !fusion`):

| Variant | `split_k` | `reduce` | Total / call | Trace `ms/round` |
|---|---:|---:|---:|---:|
| Original 8-CTA (`144946`, 21.8% CPU) | - | - | 9.9 us | 36.56 ms |
| **1-unit 2-kernel (`150517`, 22.6% CPU)** | **3.6 us** | **2.9 us** | **6.5 us (-34%)** | **36.03 ms (-0.53 ms)** |
| 2-unit 2-kernel (`151338`, 26.2% CPU) | 4.4 us | 2.4 us | 6.8 us (-31%) | 36.19 ms (-0.37 ms) |
| Single-kernel `__threadfence` last-CTA (`150930`) | 13.7 us | - | 13.7 us | - |

Note: `150517` showed 96.3 t/s raw (trace) / 98.0 t/s (`150219`, unprofiled) vs 107.41 t/s (`145310`) only because the ascending-order reduction shifted FP rounding and changed the greedy trajectory to 5,828/35,409 accepted vs 6,029/32,415. Normalized per round, 1-unit `split_k + reduce` is **-0.53 ms/round faster** at matched CPU load.

Also checked:
- Muse Glimmer 1.5 has **no shipped MTP head** (snapshot dir only has target GGUF, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, and `mmproj-*`).
- Dual-GPU simultaneous separate verifier trees would require duplicating 17.6 GB onto each 24 GB card (fits only ~16-32K context). At 116K context, a **single merged draft tree (Sneo Item A)** under `-sm tensor` is strictly better.

## High-ROI items still open (ordered)

1. **Finish verifying P2B-4** (above). Check parity, then a trace run (`trace-swa-f16`, `analyze_gaps.py`, `inspect_131551.py`) to confirm the `M:60B_k2 -> M:64B_k1` and `K:k_set_rows -> M:64B_k1` gaps shrank.
2. **WDDM `cudaGraphLaunch` latency** (~410-750 us per launch, 84 ms / 5 s). Partly nsys `--cuda-graph-trace=node` overhead; compare the unprofiled wall time before spending effort. Options: fewer graph launches per round (merge verify sub-graphs), or launch the next graph earlier (already partly done by overlap in item 1).
3. **Overlap the `target -> draft` side**: after the verify, `post_decode` (accept, `token_to_piece`, `seq_rm`, draft batch build) runs serially before the draft launches (~310 us). Move draft-batch build and the KV `seq_rm` ahead, or run `common_token_to_piece`/streaming output on a worker thread.
4. **Avoid the second small-copy storm**: the verify graph does ~25 small `cudaMemcpyAsync` calls in the host gap (inputs for both devices, 64 B / 128 B each). Coalesce into one staged upload per device (Meta `set_tensor_async` splits per backend).
5. **Ideas from Sneo** (`oscarsantanaarias/Sneo`, reviewed this session; gains are real but their benchmarks are short-context, no-thinking, fitted to their own text):
   - verify draft *trees*, not only a 15-token chain (DFlash2 already produces top-16 per position);
   - single unpack of quantized weights to FP16, then `mma` for 8-16 verify rows (our MMQ path unpacks per tile);
   - run the draft KV absorption inside the verify graph (no host round trip).
6. Backlog: `LLAMA_QWEN4_KV_BUCKET=2048` experiment (fewer captures), `--muse-verifier adaptive` + `--muse-graph-cache` re-check on top of P1, trace the first 5 s of prefill for the 1,670 t/s ceiling.

## Sneo findings detail (repo `oscarsantanaarias/Sneo`, MIT; local copies of the files are in `scratch\sneo_ref\`)

Caveat first: their headline numbers (Muse 225 t/s) are short prompt (41 tokens), no thinking, up to 700 tokens out, temperature 1, and the draft tree scorer was fitted on their own benchmark text. At a 25K prompt they report 156-169 t/s. Their fastest Muse file is a uniform `Q4_K` INT4 quant; on `UD-Q5_K_M` they get 124 t/s. Treat the gains as real kernel work but not directly comparable to our 116K run. They also default `fastRouting` (skips MoE experts) on Qwen, which changes output; not relevant to Muse (dense).

**High-ROI item A: verify draft trees, not just a chain** (`src/drafttree.h`, `DraftPlanner::build/choose`; masks consumed in `src/muse.h` `museLook` ~L1027).
- Each node grows the branch with the highest expected value, using a tiny MLP (`draftOddsTable`, 15 inputs, 32 hidden, 4 heads) plus an n-gram vote over the context (`DraftEcho`, pair index, quadratic-length weighting).
- Verification keeps exact sampling: one child per node is drawn by the draft probability and accepted with `min(1, p/q)`; the rest follow only if the model picks them. Tree size grows in steps of 8 rows.
- Needs from us: a tree-mask path in attention (ancestor bitmask per row; we already pass a custom mask, so extend `causal_pos`/mask build), a planner using the DFlash2 top-16 x 15 lattice we already compute, and tree-aware accept logic in `common_sampler_sample_and_accept_n`. Largest effort of the items; biggest acceptance upside on code/JSON.

**High-ROI item B: cheaper multi-row verify kernels** (`src/nvtile.h` `nvTile`, `src/muse.h` `museMeet`/`museMmaCore`).
- Open each quantized weight once to FP16 (or INT4 for uniform Q4_K), then `mma.sync m16n8k16 f16` (or `m16n8k64 s4`) across all 4-8 verify tokens, so verifying 8 tokens costs about 2x one token (their IQ3_S number: 16.0 ms vs 7.4 ms).
- For us: check how our `mul_mat_q_few` handles ubatch 8/16 (it showed ~210 us for the large MMQ in trace 131551) and whether a single-unpack FP16 MMA kernel for Q4_K at n=8..16 is faster. Profile first (`analyze_fa_trace.py`), since weights are Q4_K_XL mixed, not uniform.

Related smaller ideas: run draft KV absorption inside the verify graph (no host round trip; partly what P2B-4 approximates on the host side); draft-head vocabulary pruning to the top 65K tokens (about 37% cheaper draft head, exact after verify; DFlash2 head cost is small for us, so low priority).

## Housekeeping before commit
- Run the `skills/code-review/SKILL.md` checklist on the final diff (ASCII only, no mid-sentence wraps, short comments, check HIP/MUSA `GGML_UNUSED_VARS(offset_h2)` in `fattn-common.cuh`).
- Leave the untracked file `view_src'` alone (pre-existing, not ours).
- Commit message trailer: `Assisted-by: Gemini` (not `Co-authored-by`). Ask the user before `git commit` / `git push` (AGENTS.md rule); the user approved a commit for this batch on 2026-12-23 conditional on the benchmark result.
- Suggested split: commit 1 = P1 + P2A (verified), commit 2 = P2B-4 (after parity passes), so the async path can be reverted alone.
- After pushing, update the Unsloth llama binaries from `build-p2p\bin` (previous requests did this after each push).

## Update (2026-12-24, `HEAD cd36dbc92`)

### Committed and pushed since `4509ea983`
- `350b8fa6e`: `mmq-few.cu` 1-unit split-K `Q4_K` path for small-M (`wk`/`wv` `9.9 -> 6.5 us`, `-34%`).
- `83ef208b4`: 16-slot DFlash2 draft tree verifier + async overlap + calibrated Model 1B MLP (`12 -> 64 -> 32 -> 1`, SiLU; flags `LLAMA_MUSE_DRAFT_TREE`, `LLAMA_MUSE_TREE_MLP`, `LLAMA_MUSE_TREE_TEMP`, `LLAMA_DFLASH_RECORD_CONF`, all default OFF).
- `81b723833`: optional payoff-gated `>=5`-gram exact-copy bypass (`LLAMA_MUSE_NGRAM_BYPASS=1`, default OFF).
- `0d4cafc03`: recalibrated `common/dflash-tree-mlp.h` on 62-prompt `ft600-q8_0` replay (`AUROC=0.9101`, `BCE=0.3699`, `ECE=0.0094`).
- `cd36dbc92`: native `GGML_TYPE_Q2_K` packed `m16n8k32` kernel in `ggml/src/ggml-cuda/mmq-few.cu` (`56/56` `MUL_MAT` tests pass on CUDA0) + recalibrated `common/dflash-tree-mlp.h` on 62-prompt `ft600-qat-mixed-q4q8-imatrix` replay (`8,247` train / `3,289` test rounds: `AUROC=0.9181`, `BCE=0.3525`, `Brier=0.1132`, `ECE=0.0074` vs raw `0.0423`).

### Draft models (`D:\DeepThought\llama-p2p\muse-dflash2-600\`)
- On-policy teacher corpus: 600 docs / 685,862 tokens (`muse-dflash2-pilot` + `muse-dflash2-ext`).
- `stage_ab_600_best.safetensors`: BF16 fine-tune (held-out `mean0..3=0.6846`, `mean0..7=0.5801`).
- `stage_ab_600_qat_best.safetensors`: `Q4_g32` STE QAT (`mean0..3=0.6842`).
- `stage_ab_600_qat_q2_best.safetensors`: `Q2_K`-matched STE QAT (`0.6731 -> 0.6748` `mean0..3`).
- `dflash-muse-ft600-qat-mixed-q4q8-imatrix.gguf` (`1,859.32 MiB`): `Q4_K` FFNs + `Q8_0` rest, on-policy imatrix.
- `dflash-muse-ft600-qat-q2-hybrid-q2q4q8-imatrix.gguf` (`1,473.13 MiB`, `4.46 BPW`): `blk.0.ffn_up.weight` + `blk.1.ffn_gate.weight` at `Q4_K`, remaining 13 FFNs at `Q2_K`, rest `Q8_0` (-90 MB vs Stock `Q4_K_M`).
- `dflash-muse-ft600-qat-q2-mixed-q2q8-imatrix.gguf` (`1,413.71 MiB`, `4.28 BPW`): all 15 FFNs at `Q2_K`, rest `Q8_0`.

### Benchmarks (`LLAMA_MUSE_DRAFT_TREE=1 LLAMA_MUSE_TREE_MLP=1`)
- **Sampled coding A/B (`temp=0.6`, `top_p=0.95`, `seed=42`, 6 prompts, 9,216 tokens):**
  - `q2qat-hybrid` (`1.47 GB`): **113.2 t/s**, **2,276 rounds**, **4.05 mean len**, `4.528 ms/round`.
  - Stock `Q4_K_M` (`1.56 GB`): **113.0 t/s**, **2,283 rounds**, **4.04 mean len**, `4.476 ms/round`.
- **Greedy coding A/B (6 prompts, 9,216 tokens):**
  - `q2qat-hybrid`: **125.0 t/s**, **2,178 rounds**, **4.23 mean len**.
  - Stock `Q4_K_M`: **123.1 t/s**, **2,224 rounds**, **4.14 mean len**.
- **116K long-context A/B (`ab_hybrid_vs_stock.json`):**
  - `q2qat-hybrid`: `4.181 ms/round`, `4.34` mean len, `1,886` rounds, 3/3 needles, `107.97 t/s` (`prompt_tps=1,662.1`).
  - Stock `Q4_K_M`: `4.337 ms/round`, `4.24` mean len, `1,930` rounds, 0/3 needles, `114.07 t/s` (`prompt_tps=1,682.3`).
- **5-prompt suite (`ab_hybrid_vs_stock.json`):**
  - `q2qat-hybrid`: `108.9 t/s`, `3,369` rounds, `4.432 ms/round`.
  - Stock `Q4_K_M`: `122.7 t/s`, `3,107` rounds, `4.329 ms/round`.
- Earlier peak before thermal drift: `ft600-qat-mixed-q4q8-imatrix` hit **135.2 t/s / 2,964 rounds** (5-p) and `ft600-q8_0` hit **130.36 t/s** (116K).

### `Q2_K` kernel study on `sm_86` (`q2qat-hybrid`, sampled coding, `2,276` rounds)
| Variant | Avg `draft`/round | vs `cd36dbc92` | Status |
|---|---:|---:|---|
| **`cd36dbc92` packed `m16n8k32` (2x MMA)** | **4.528-4.532 ms** | **best** | **kept & pushed** |
| `D4S16` precomputed `s16` sums | 4.751 ms | +0.223 ms (+4.9%) | reverted |
| `m16n8k16` `mmq-few` | ~4.77 ms | +0.24 ms (+5.4%) | replaced by `cd36dbc92` |
| `176 B` load-time pair repack | 4.823 ms | +0.291 ms (+6.4%) | reverted |
| `dp4a + __shfl_sync` warp shuffles | 5.243 ms | +0.715 ms (+15.8%) | reverted |
| Generic fallback (no `mmq-few` `Q2_K`) | ~5.75 ms | +1.22 ms (+26.9%) | replaced by `cd36dbc92` |

### Remaining high-ROI open items (updated 2026-12-24, `HEAD 5b92e4fd9`)
1. **`mul_mat_q_few<Q4_K>` (`61.0%` of GPU time, including `3.1%` split-K + reduce)** — largest remaining compute lever.
2. **`top_k_radix_*` + `k_argsort_f32_i32` (`5.4%` of GPU time, `~338 ms/5s`)** — small `k=16` radix top-K + sort passes.
3. **Batch `48/round` 4-byte D2H copies in `copy_tensor_async_rows`** (`src/llama-context.cpp:2535-2566`, `6,384` copies in 5s trace).
4. **Windows `event_graph` cross-GPU AR wait** (`36.3 us` gap between `convert_unary_cont_vec4` and `ar_add`, `310.3 ms/5s`; intentionally enabled on `_WIN32` in `bb003e86f` to prevent WDDM spin-wait deadlocks).
5. **`ctx_tgt` <-> `ctx_dft` handoff gaps & `cudaGraphInstantiate` spikes** (`20` instantiates / `19` destroys in 5s steady-state trace, tail gaps `23-70 ms`).
6. **Optional cleanup:** remove scratch `dump_muse_embd.obj`, `dump_muse_teacher.obj`, and `400][` if no longer needed (leave `view_src'` untouched).
7. **Update Unsloth llama binaries** from `build-p2p\bin` when ready.

## Update (2026-12-24, `HEAD 5b92e4fd9`)

### Committed and pushed since `cd36dbc92`
- `d8ebe8442`: zero-allocation stack `frontier[64]` in `build_draft_tree_from_lattice` (`common/speculative.cpp`).
- `5b92e4fd9`: `ggml_cuda_ar_add_f32_bf16_vec8_kernel` in `ggml/src/ggml-cuda/allreduce.cu` (`uint4` `8 x bf16` peer loads, `2 x float4` local read/write, `threads=128`, bit-exact BF16 round-trip rounding with scalar fallback).
  - `ggml_cuda_ar_add_kernel`: `9.666 us` avg / `9.088 us` med (`4.3%`) -> **`9.393 us` avg / `8.800 us` med (`4.1%`)** (`prof-100232-tree-cuda_gpu_kern_sum.csv`).
  - **6-prompt `coding_sampled` (`temp=0.6`, `seed=42`, `9,216` tokens, `q2qat-hybrid`):** `113.2 t/s` -> **`116.9 t/s` (+3.3%)**, exact **`2,276` rounds / `4.05` mean len** parity, `4.522 ms/round` draft (`lru_cache_cpp` `110.5`, `dijkstra_py` `126.9`, `json_parser_py` `135.8`, `rwlock_rust` `100.4`, `b_tree_ts` `115.7`, `regex_nfa_py` `112.1`).

### Steady-state decode profile (`prof-095726-tree-decode.nsys-rep`, `5,156 ms`, `c=16384`, `q2qat-hybrid`)
- **Device utilization:** CUDA0 `65.2%` busy (`1,796.9 ms` idle, `5,663` gaps `>50 us` = `1,236.0 ms`); CUDA1 `55.4%` busy (`2,299.1 ms` idle).
- **CUDA graph coverage:** `99.0%` (`665,217` graphed / `6,155.5 ms` vs `6,182` ungraphed / `64.1 ms`).
- **Top GPU kernels:** `mul_mat_q_few<Q4_K, 2, 2>` `49.6%`, `mul_mat_q_few<Q4_K, 2, 1>` `8.3%`, `ggml_cuda_ar_add_kernel` `4.3%` (`4.1%` after `5b92e4fd9`), `flash_attn_ext_f16` (SWA) `3.2%`, `mul_mat_q_few<Q2_K, 2, 2>` `2.9%`, `top_k_radix_select<256, 8>` `2.6%`, `rms_norm_f32` `4.0%`, `quantize_mmq_few_q8_1` `2.1%`, `mul_mat_q_few<Q8_0, 2, 1>` `2.1%`, `split_k<Q4_K, 2, 1>` + `split_k_reduce` `3.1%`, `k_argsort_f32_i32` `1.5%`, `convert_unary_cont_vec4<f32, bf16>` `1.1%`, `top_k_radix_histogram<256, 8>` `1.0%`.
- **Top GPU idle gaps (CUDA0):** `convert_unary_cont_vec4 -> ar_add` `4,424` gaps / `310.3 ms` (`70.1 us` avg, WDDM `cudaEvent`), `k_set_rows<f32,f32> -> k_get_rows_float/_vec` `133` gaps / `316.9 ms`, `concat_cont -> k_get_rows_kq` `132` gaps / `276.4 ms`, `k_set_rows<f32,f16> -> k_get_rows_kq` `133` gaps / `141.8 ms`.
- **Tiny D2H churn:** `6,384` `4-byte` D2H `cudaMemcpyAsync` calls (`48/round`) from `copy_tensor_async_rows` (`src/llama-context.cpp:2535-2566`).
- **Host timing (`LLAMA_SPEC_HOST_TIMING=1`):** `process_tree` `692-722 us` (91.9%), `commit_verify_tree` `29 us`, `sample` `20 us`, `emit` `11 us`.

### Tested and reverted / rejected since `cd36dbc92`
1. **Rescued `fuse_inject` (`LLAMA_MUSE_FUSE_INJECT=1`, with `ggml_backend_meta_unwrap_tensor(layer_inp_src, ...)` + `max_cache_slots = 18`):** Reverted 7 files to `d8ebe8442`. Even though `draft_ms_round` dropped `-10%` to `-15%` (`4.594 -> 3.906 ms` at 256 tok greedy, `87.1` vs `79.1 t/s`), past 256 tokens `splits = 3` (`nodes = 808`) still reallocated `378x` on `coding_sampled` (`62x` on 1536 greedy) and acceptance dropped (`2,401` vs `2,276` rounds / `97.2 t/s` sampled; `387` vs `365` rounds / `3.96` vs `4.20` mean len / `102.3` vs `111.4 t/s` greedy).
2. **`mul_mat_q_few_split_k_reduce_f4` (`mmq-few.cu`, `float4`, `threads=64`):** Reverted. Measured slightly slower (`3.449 us` vs `3.337 us` avg in `prof-100731-tree-cuda_gpu_kern_sum.csv`) due to fewer warps per SM hiding less L2 latency across 26 planes.
3. **`--cuda-ar-peer-slots` (pull) vs push mode (`bench_ar_modes.py`, 3 greedy coding prompts):** Essentially tied (`120.1` vs `120.6 t/s`, exact same `1,100` rounds / `4.19` mean len).
4. **Other earlier reverted/rejected experiments (do not repeat):** `SLOTS=24` / `WIDE=0/1`, `temp=0.6` sampled-calibrated Model 1B MLP (`AUROC 0.9010` vs `0.9181`), weighted BCE variants (`AUROC 0.9179` tied), `LLAMA_MUSE_TREE_NGRAM_BOOST`, `LLAMA_DFLASH_GRAPH_CACHE_SLOTS=18` without fusion, relaxing `get_kv_bucket_size()` `<128K` cap on `c=16384`.
5. **Optional zero-code-change flag for 116K+:** `LLAMA_QWEN4_KV_BUCKET=2048` hit `118.30 t/s` (`1,774` rds) vs `1024` at `110.64 t/s` (`1,886` rds). Keep `bucket=256` on `c=16384`.

## Update (2026-12-26): draft lattice readback and GPU tree builder

Not worth building on the current code (`bbb9feb99`, dual 3090, c=16384, 14 prompts).

- The 425,984 byte lattice readback takes about 12 us of a 23-25 ms round, so a compact readback cannot give a visible gain.
- Building the tree takes about 55 us on the CPU. Setting the last inputs and launching the verify takes about 200 us, which a GPU tree builder alone does not remove.
- Adding 200 / 400 us between draft and verify made rounds 169 [122, 211] / 299 [252, 342] us longer (paired by round). So this time does count, but removing all of it would give about 1 %, and only if the verify is queued before the draft ends and the tree kernel and the copies to both GPUs cost nothing.

## Update (2026-12-26): grouped multiplies in the verify pass

- A few-column Q4_K multiply on a 3090 has a fixed cost of about 10 us per launch, whatever its size or block layout. `ggml_cuda_try_fuse_mul_mat_group` now runs up to 4 `MUL_MAT` nodes in a row with the same src1 in one launch (9 to 16 columns, GA10X only). `GGML_CUDA_MMQ_FEW_GROUP=0` disables it.
- Muse builds the attention gate next to Q, K and V for batches of up to 16 tokens, so all 4 are grouped: 59.4 -> 36.7 us per layer in a kernel benchmark. FFN gate + up: 109.9 -> 106.9 us.
- `GGML_CUDA_AR_PEER_POLL` default 25 -> 51. 103 is not faster.
- Server, 14 prompts, both changes: -7.8 % ms/round [-8.8, -6.8]. Grouping alone: -6.6 % [-7.8, -5.5]. Qwen4 with DFlash: no change.

## Update (2026-12-26): merged norms and peer waits

- `RMS_NORM -> MUL -> ADD -> RMS_NORM -> MUL` (post norm, residual, next pre norm) runs in one kernel: 8.9 -> 5.7 us, 102 times per verify pass.
- The kernel that adds the BF16 data of the peer GPU also waits for the peer's signal, instead of a separate wait kernel.
- Server, 14 prompts, both changes: -1.6 % ms/round [-1.95, -1.33], same tokens. The norm alone: about -1 %. Qwen4 with DFlash: no change.
- Did not help: signalling from the last block of the BF16 conversion kernel. `__threadfence_system()` in every block made rounds slower than separate launches, use `__threadfence()` between blocks.

## Update (2026-12-26): src1 quantized by the kernel that computes it

- The merged norm kernel and the SiLU, sigmoid and SwiGLU gates also store their result quantized for the next few-column Q4_K multiply (9 to 16 columns, GA10X). The multiply finds it in `mmq_few_src1_cache`, so the separate quantize launch is gone. `GGML_CUDA_MMQ_FEW_PACK=0` disables it.
- Server, 14 prompts: -1.8 % ms/round [-2.15, -1.46], same tokens. Qwen4 with DFlash: no change.
- Did not help: loading the partial results of the attention stream-K fixup 8 at a time (6.6 -> 7.0 us). It reads about 2 MB per launch at 64 attention blocks and 4 MB at 128, so it may be limited by bandwidth (not confirmed).

## Update (2026-12-26): attention fixup merged with the output gate

- The uniform stream-K fixup (head size 128) also applies sigmoid(gate) and stores the result quantized for the output projection, if a few-column Q4_K multiply follows. Other attention shapes use the two separate launches as before. `GGML_CUDA_MMQ_FEW_PACK=0` disables this too.
- At 128 attention blocks: 7.5 us instead of 6.6 + 2.2 us per layer. Server, 14 prompts: -0.44 % ms/round [-0.86, -0.08], same tokens. Qwen4 with DFlash: no change.
- Did not help: fewer attention blocks. 2 pieces of 64 KV positions per block instead of 1: +2.1 % ms/round, 4 pieces: +3.2 %, at most 20 blocks per output tile: +0.9 % (within noise). Attention loses more time than the fixup saves. Only tested up to about 2K cached positions.
- Did not help enough: getting the softmax maximum first and adding with 4 independent accumulators. 7.6 -> 7.1 us at 128 blocks, 4.9 -> 5.1 us at 64, no measurable change in ms/round, and different tokens.
- Not tested: BF16 partial results. This only makes sense if the fixup is limited by bandwidth.

## Development 4c2e2faa2 + two-tap CUDA draft convolution (2026-12-27)

- The parent split-mode fix restores the draft graph cache. For the additional convolution change use `--cuda-dflash-conv` (opt-in), `--no-cuda-dflash-conv`, or `GGML_CUDA_DFLASH_CONV=1/0`.
- A single kernel computes the two causal terms from the hidden state, per-group coefficients and per-channel base. The products round separately before addition. Expand the preceding output projection first so the CUDA matcher sees the whole convolution together.
- Muse Glimmer 30B UD-Q4_K_XL, fcE Q4_K draft, dual 3090, tensor split, context 16384, Q4_0/Q8_0 KV, ubatch 2048. 14 local held-out prompts (185-2048 tokens), up to 512 generated tokens each, temperature 0.6, top-p 0.95, seed 42. Off/on/on/off: 259.26 / 263.06 / 261.93 / 262.00 t/s with system CPU 91.7 / 91.6 / 96.5 / 84.6 percent. Pooled 260.62 to 262.49 t/s. The reversed pair tied. All four runs matched per-prompt output hashes, 6769 tokens and 5687/15711 accepted draft tokens each.
- Separate Nsight Systems node traces: median draft graph 2.866 to 2.591 ms (66/68 complete graphs), 223 to 133 kernels including 20 dflash_conv_2. Verifier remained 1140 kernels. Both GPUs passed test-backend-ops test -o DFLASH_CONV with the environment switch off and on. Qwen4 and long-context performance remain untested.

## CUDA DFlash2 input packing and residual fusion (2026-12-27)

- Use `--cuda-dflash-conv-pack` to opt into both the two-tap kernel and these additions. Control: `--cuda-dflash-conv --no-cuda-dflash-conv-pack`. The MMQ few-row cache supplies the packed destination only for a compatible consumer. Preserve the F32 output, zero the trailing quantized rows and only fold a residual if its input is private and all buffer overlaps are safe.
- Same 14-prompt protocol as above. Combined / control / control / combined with system CPU 80.1 / 77.1 / 70.6 / 65.0 percent: 263.28 / 264.74 / 271.93 / 274.60 tokens/s. All hashes, lengths and draft counts matched across the four runs. Pooled 268.28 to 268.82 tokens/s. The paired prompt bootstrap for time saved spans -0.93 to +1.49 percent (95 percent). No reliable end-to-end gain established.
- Separate Nsight node captures, 68/69/86 complete draft graphs for convolution only / packing / packing plus residual. 133 / 123 / 113 launches. Median summed convolution, broadcast and standalone MMQ quantization times 120.0 / 107.7 / 82.8 us. Median draft spans 2586.7 / 2577.1 / 2548.6 us. Verifier stays at 1140 launches. CPU reference tests: `test-backend-ops test -o DFLASH_CONV` with both environment variables set to 1; include partial and full packed groups.
- Rejected experiment: the ten 6656 x 1664 BF16 projections with 16 inputs took 422.7 us per draft in total. A 14-warp block instead of 8 cut this to 372.2 us but changed the reduction order. Only 4/14 responses matched, acceptance fell from 36.20 to 35.75 percent, and repeated server runs gave 270.32 and 267.73 tokens/s (84.3 and 92.8 percent CPU). No meaningful throughput benefit. A 16-row tile also lost in an isolated test.
- Checked ggml-org upstream/master through fd36a77cf. Development includes Qwen4 PLE changes 7dca4a8da, d820375bd and 858a5fe92. No Qwen4 run in this series.

## Grouped Q4_K full tiles (development 4c2e2faa2 plus local changes)

- Enabled by default. Disable with `--no-cuda-mmq-few-whole` or `GGML_CUDA_MMQ_FEW_WHOLE=0`. The grouped GA10x kernel can use blockIdx.x as the tile number when all output heights are multiples of 32 and the launch needs no fixup. Use tile-local K indices, unclamped row loads with a 64-byte L2 prefetch hint and one fewer block barrier. The order of the partial sums is unchanged.
- Keep single projections on the original path. An earlier version specializing those too increased the 208-block projection from 16.4 to 17.9 us on GPU 0 and introduced a 48-byte stack frame. The retained grouped variants use 243 and 221 registers with zero stack bytes.
- Muse and fcE, same dual-3090 workload as above, convolution packing enabled for every run. Off/on/on/off: 284.05 / 288.81 / 285.36 / 280.34 t/s, system CPU 25.8 / 36.1 / 31.1 / 34.9 percent. Pooled decode 282.18 to 287.08 t/s (+1.73 percent). Time saved 1.70 percent, paired bootstrap over 14 prompts 0.79 to 2.76 percent (95 percent, 4000 draws), 11/14 faster. The four runs matched all output hashes, 6769 generated tokens and 5687 of 15711 drafts accepted. No prefill speedup claimed.
- Nsight, 85 complete 1140-kernel verifier launches per GPU per arm. 624-block projections 96.42 to 92.25 us and 97.60 to 92.48 us. Median summed few-column kernel durations 10.602 to 10.343 ms and 10.648 to 10.346 ms. Median graph spans 16.638 to 16.573 ms and 16.606 to 16.548 ms. Gaps between BF16 conversion and peer add increased, especially GPU 1 (1.267 to 1.474 ms total per round). These gaps can include transfers and waits. Do not equate the kernel saving with the reduction in wall time.
- Test with `test-backend-ops test -o MUL_MAT_FEW_GROUP,DFLASH_CONV`. Added an exact 6656 x 9984 pair with 16 columns and a four-matrix group with only the last height unaligned.

### Experimental Q4_K peer packing on dual RTX 3090

- Enable with `--cuda-ar-fuse-pack` or `GGML_CUDA_AR_FUSE_PACK=1`. Default off. The single-matrix projection writes BF16 beside FP32, or its fixup writes BF16 after combining partial sums. The first two reductions retain their waits and separate conversions. No change to peer payload, ready signals or the reduction arithmetic.
- Nsight Systems, two 300-token prompts, 16-column Muse verifier. Full graphs captured per GPU went from 1140 to 1038 kernels. Conversions fell from 104 to 2, about 193 to 4 us per GPU. Fixup time rose by about 21 us per GPU. Trace counts differed (85 control vs 74 fused full graphs), so avoid extrapolating graph span to generation speed.
- Unprofiled ABBA, 14 held-out prompts, 16K context, 512-token cap, Q4_0 keys and Q8_0 values. Control 286.67 and 282.36 t/s at 30.7% and 38.6% CPU. Fused 275.43 and 290.42 t/s at 66.2% and 28.2% CPU. All runs matched output hashes and per-prompt draft counts (6769 generated, 5687/15711 accepted). Pooled throughput 284.50 control vs 282.73 fused. Repeat at stable CPU load before changing the default.

### Muse normalization prefetch and lossless packing probes

- Opt in with `--cuda-norm-prefetch`. The packed 6656-column path uses two float4 groups per thread and loads both scale vectors and the residual before the first reduction. Nsight median 7.296/7.264 to 6.912/6.912 us on GPU 0/1, 48 registers in both. Outliers raised the GPU 1 mean. Peer packing off.
- Same 14-prompt ABBA as above. Control 275.09/276.42 t/s at 55.8/62.3% CPU, prefetch 281.44/283.10 at 45.6/44.0%. Identical hashes, lengths and draft counts. Prefetch won 13/14 paired prompts. Repeat under matched load before enabling by default.
- Standalone sm_86 streaming checksum on ten BF16 conv projections, verified every bit. Blocks of 128 with a shared exponent base and four exponent bits per value. Variable offsets 221511680 -> 169982656 bytes, 234 -> 290 us. Fixed stride with raw overflow blocks and unconditional early reads 171145984 bytes, 246 us. No runtime compression added.
- An 825-token saved slot had 39 pairs of 512-byte FP16 SWA rows. 98.5/98.6% of 128-element K/V blocks fit four exponent bits, only 7.4/6.5% fit three. Saving one bit per value before metadata gives little room for unpack work. This was a short sample, not a long-context throughput test.

### Projection tuning and overlap review on dual 3090

- Standalone sm_86 Q4_K few-column probes with synthetic weights. The 624-block, 26-unit FFN gate/up case took about 94 us with 64-byte L2 hints. Specializing two matrices, unit count and row stride did not give a material win. With fixed dimensions, no hint, 128 and 256 bytes took about 97.5, 95.3 and 100.3 us. Keep the current path.
- Down projection, 208 tiles and 39 units. 164 four-warp split blocks took about 52 us before fixup. Reducing the grid to 160, 156 or 144 took 61-62 us. Whole 32-row tiles took 57 us or more, 16-row tiles at least 61 us. Avoid trading the tail reduction for an underfilled wave. No production dispatch changes.
- Nsight Systems node traces, 2 held-out prompts, 300 output cap. Default draft (86 complete sequences) has a 2.50 ms median GPU 0 body with no GPU 1 kernels during that interval. Both devices are busy during the verifier gate/up, down and vocabulary kernels. With --muse-draft-tp ffn (127 complete sequences), five gate/up projections shrink from 1248 to 624 blocks and median duration from 175 to 92 us each. The body, vocabulary and selector now occupy one captured graph (169 nodes per rank). Median GPU 0 span from body start through selector end 3671 to 2849 us. The control's three graph durations sum to a median 3257 us excluding gaps. These traces have different token paths and profiling overhead.
- Four prompts, 384 tokens each, same 16K settings as above. Off / ffn / full / off 260.76 / 257.19 / 266.62 / 268.74 t/s at CPU 42.3 / 37.8 / 34.0 / 36.7%. Accepted 1274/3792, 1248/4166, 1258/4024, 1274/3792. Both off runs matched, split modes differed on the first three prompts. Faster rounds can be offset by lower acceptance.
- Repeated the fourth prompt six times per mode. All 24 output hashes matched and each arm accepted 2148/2178. Off / ffn / full / off 702.69 / 710.59 / 715.98 / 711.77 t/s at CPU 43.7 / 43.2 / 35.8 / 38.6%. This unusually repetitive case does not establish a general win. Keep draft TP off by default.
- Candidate for preserving draft arithmetic: split gate/up and the pointwise activation, gather the two packed Q8_1 halves before the down projection and retain its original full-width reduction order. At 16 columns and 9984 channels per rank, each half is 39 * 2 * 144 * 16 = 179712 bytes. Check packed layout, graph buffer lifetime, transfer cost and output parity before adopting.

### Muse gather and non-compute delay measurements

- `--muse-draft-tp gather` splits gate/up and mirrors down. Use the Meta axis-0 FP32 gather outside the fast path. Capture the private gather and its only down consumer together on two GA10x ranks with contiguous 9984-wide FP32 halves and a compatible 9-16 column Q4_K MMQ multiply. Pack each half into 179712 bytes and exchange with CUDA peer stores. Two alternating receive slots cost 416 KiB per GPU in the draft pipeline. The previous exchange orders reuse, so one cross-stream rendezvous is sufficient. No device spin loop. `GGML_CUDA_DRAFT_GATHER_PACK=0` disables the fast path.
- The unpacked 1277952-byte PAD crossed the default 1 MiB copy threshold. The marked gather can use the captured path when the fallback fits a scratch slot. cudaMemcpyPeerAsync was rejected during Windows capture. cudaMemcpyAsync D2D worked but the median quantize-end to down-start interval was 130.5/124.4 us despite 6 us copies. A peer-store kernel with two rendezvous took 116.7/102.5 us for the interval. Alternating slots took 84.0/83.1 us including a local copy. 83 complete 170-kernel draft graphs, 415 peer writes per GPU in the last trace. Durations are profiler observations under varying host contention.
- Nsight node traces, 2 prompts capped at 300 outputs. Subtract the union of GPU kernels, copies and memsets on both devices. Default draft internal boundaries had median 204 and 161 us idle, mostly coincident with cudaStreamSynchronize. Draft end to verifier start had 612 us idle. Verifier end through the next draft start had 1094 us idle including gaps between smaller state graphs. The final gather capture had 744 and 2505 us respectively under heavy host load. Runtime call overlap is not causal attribution. Avoid adding across different runs or treating traced times as a throughput forecast.
- Unprofiled ABBA control/gather/gather/control, same 14 prompts and settings. Copy engine control vs gather pooled 276.53 vs 277.24 t/s (58-74% system CPU). Two-rendezvous peer kernel 266.61 vs 266.51 (83-93% CPU). All hashes, lengths and draft counts matched.
- Final alternating slots, 14 prompts, control 267.59 t/s at 87.2% CPU vs gather 265.80 t/s at 92.2%. Gather won 4/14. Identical hashes and counts, 6769 outputs and 5687/15711 accepted. Two-prompt FP32 fallback also matched. Keep opt-in pending quiet-system testing.

### Early Muse tree KV injection

- Experimental server flag `--muse-tree-early` (default off), single-slot async Muse DFlash2, 16 tree nodes. The usual early state path excludes trees. Queue all 16 feature rows before target synchronization, relying on the target feature event. Reuse tree cell tracking in the draft context to drop rejected nodes after sampling. This overlaps the draft projections with host acceptance. It does not bypass the dependency on target features.
- Nsight Systems node captures (2 prompts, 300 outputs each) flagged possible CUDA data loss during shutdown in both runs. In 85 control and 99 experimental complete graph intervals the median time from verifier end to first state kernel was 642 vs 200 us. Last state kernel to draft start grew from 348 to 609 us. Overall handoff 1281 vs 1103 us. Treat as directional. Remaining work includes input copies and graph submission after acceptance.
- Unprofiled dual 3090, Muse fcE, draft TP off, 16K context, Q4_0/Q8_0, 14 held-out prompts capped at 512 tokens. Early / off / off / early 280.93 / 267.09 / 266.51 / 278.65 t/s, CPU 86.7 / 93.6 / 88.3 / 90.2%. First pair used the prototype, reversed pair the guarded CLI build. Each mode reproduced its own 14 hashes. Pooled 266.80 to 279.78 t/s. Per run control 6769 generated, 5687/15711 accepted vs early 6807 generated, 5718/15881. Ten prompts changed text across modes. No additional prompts with a 20-token phrase repeated more than twice in the CLI pair. This is not a quality evaluation. Test long contexts, cancellation and mixed requests before enabling by default.

## Update (2026-12-29): Muse IQ3_XXS L40-MLP + DFPF-E2E-v2 + Vulkan XAttn + k8v4

- Branch `muse-l40-kv-skip-dev` (based on `development`), HEAD `3186df7ef`.
- Key commits:
  - `f21550d8f`: `MKVS v1` prefill KV skip adapter with Walsh-Hadamard `self_k_rot` / `self_v_rot` rotation for quantized KV caches.
  - `2359160f1`: guard null `t_layer_inp[il]` in `build_layer_inp_dev()`.
  - `a0e5fb4a5`: `MKVS v2` shared-trunk residual SiLU MLP + `draft_dflash::process` stale-inject guard.
  - `6ad88a788`: `DFPF v1/v2` target feature predictor (`LLAMA_MUSE_DFLASH_PRED`) predicting `h40 -> h50` for DFlash2 during bulk prefill.
  - `4dce03a4c`: load `MKVS` and `DFPF` 2D weights as `GGML_TYPE_F16` on device (1D biases stay `F32`) to hit Vulkan native `matmul_f16_f32` / `SPV_DOT2` shaders on RDNA 2 (`gfx1030`).
  - `3186df7ef`: guard null `buf_ctx` / `dev_buffer` in `ggml_backend_vk_kv_set_planar` so `-fit on` works cleanly with planar KV (`-ctk q8_0 -ctv q4_0`), XAttention, and DFlash2.
- Best production adapters (`D:\DeepThought\llama-p2p\muse-kv-skip-iq3\`):
  - `stage15_2m_mlp_l40_h2048.bin` (108 MB disk, 54 MB VRAM as F16): trained on 2.02M tok from `IQ3_XXS.gguf`, held-out `K_R2=0.9759 / K_cos=0.9860`, `V_R2=0.9228 / V_cos=0.9535` (`L43=0.9708`, `L47=0.9342`, `L51=0.8635`).
  - `dfpf_l40_2m_h2048_e2e_v2.bin` (143 MB disk/VRAM as F16): `DFPF v2` fine-tuned 1800 steps end-to-end through frozen DFlash2 (`stage_ab_600_qat_q2_best.safetensors`) with `0.5*ce + 0.5*kl` (`gamma=6.0`) + MSE regularizer. Held-out (4743 blocks): `mean0..3` `0.6590 -> 0.6676`, `pos0` `0.789 -> 0.803`, `h50` MSE `8.402 -> 6.766` (-19.5%); `EXACT` decode untouched at `0.6867` (`pos0=0.833`).
- Rejected `DFPF` follow-ups (both kept `EXACT` at `0.6867`, neither beat `e2e_v2`):
  - Tuning DFlash2 directly (`fc_lr=1e-4`, `layer_lr=2e-5`): `DFPF pos0` `0.791 -> 0.797`, but `EXACT mean0..3` dropped `0.6867 -> 0.6765`.
  - Unfreezing `w_lin` (`wlin_lr=1e-5`, `mlp_lr=3e-5`): `mean0..3` `0.6675 -> 0.6652` (MSE `6.766 -> 6.714`).
  - Adding `[h40, h40 - h38]` delta branch: `mean0..3` `0.6675 -> 0.6672` (MSE `6.766 -> 6.700`).
- Recommended KV config: `-ctk q8_0 -ctv q4_0` (sharper Keys for attention dot products, 4-bit Values for memory; strictly better than inverted `q4_0`/`q8_0`).
- Vulkan RTX 3090 (`dev-l40`, XAttn + planar KV + `-fit on` + DFlash2 `ft600-qat`, `k8v4`) verified results:
  - 32K / 64K / 128K multi-needle (`3/3` needles on all 6 runs):
    - `base`: 32K `1123.8 t/s` (`81.5` dec, `44.98%` acc), 64K `1080.9 t/s` (`70.6` dec, `41.90%` acc), 128K `970.3 t/s` (`74.8` dec, `53.58%` acc, `112.19 s` wall).
    - `l40 + dfpf-orig`: 32K `1400.5 t/s` (`68.5` dec, `36.33%` acc), 64K `1354.6 t/s` (`55.9` dec, `31.49%` acc), 128K `1227.6 t/s` (`1.265x` pp, `44.8` dec, `29.74%` acc, `98.83 s` wall).
  - Hard untouched eval repos `7..12` (`triton`, `networkx`, `numpy`, `mpmath`, `flash-attention`, `wandb`; `temp=1.0, top_p=0.95, top_k=64`, `max_tokens=6144`):
    - `base` (52L): `6/6` stop, `F1=0.4718`, `item_rec=73.44%`, `1135.9 t/s` pp (`126.25 s`), `60.0 t/s` dec, `27.99%` acc.
    - `l40 + dfpf-orig`: `6/6` stop, `F1=0.4792`, `item_rec=76.56%`, `1424.1 t/s` pp (`1.254x`, `100.70 s`), `53.0 t/s` dec, `25.36%` acc.
    - `l40 + dfpf-e2e-v2`: `6/6` stop, `F1=0.4951`, `item_rec=73.44%`, `1426.7 t/s` pp (`1.256x`, `100.52 s`), `52.2 t/s` dec, `24.19%` acc.
- Earlier `max_tokens=3072` cliff: `flash-attention:9` truncated `3/3` on `UD-Q4_K_XL`, `IQ3 base`, and `IQ3 l40`; `mpmath:9` truncated `1/3` on `Q4` (`3065/3027/3072`) and `IQ3 base` (`3072/3034/3005`) and `3/3` on `IQ3 l40`. All 18 outputs were coherent with zero hedging.
- Earlier Vulkan configuration for comparison:
  - `LLAMA_MUSE_KV_SKIP_ADAPTER=...\stage15_2m_mlp_l40_h2048.bin`
  - `LLAMA_MUSE_KV_SKIP_FULL_ONLY=1`
  - `LLAMA_MUSE_DFLASH_PRED=...\dfpf_l40_2m_h2048_e2e_v2.bin`
  - Flags: `-fa 1 -ctk q8_0 -ctv q4_0 -md dflash-muse-ft600-qat-q2-hybrid-q2q4q8-imatrix.gguf --spec-type draft-dflash2 --spec-draft-n-max 15`

## Muse IQ3 - isolated upper SWA and demand-driven DFPF

For single-slot text completion with the ft600 Q2 hybrid DFlash2 drafter, set `LLAMA_MUSE_KV_SKIP_ADAPTER` to the L40 stage15_2m_mlp_l40_h2048.bin file.
Use `-np 1 -sm none -fa 1 -ctk q8_0 -ctv q4_0 -b 2048 -ub 2048 -md <draft.gguf> --spec-type draft-dflash2 --spec-draft-n-max 15`.
LLAMA_MUSE_KV_SKIP_FULL_ONLY defaults to 1. LLAMA_MUSE_KV_SKIP_TAIL can extend the full-depth tail beyond the model's 2048-token minimum.
Leave LLAMA_MUSE_DFLASH_PRED unset for this drafter. All five draft layers have a 2048-token attention window.
The server discards target features outside the draft window even if a predictor path is configured. Inside the tail it uses full-depth target features.
A drafter that needs earlier features can still use the predictor. Missing required projections fall back to full-depth processing.

Only server batches explicitly marked as eligible prefix chunks can skip layers.
Every physical tail microbatch runs all 52 layers. The nine upper SWA layers mask skipped positions during warmup.
The three global layers retain predicted K/V. The graph clears skipped rows before they can reach checkpoints.
The server rejects reuse that would expose an incomplete upper window.

Vulkan RTX 3090, IQ3_XXS, greedy three-value retrieval, 1024 generation limit.
The paired run forced E2E-v2 feature production versus discarding unused features on the same masked build.
Both arms recovered 9/9 values, stopped naturally and matched complete response hashes and draft counts.

| Prompt tokens | E2E-v2 pp t/s | Discard pp t/s | E2E-v2 wall s | Discard wall s | Draft accepted / proposed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25681 | 1364.2 | 1380.2 | 26.21 | 26.04 | 472 / 1155 |
| 51141 | 1349.6 | 1355.2 | 47.67 | 47.53 | 600 / 1410 |
| 102061 | 1218.1 | 1229.8 | 96.44 | 95.50 | 509 / 1515 |

One pair per length with varying host load. The omitted predictor payload is 143165440 bytes (136.53 MiB) before allocator alignment.
A final run with the old predictor variable set logged MKVS loading and skipped DFPF loading. All three message hashes and draft counts matched the paired runs. Wall times were 26.02, 48.11 and 95.68 s.

For the isolation regression, disable prompt caching and DFlash, request one greedy token with n_probs=3, and interleave the same 4096-token prompt A with unrelated 2048-token prompts B and C (A B A C A).
Compare the complete top-three records for A within each -ub setting. Both 512 and 2048 passed.
At -ub 2048 the one-token cached replay also matched across all three A requests. Comparing fresh to cached replay changed the selected token log probability slightly in both full-depth and MKVS runs.

### Muse L40 repeated document prompts on Vulkan

Use the L40 adapter with `-np 1 --cache-prompt -b 2048 -ub 2048` and keep context checkpoints enabled.
The client must allow prompt caching. Disable with `--ctx-checkpoints 0` or `--no-cache-prompt`.
The optimization applies to text completions with no shared tokens, shift-based reuse or full-size SWA cache.
Use either no draft model or a windowed DFlash2 model that can discard all features preceding the snapshot.

Keep one host snapshot per eligible prompt at an existing batch boundary with at least the full tail plus 256 tokens left.
Dense KV stays in place. Restore the SWA rows at their original indices and restore the write cursor.
Compacting those rows changed greedy reasoning in the first prototype. Ordinary state files retain their original format.
Use the snapshot only if it beats ordinary reuse, every saved token matches and the remaining prompt covers both windows.
Clear the drafter and rebuild the tail. The snapshot costs 31.72 MiB of host RAM with K8/V4 in these runs.

Run `python scripts/server-test-muse-prefix.py` on a fresh dedicated server, or use `--blocks 1520` with `-c 131072`.
The script changes the question order, edits an early value and compares the cached question with a cache-disabled run.
Check the log for `saved Muse prefix` and `restored Muse prefix`.

Vulkan RTX 3090, IQ3_XXS, ft600 Q2 hybrid, 15 draft tokens, greedy, 2048 batch and microbatch.
These are single observations, not RX 6800 measurements. The shorter controls used the pre-change build with prompt caching enabled.
The long control used the same build with request caching disabled.

| Input tokens | Reused | Prefill s, control / reuse | Wall s, control / reuse | Accepted / proposed in both |
| ---: | ---: | ---: | ---: | ---: |
| 25681 | 22674 | 18.69 / 2.97 | 26.72 / 10.99 | 450 / 1245 |
| 25679 | 22674 | 18.70 / 2.97 | 31.57 / 15.71 | 609 / 1995 |
| 102061 | 98450 | 82.59 / 4.34 | 106.10 / 27.88 | 744 / 2895 |

Each pair matched the entire assistant message and recovered all three values. System CPU was saturated for the shorter tests and averaged 16% control vs 38% reuse for the long pair.
The initial 25681-token request took 19.02 s of prefill on both builds. This change targets follow-ups only.

With -ub 512 the script reused 22674 tokens and reduced follow-up prefill from 25.39 to 3.02 s.
Both messages matched with 531 / 1500 draft tokens accepted. Editing an early value reused zero tokens and returned the replacement.
The 102061-token seed hit the original 1024-token output cap on a fresh server. A cache-disabled retry stopped naturally after 1258 tokens and retrieved all three values.
The script allows 2048 generated tokens for that reason. Timings do not establish Radeon memory fit or optimal batch size.
