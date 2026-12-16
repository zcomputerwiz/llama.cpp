# Qwen4 tensor-split expert replay

These experiments target the Unsloth Qwen4-35B-A3B UD-Q4_K_XL split equally across two GPUs. Live placement, tracing and standalone replay are independent. The two replay executables are excluded from normal builds.

The predictor and vector checker are adapted from [Lanilen/llama.cpp polaris](https://github.com/Lanilen/llama.cpp/tree/d98bc501e48227c91a604fc7137ce5287a4aa8c7) under the same MIT license (copyright 2023-2026 The ggml authors, see [LICENSE](../../LICENSE)). The offline admission policy and CUDA transfer replay are specific to this fork. The upstream hot-spare CPU branch is not used.

## Experimental server placement

For a single-slot process on two Windows RTX 3090s, pass the CLI options (or set the equivalent environment variables before launching) with `-sm tensor -np 1`. Pass `--cuda-qwen4-expert-cache 0` (or leave the cache unset) for full residency and maximum speed.

```powershell
# CLI options:
# --cuda-qwen4-expert-cache 160 --cuda-meta-shared-branch

$env:GGML_CUDA_QWEN4_EXPERT_CACHE = "160"
$env:GGML_CUDA_META_SHARED_BRANCH = "1"
```

Use 160 for 192 slots or 192 for 224 slots per layer. Each budget includes 32 extra slots in a single adaptive pool. With prefetch, these allocations use 7,720.25 or 8,960.12 MiB per GPU respectively, plus a small route map. It pins about 20 GiB of host RAM for the exact quantized weights. Allow additional RAM for the model mapping, server and other applications. Check for a 40-layer placement message on each rank. Incompatible shapes or allocation failures can leave one or both ranks fully resident. The Meta buffer reports the larger rank. Full-plane staging also requires temporary VRAM.

Each small dispatch protects all selected experts, including repeated IDs, before replacing the lowest scoring unused entries. A single dispatch needs at most 64 distinct IDs. The GPU updates decayed route counts, copies missing gate, up and down shards from mapped memory, and remaps the IDs for the original quantized kernels. Another stream that cannot own the map can read the original mapped weights directly. Larger batches assemble complete weight planes from resident and host shards. The first large batch seeds all slots per layer in ID order. Prefill and decode both incur transfer costs.

Matching gate/up and down projections share a route plan within a graph. The check requires the same cache, router tensor, activation and CUDA stream. Each layer retains its map across loop passes. Only requested experts are transferred during small dispatches.

Optional settings (each has a matching `--no-...` or empty-string CLI form):

- `--no-cuda-expert-reuse` (`GGML_CUDA_EXPERT_REUSE=0`) restores separate gate/up and down planning.
- `--cuda-expert-early` (`GGML_CUDA_EXPERT_EARLY=1`) starts the down refill alongside gate/up refills on eligible dispatches. Serial and hot-first modes take precedence.
- `--cuda-expert-history` (`GGML_CUDA_EXPERT_HISTORY=1`) increases the retention factor from 0.93 to 0.99 per projection.
- `--cuda-expert-predictor FNAME` (`GGML_CUDA_EXPERT_PREDICTOR`) takes a path to a trusted Qwen4 predictor file (`--moe-predictor-threads N` sets `LLAMA_MOE_PREDICTOR_THREADS`, default 4). Use only with a single DFlash2 server slot and at most seven proposals. See below.

- `--cuda-expert-stats` (`GGML_CUDA_EXPERT_STATS=1`) synchronizes at the final response of a single-slot server and logs cumulative counters per GPU. They include warmup. Transfer totals count requested weight bytes, excluding any direct mapped fallback.
- `--cuda-expert-serial` (`GGML_CUDA_EXPERT_SERIAL=1`) disables the second transfer stream. Otherwise eligible fused gate/up dispatches can overlap down-weight refills with computation.
- `--cuda-expert-hot-first` (`GGML_CUDA_EXPERT_HOT_FIRST=1`) splits grouped gate/up into resident and cold dispatches. The resident group can run during refills. The second group preserves the first group's output rows. This experiment adds launches even on an all-hit batch.
- Prefetch is enabled within the optional cache. Pass `--no-cuda-expert-prefetch` (or set `GGML_CUDA_EXPERT_PREFETCH=0`) to save 70.25 or 35.13 MiB per GPU and use mapped reads for all misses. A copy stream stages the next layer's last 64 or 32 experts during bulk prefill. Each projection has a separate staging area and event. An unexpected layer, including a loop restart, triggers a corrected copy before the gather. Captured batches and batches below 256 rows use the original paths. After decode, a batch of at least 2,048 rows restores missing lower IDs once. This avoids repeated host reads on long prompts but can increase misses at the start of the next generation. Smaller batches can still gather missing weights directly. With stats enabled, compare copied and consumed bytes to measure unused prefetch traffic.

Unset the cache and restart to restore full placement.

## Fit the layer sizes to a workload

The default placement gives every physical layer the same capacity. To move slots from layers with fewer misses to those with more, start with a uniform run and `GGML_CUDA_EXPERT_STATS=1`. Capture the server log from a single process and use representative requests. With Python and NumPy, run the following from the repository root. Use `--skip 1` only if the first completed request was a warmup.

```powershell
$layout = python tools/qwen4-experts/layout.py .\server.log --skip 1
if ($LASTEXITCODE -eq 0) { $env:GGML_CUDA_EXPERT_LAYOUT = $layout }
```

Restart with the same `--cuda-qwen4-expert-cache` / `GGML_CUDA_QWEN4_EXPERT_CACHE` setting, passing `--cuda-expert-layout $layout` (or `$env:GGML_CUDA_EXPERT_LAYOUT = $layout`). Check for matching `expert layout` lines on both GPUs. The setting takes 40 comma-separated actual slot counts in physical layer order (160 through 252 each). Each layer still chooses which experts occupy its slots on the GPU. The runtime checks the combined quantized shard sizes and the largest tail of each staged projection against the uniform allocation. Invalid or oversized layouts fall back to uniform placement. Pass `--cuda-expert-layout ""` (or clear the variable) to return to uniform placement or before changing budgets.

The fit assumes miss counts vary roughly with the square of the number of absent experts. It can overfit a single workload. Compare demand bytes, prefill speed and decode speed on different requests before keeping a layout. Stats counters include all completed requests since model load, and layer fills count small dispatches only. Use the same prefetch setting for comparisons. A layout can need more staging space than uniform placement.

For a saved loop-2 trace, `lookahead.py` simulates the default decayed counts without the learned predictor. It measures one speculative transfer at most per next layer using the highest-scoring absent expert, a previous match on the ordered top three router IDs, or that match plus the same unordered set of eight IDs. Predictions have no effect on the cache. Results assume every useful copy finishes in time and omit eviction costs. The script also fits slot counts on the first N verifier rounds, replays from the start with those sizes and reports transfer bytes on the remaining rounds. The last line is a layout suitable for the same budget. Ties in the simulation use expert IDs, while CUDA uses slot order.

```powershell
python tools/qwen4-experts/lookahead.py "$env:TEMP/routes.bin" --budget 192 --train 350 --prompt-tokens 122083
```

## Large context with DFlash2

For a single slot with a 325000 context, Q4_0 target and draft K/V, loop 2 and seven proposals, the following combination completed a 314553-token prompt and 8192 generated tokens on two RTX 3090s. Add `--qwen4-reclaim-prefill --qwen4-reclaim-mtp` (and optionally `--cuda-qwen4-expert-cache 192 --cuda-meta-shared-branch --meta-mtp-cache-mib 3072`) to the server arguments, or set the environment variables below.

```powershell
$env:GGML_CUDA_QWEN4_EXPERT_CACHE = "192"
$env:GGML_CUDA_META_SHARED_BRANCH = "1"
$env:LLAMA_META_MTP_CACHE_MIB = "3072"
```

`--meta-mtp-cache-mib` (`LLAMA_META_MTP_CACHE_MIB`) independently controls the growth of the Meta MTP graph cache. The default (0 or unset) keeps the original 12-slot maximum. A positive value targets the combined non-CPU scheduler buffers in MiB, counting Meta allocations at their reported rank size. On a miss, estimate the next slot from the largest existing slot. If the estimate would exceed the target, reuse the least recently used slot. One slot is always allowed. Existing buffers can grow and other allocations are outside this estimate. Enable `--cuda-expert-stats` (`GGML_CUDA_EXPERT_STATS=1`) for growth logs. Changing graph reuse can change token choices.

## Live prediction

Pass `--cuda-expert-fuse-feedback` (or set `GGML_CUDA_EXPERT_FUSE_FEEDBACK=1`) before launch to write the eight selected IDs directly from CUDA0's Qwen4 top-k kernel for batches of one to eight rows. `--no-cuda-expert-fuse-feedback` (or unset / 0) keeps the separate feedback kernel. Larger batches still collect prompt histograms separately. The unfused argsort path and optional route trace remain available. With `--cuda-expert-stats` (`GGML_CUDA_EXPERT_STATS=1`), check the log for coverage of all 40 layers and compare the accepted route hash between runs with identical verifier batches.

Use the predictor checked against the reference vectors below. A CPU worker predicts from physical layer taps 13 and 26 and route counts. The GPU adds 512 times the 128-token forecast probability to each eviction score. Forecasts cannot override current selections. Disable by unsetting the variable and restarting the server.

The model reads the verifier anchor and previously accepted rows. Completed results are published after target synchronization. There is no wait for the worker during decode. A new request drains pending work and resets the exchange. Bulk prompt counts cover only processed batches larger than eight rows. Cached prefixes, previous answers and prompt decay history are omitted. This is an approximation of the offline input. With stats enabled, check both ranks for the selected policy and the server for applied forecasts. One CUDA process shares one mapped exchange.

## Collect a trace

Use `--cuda-expert-trace "$env:TEMP/routes.bin"` (or set a new private file path in the server process environment), for example:

```powershell
$env:GGML_CUDA_EXPERT_TRACE = "$env:TEMP/routes.bin"
```

Start a fresh llama-server with the tensor-split target, loop 2 (layers 12 through 27), DFlash2 depth 7, single slot (`-np 1`) and no prompt reuse. Send one long request. Clear the variable before normal use. Recording allocates 96 MiB on CUDA0 and adds replayed kernels. It writes once before the first final response. Use a dedicated process. The trace contains sensitive intermediate activations. Do not publish it. No file is written on device buffer overflow.

Each little-endian record starts with two uint32 values (virtual layer, rows). The ordinary payload is eight uint8 expert IDs per row, including rejected draft rows. If bit 31 of the layer is set the payload is instead 2048 float32 values, the mean over the four incoming streams at physical layer 13 or 26. The tap uses row zero for batches up to eight and the last row otherwise. The reader uses verifier taps only. The first two-token warmup batch is excluded. MTP is slot 56 and is used to infer the accepted prefix of the preceding verifier. It is never cached. Pass two uses virtual slots 40..55 but shares physical experts with 12..27.

## Check and replay

Build with CUDA and tools enabled. Use the [published predictor and test vectors](https://huggingface.co/Lanilen/Qwen4-35B-A3B-Expert-Predictor/tree/80dc97e59b259e7140beed376a212cf3089c20ed), Python 3 and NumPy. For the Windows build, from the repo root:

```powershell
cmake --build build-p2p --target llama-server llama-moe-predictor-check llama-qwen4-cache-replay
$tool = ".\build-p2p\bin\llama-moe-predictor-check.exe"
& $tool qwen4-35b-pred-v2.moepred qwen4-35b-pred-v2.vec
python tools/qwen4-experts/replay.py "$env:TEMP/routes.bin" qwen4-35b-pred-v2.moepred --tool $tool --prompt-tokens 122083 --slots 128 --schedule "$env:TEMP/cache.bin"
```

Use the actual prompt length including template tokens. The reader assumes a fresh prompt beginning with a batch larger than 8, followed by an eight-row first verifier and deferred MTP catch-up. Do not use other layouts. The predictor sees physical first-pass selections through the last accepted prefix plus the current anchor. Predictions can affect the next round at the earliest. The first prediction uses the first verifier anchor. It is refreshed after at least 16 accepted rows. The previous-answer map is empty. These assumptions differ from training without the loop adapter. The adaptation score can use every already-evaluated row for estimating future traffic, including rejected drafts.

The static policy uses the predictor's stored frequency prior. The fixed oracle sees the entire answer. The recent policy uses decayed route counts. Predict128 and predict512 replace the resident set on each forecast. Capped limits this to 32 exchanges across all layers. Admit policies promote only experts already uploaded on demand. Hybrid adds the 128-token forecast to decayed counts. Simulated hit rate counts all router decisions. Cold transfers count distinct misses once across both passes of a verifier. Refill transfers are reported separately. The schedule stores 40 x 256 bits per mask in physical layer order, least significant bit first, with before, cold, and after masks per round.

## Transfer-only benchmark

This tool pins approximately 20 GiB of system RAM and allocates the requested cache plus 32 spare slots per layer on each GPU. Check capacity before running. Supply the first shard containing all routed experts. It validates the actual tensor types and dimensions and packs two equal shards (gate/up by rows and down by quant blocks).

```powershell
.\build-p2p\bin\llama-qwen4-cache-replay.exe $shard1 "$env:TEMP/cache.bin" --parallel
```

Omit `--parallel` for one submission thread. Copies are ordered on a nonblocking stream per rank, and surviving cold slots are promoted by changing their indices. The initial fill and final byte comparison are outside the timed interval. CUDA events measure each rank's replay intervals. The slower-rank percentiles use the larger interval for each round. Wall time covers both ranks together. The benchmark has advance knowledge of all misses and no concurrent inference. It cannot measure how much latency is hidden in a real graph. Insufficient spare space fails the replay. Live integration would need a bounded spill path, stream dependencies before map publication and eviction, and separate handling of prefill.

Add `--reuse-spares` to keep the expert ID of each released slot. On a primary miss the replay takes a matching spare if available, otherwise it overwrites the oldest free slot. This uses the same allocation and admission schedule. Requests within a layer use the merged round mask in ID order, so a live router can have a different hit rate. Verification covers every populated spare as well as the primary residents.

For a pass-ordered estimate, run `replay.py` with `--slots 160 --spares 32`. This simulation reserves all matching spares in the current router batch before overwriting the oldest unused slots. It holds first-pass leases until the end of the round without looking ahead at second-pass routes. It fails on spare exhaustion. The optional transfer schedule still contains the original merged masks.
