# Work order for CUDA MoE routing preparation

## Goal

Reduce routing preparation in the few-token CUDA `MUL_MAT_ID` path on the two RTX 3090s with NVLink. Target the routed experts in Qwen4-35B-A3B UD-Q4_K_XL during native MTP and seven-proposal DMTP verification. Preserve routing and quantization semantics.

Start from the current `development` branch. Keep the SoloKV, sampler, AllReduce, and expert-pack settings fixed between comparison arms.

## Confirm the hot dispatch

- [quantize.cu](ggml/src/ggml-cuda/quantize.cu) implements `quantize_mmq_few_id_q8_1_hash`. Each CTA reads the routing entries, builds a shared hash table, and reduces the counts to assign entries to expert pairs. This work repeats across routed entries and activation tiles. The same CTA also packs Q8_1 activations.
- [quantize.cuh](ggml/src/ggml-cuda/quantize.cuh) defines the hash eligibility and `MMQ_FEW_PAIR_INTS` layout. [mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu) controls dispatch and allocates the pairs and activation staging. The SM86 grouped down path specifically admits narrow Q5_K and Q6_K projections. The GGUF tier name alone does not identify the kernel or quant used for each tensor.
- Use a short CUDA graph node trace to record which routed projections actually hit the hash path. Record verifier width, expert count, routes per token, input width, tensor quant, launch count, and GPU time. Check both GPUs. In particular, confirm whether widths 1 and 2 reach the hash or use another matvec path.
- The [previous expert-pack experiment](WORK_ORDER_TENSOR_PARALLEL.md#cuda-recurrent-preparation-and-expert-packing-2026-12-20) reused activation quantization for broadcast inputs. Keep that option fixed while isolating routing. Test interaction separately if the candidate wins.

## Prototype in order

1. **Direct routing for a short list.** When the live hot path has at most one NVIDIA warp of route entries, test a register-only count and stable rank calculation using ballots or another fixed-width warp primitive. Retain the existing quantization layout and kernel launch count. Compare it against the hash in the same fused pack dispatch. Start with widths 2 and 4 if those widths reach this kernel. If the smallest verifier width dispatches elsewhere, focus on the first width that actually hits the hash.
2. **Build the map once for wider lists.** At width 8 and nearby widths, measure whether one device-side preparation pass can replace the repeated per-CTA hash. Produce the existing expert-pair descriptors and enough per-entry indexing for all activation tiles to consume them. Compare total map, pack, and matmul time with the fused hash, since a separate preparation launch can cost more than the work it removes. Keep the map device-resident and order producers and consumers on the existing CUDA stream or graph.
3. **Share across projections only when the inputs match.** If the map wins within one dispatch, check for gate/up/down consumers with identical expert IDs, entry order, layout, and partitioning. Reuse the descriptor where its producer and every consumer have an explicit lifetime and graph dependency. Independently filtered hot/cold lists and different graph or scheduler allocations need their own maps. Keep this step separate from the first measurable change.

Keep a runtime override for a same-build A/B. Leave existing dispatches available as controls. Choose any default only after the real workload confirms the crossover. Limit the initial optimization to the CUDA device and tensor shapes validated in this work order.

## Correctness and profiling

- Compare valid pair descriptors field for field against the current hash path. Preserve expert order, stable token-major entry order within an expert, pair grouping and occupancy, and the zero count for unused pairs. Check skipped and invalid IDs, duplicate expert IDs in one token, repeated experts across tokens, disjoint routes, all routes to one expert, and non-contiguous ID rows. Preserve the caller's skipped-output and preservation behavior.
- Use the routed and duplicate/skip cases in [test-backend-ops](tests/test-backend-ops/gemm.cpp). Add a case only where needed to reach a changed dispatch or cover a missing boundary. Include the live Qwen4 shapes at widths around the crossover and verify output against the baseline on both GPUs. Check graph replay with changing IDs across calls, transitions between widths, and rejected drafts. A reused graph or scratch address does not imply the routing contents are reusable.
- Profile the same matched cases with and without the candidate. Report routing/pack GPU time and count, routed matmul time, launch count, scratch size, and the median and p95 verifier latency. Verify the optimization actually fires in the production command. In the final throughput runs, leave profiling off.
- Run native MTP at one proposal and DMTP at seven proposals with tensor split, both 3090s, SoloKV Extreme, one sequence, flash attention, 1,024-token microbatches, greedy sampling, and seed 42. Use the existing 16,608-token coding prompt for fast checks and 131,230 prompt tokens with 1,024 generated tokens for the long comparison. Where a longer generation is available, use it to check the chosen crossover. The local harness is `D:/DeepThought/llama-p2p/solokv-author/bench-dmtp.py`. Use `--matched --mtp` for native MTP and `--dmtp` for the two-stage draft.
- Repeat the unprofiled comparison in alternating order under comparable machine CPU load. Record prompt and decode throughput, CPU load, generated token IDs when available, draft proposals and acceptance, and peak per-GPU memory. The routing-only change should preserve results on identical fixed verifier inputs. If free-running output diverges, find the first mismatch and check the routing map and logits at that position before drawing a quality conclusion.

From the harness directory, run each command with the candidate disabled and enabled. Pass `--server` if the reviewed binary is in a separate build.

```powershell
python -u bench-dmtp.py extreme --blocks 600 --ctx 32768 --ub 1024 --tokens 1024 --modes code --matched --mtp --tag moe-routing-mtp
python -u bench-dmtp.py extreme --blocks 600 --ctx 32768 --ub 1024 --tokens 1024 --modes code --dmtp --tag moe-routing-dmtp-short
python -u bench-dmtp.py extreme --blocks 4600 --ctx 147456 --ub 1024 --tokens 1024 --modes code --dmtp --tag moe-routing-dmtp-long
```

Use distinct tags per arm and repetition so the harness preserves every run.

## Deliverable

Report the shapes that hit the target path, the chosen crossover, the override and exact benchmark commands, the parity results, and paths to the raw logs or traces. Prefer the smallest change that reduces measured verifier delay without hurting sustained throughput. If a prototype loses to the existing hash path, document the measurement and keep the proven default.
