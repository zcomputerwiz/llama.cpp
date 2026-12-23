# Work Order: Tensor-Parallel (`-sm tensor`) Optimizations

## 0. Current State & Handoff Summary

### Muse DFlash2 GPU greedy/adaptive selection with tensor-split draft

When `--muse-draft-tp` (`ffn` or `full`) places `t_h_nextn` on a `Meta` backend, looking up `ggml_backend_cuda_dflash_greedy` or `ggml_backend_cuda_dflash_adaptive` on the `Meta` registry previously returned null and fell back to the host lattice walk. Added `ggml_backend_meta_mirrored_output` in `ggml/include/ggml-backend-meta-graph.h` and `ggml/src/ggml-backend-meta.cpp`, and wired `src/llama-context.cpp` to unwrap mirrored CUDA `Meta` outputs to rank 0 for `LLM_ARCH_MUSE_GLIMMER` targets.

Verified with `test-backend-sched.exe` (`473/473` passing, including new `test_meta_mirrored_output` covering invalid/split rejection plus CUDA greedy and adaptive execution) and `test-dflash-greedy.exe`, then benchmarked on the `116,428` prompt / `2,048` generated token Muse F16-KV setup (`-ub 1024`, `--cuda-ar-peer-slots`, `--dflash-gpu-greedy`) in `D:/DeepThought/llama-p2p/muse-adaptive/prefix/`:

- `095919` (`Review-a60ff1d81`, `--muse-verifier 8 --muse-draft-tp ffn`): host fallback (`GPU greedy lattice active` absent), `91.41 t/s` decode (`3,104.2 ms` draft over 638 rounds, `1,409/4,466` accepted, `8bf158aa`).
- `100118` (local, `--muse-verifier 8 --muse-draft-tp ffn`): `GPU greedy lattice active (15 steps)`, `93.20 t/s` decode (`2,987.6 ms` draft over 638 rounds, `1,409/4,466` accepted, exact `8bf158aa` match).
- `100317` (local, `--muse-verifier 8 --muse-draft-tp full`): `GPU greedy lattice active (15 steps)`, `92.14 t/s` decode (`3,086.6 ms` draft over 637 rounds, `1,410/4,459` accepted, exact `8bf158aa` match).
- `100515` (local, `--muse-verifier adaptive --muse-draft-tp ffn`): `Muse verifier graph cache enabled` and `GPU greedy lattice active (15 steps)`, `87.41 t/s` decode (`2,913.4 ms` draft over 638 rounds, `1,409/7,198` accepted, all three validation labels intact).

### Muse DFlash2 shared CUDA streams and peer reductions

The verifier and tensor-split draft have different Meta device identities because their weight split callbacks use different model data. Reuse the draft backend when its ordered CUDA ranks match the verifier buffer. Wait for writes on each consumer stream and record the reader completion there. Preserve the existing unwrapped single-device path, and use the existing fallback for incompatible devices. This removes a host event wait and avoids recording completion on an auxiliary backend. No new switch is needed for the ordering fix.

Same Muse setup as below, 116428 prompt and 2048 generated, 1M allocation. Nsight Systems on Windows, 5 s mid-decode captures. Local artifacts in D:/DeepThought/llama-p2p/muse-adaptive/prefix/.

- 220948 vs 221841 before the stream change: with --muse-draft-tp ffn, adding --cuda-ar-peer-slots reduced the median sum of five GPU 0 intervals from conversion end to reduction add end from 715 to 450 us. First convolution projection through vocabulary projection start fell from 3372 to 3123 us. This uses the existing 208 KiB BF16 peer reads.
- 222133: removing explicit peer-slot consumer events gave 493 us for those five intervals and 3158 us to projection. Reverted. The 222344 run overlapped compilation and is excluded from throughput conclusions.
- 223015: full draft split matched short code/math/code token hashes d06044f2, 6aa77f26 and d06044f2. The scheduler test now covers five 208 KiB reductions, recapture and six queued shared inputs across distinct compatible Meta devices.
- 221841 vs 223043: both use --muse-draft-tp ffn --cuda-ar-peer-slots. Comparing 133 and 136 complete verifier-to-state transitions, median cudaEventSynchronize calls between graph launches went from 2 to 0. Median time from the last verifier kernel on either device to the first state kernel went from 948 to 417 us, or 871 to 340 us excluding recorded copies. The original 13.33 ms host wait mostly overlapped verification. Time from verifier kernel end through state kernel completion fell from 1306 to 700 us. Traced decode reached 86.17 vs 88.07 t/s at 81.3% vs 72.2% CPU load. Both accepted 1418/4396 and matched all tokens.
- Remaining median gaps in 223043: state kernels to draft kernels 1160 us, draft kernels to verification kernels 1512 us. These intervals include copies and host preparation. First draft kernel skew remains 156 us. The Windows event graph already uses one cross-device cudaGraphLaunch.
- Untraced final build, 223251 vs 223452: FFN with peer slots 91.91 t/s (61.8% decode CPU, draft 3025 ms across 629 rounds, 1418/4396 accepted). Single-GPU draft 92.19 t/s (51.1% CPU, draft 3342 ms across 632 rounds, 1415/4417 accepted). Identical token hash prefix ea3ec54d and all three validation codes. No demonstrated throughput advantage. Keep sharding opt-in. Full 1M prompt remains untested for this change.

### Muse Glimmer 1.5 30B, experimental DFlash2 tensor split

Use --muse-draft-tp off (default), ffn or full with -sm tensor and --spec-type draft-dflash2. Leave the target settings and --muse-verifier 8 unchanged. LLAMA_MUSE_DRAFT_TP accepts the same values. A single explicitly pinned draft device, mixed speculative stages or a different target do not opt into this path. Look for "Muse draft tensor split" and the second Meta() model buffer at load time.

- ffn splits gate/up output channels and matching down input channels. Replicate attention, KV and convolution to keep FFN inputs local. Five FFN reductions per block.
- full also splits attention heads and KV. Ten reductions per block. The target vocabulary projection is already sharded in the off control.
- Tested with the same 116428 prompt, 2048 generated tokens, 1M allocation and dual 3090 settings as the prefix study below. Initial development runs (before final CLI wiring) all gave token hash prefix ea3ec54d and all three validation codes. Draft rounding changed proposal counts. This tests greedy output parity on this workload only.

| Draft | Decode t/s | CPU decode | Accepted | Rounds | Draft ms/round | Draft model MiB on primary | Draft KV MiB on primary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 98.36 | 17.4% | 1415/4417 | 632 | 5.012 | 1784.23 | 45 |
| ffn | 93.68 | 47.5% | 1418/4396 | 629 | 4.802 | 1249.51 | 45 |
| full | 95.19 | 35.9% | 1416/4410 | 631 | 4.880 | 1158.10 | 22.5 |

The split reduces primary GPU memory pressure but increases total model memory because some tensors are replicated. CPU load varied. Do not infer a throughput gain from lower cumulative draft time.

Nsight Systems at 116K, earlier prefix control vs --muse-draft-tp ffn. On GPU 0, median summed time of the 15 FFN quantized matrix kernels went from 1705 to 913 us across 143 and 135 complete rounds. Both ranks launched gate/up grids of 312 blocks instead of a single 624-block grid. From first draft convolution projection start to vocabulary projection start the median fell from 3645 to 3372 us. This interval includes the transition to vocabulary scoring. FFN trace decode was 85.43 t/s with 83.1% CPU load. Same token hash and acceptance as the untraced FFN run.

In graph 17 the five 212992-byte reduction copies totaled 34.6 us per round on GPU 0 (median sum). Median summed gaps after conversion before copies and from copy end to add start were 297.4 and 373.2 us respectively. Add kernels totaled 12.8 us. GPU 1 started its first convolution projection 159.5 us later than GPU 0 at median, falling to 4.3 us skew at the first reduction add. This skew overlaps the measured gaps. Check graph launch and stream dependencies before attributing the gaps to any single cause. Local trace: D:/DeepThought/llama-p2p/muse-adaptive/prefix/220948-01-base-n15-half-gpu-width8-trace-ffntp-0-decode.nsys-rep.

Final CLI checks confirmed both split modes loaded their expected Meta() buffers. FFN repeat at 116K matched the earlier FFN tokens and acceptance at 88.49 t/s with 84.4% CPU load. Full split matched the short code/math/code control hashes. No filled 1M prompt test of sharding yet. Keep off for throughput until matched CPU trials show a win.

### Muse Glimmer 1.5 30B, fixed-eight draft projection

Keep --spec-draft-n-max 15 --dflash-gpu-greedy --muse-verifier 8. The draft still runs all 16 noncausal positions. Only the seven usable proposals need output projection and selection. Reducing n-max changes the draft inputs. Use --no-muse-draft-prefix for the previous path. Full (default), adaptive, probabilistic, DMTP and Qwen4 paths are unchanged. A separate graph type protects replay. Both GPU selection and the fallback host walk stop before padded rows.

Dual RTX 3090 NVLink, tensor split, UD-Q4_K_XL target, Q4_K_M draft, 1048576 context, F16 KV, greedy seed 42. Results below use the same prompts and generated token IDs within each group.

- 116428 prompt + 2048 generated, 632 rounds, 1415/4417 accepted. Prefix runs reached 99.23 and 97.11 t/s (CPU 16.6% and 22.2%). Opt-out reached 91.80 (46.5%) and 40bc2c220 reached 93.74 (33.2%).
- Paired 116K Nsight Systems captures, GPU 0, 140 control and 141 prefix interior rounds. Median output projection fell from 500.1 to 402.4 us. Median elapsed time from projection start through greedy selection fell from 933.1 to 796.3 us (-14.7%). Top-k grid X fell from 15 to 7, gather bytes from 3840 to 1792 and selected ID readback from 60 to 28 bytes. Traced decode was 87.52 vs 86.57 t/s (CPU 61.9% vs 69.8%).
- 1044480 prompt + 3072 generated, 840 rounds, 2231/5876 accepted. Opt-out vs prefix prefill 614.67 vs 616.37 t/s, decode 70.38 vs 75.26 t/s, cumulative draft 4736 vs 4295 ms, sampled peak 19421 vs 19415 MiB per GPU. CPU 87.5% vs 43.9% limits attribution of throughput gains. Neither output repeated a 32-token sequence. Both reached the generation cap. Code correctness was not evaluated.

Local captures, launch arguments and results are in D:/DeepThought/llama-p2p/muse-adaptive/prefix/.

### Muse Glimmer 1.5 30B, full-depth verifier comparison

Use the earlier Muse FP16 KV command with --dflash-gpu-greedy instead of --no-dflash-gpu-greedy. Keep --spec-draft-n-max 15. Add --muse-verifier 8 for the fastest observed 1M result. It computes all 15 proposals and verifies the anchor plus up to seven. This differs from changing the drafter block size. The default --muse-verifier full preserves the original width. Neither option enables graph caching by default.

--muse-verifier adaptive selects 8 or 16 rows using the product of the first four conditional probabilities (cutoff 0.20), returning the length with the token IDs in one 64-byte readback. It requests --muse-graph-cache automatically. --no-muse-graph-cache explicitly disables that cache and makes adaptive fall back to full. Only single-sequence Muse greedy CUDA DFlash2 selection with 15 proposals, minimum <= 7 and p_min zero can shorten. Host lattice and probabilistic paths are unchanged.

The cache uses at most two independent Meta scheduler/storage slots. Only 8/16 all-output batches qualify. Other sizes stay on the primary scheduler. New prompts and scheduler reservation clear slots. Input callbacks other than the empty sampler still block caching. A reported graph allocation failure disables caching and retries on the primary scheduler. This is a slot limit, not a hard byte limit. Failure injection was not tested.

Six independent prefills of 1044480 tokens, 3072 outputs each, -c 1048576 -ub 1024 -b 2048, FP16 KV, two NVLink 3090s. One run per cell. Matched replay used a separate experimental binary that samples normally then supplies the full-width reference tokens to acceptance. All three replay hashes matched. Free generation changed continuation by width, retained all three codes and showed no duplicate 32-token subsequences. CPU load varied. No statistical speed guarantee.

| Verifier | Free t/s | Replay t/s | Replay CPU | Replay accepted/drafted | Replay ms/round | Free peak MiB/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 50.42 | 49.89 | 32.3% | 2127/14148 | 65.21 | 19472 |
| Adaptive | 54.29 | 54.99 | 18.8% | 2132/10377 | 59.48 | 19633 |
| Fixed 8 | 73.28 | 63.16 | 14.1% | 2078/6944 | 48.96 | 19449 |

Free prefill 616.05-618.95 t/s. Peak memory is sampled nvidia-smi usage, excluding out-of-range startup samples. Local captures in D:/DeepThought/llama-p2p/muse-adaptive/production and matched. Only production code from the repository belongs in deployment. Never deploy the replay binary. Final API compatibility and sampler guard tidy-up tested separately on short requests.

### Muse adaptive verification trial on dd6290d58

Offline first-slot confidence (top score softmax within 16 candidates) predicted emitted length on 8547 held-out head-v2 decisions. Below 0.5 the mean was 1.99 tokens, above 0.99 it was 8.46. Keep the 15-proposal GPU drafter. In the isolated prototype, multiply the first four selected conditional probabilities in the existing greedy CUDA kernel. If the product is below 0.20, verify 8 rows including the anchor, otherwise 16. The same 60-byte transfer marks unused proposals. No new host wait.

116428 input / 2048 output, 1M allocation, FP16 KV, single sequence. Free generation changed continuation across verifier widths. Matched replay sampled normally then substituted the reference IDs for acceptance. All 15 locked runs reproduced the complete reference token hash. Only runs starting 093226 or later with cache in the name actually enabled the cache at request time. The prior no-op sampler input callback prevented eligibility. The trial exempted only the empty callback and reused the Meta scheduler cache with a three-slot limit. For the same 8/16 policy and token stream, scheduler reallocations including prefill fell from 376 to 133 (fixed 16 cached 126).

| Cached width | Locked tokens/s | Free tokens/s |
| --- | ---: | ---: |
| 16 | 66.73 (3 runs) | 66.84 |
| 8 | 67.88 (1 run) | 77.27 |
| 8 or 16 | 68.08 (3 runs) | 77.76 |

CPU 99.8-100 percent during cached decode. Adaptive saved about 2 percent vs 16 on this replay, with no compelling lead over fixed 8. A three-width policy scored 67.76 once. Free runs matched the uncached tokens for each respective policy, retrieved all three codes and had no repeated 32-token sequence. No general quality or speed conclusion. At lower CPU load without graph caching, fixed 4/8/16 and adaptive 8/16 replay measured 93.73/92.92/90.08/80.59 tokens/s, respectively, with higher CPU load on adaptive. Avoid dynamic shapes without caching.

Local evidence D:/DeepThought/llama-p2p/muse-adaptive. runs and controlled both contain free generations (controlled used the wrong binary). locked is reference replay, cached-natural is normal sampling. trial.patch and cache2.patch are research prototypes only. Never deploy replay.patch. No production changes. Next compare fixed eight and cached adaptive on distinct reference streams under low CPU load and at actual 1M depth. Validate cache ownership across requests and bound VRAM before shipping.

### Muse DFlash2 first-token head plan

Replay on the 116428-token coding prompt, 2048 output tokens, greedy, 15 proposals. Q4_K_M first-slot top 1/2/4/16 covered 436/530/590/630 of 650 rounds. BF16 covered 446/533/602/656 of 680. These are coverage ceilings on different generation paths. After correcting in-set misses offline, the next conditional row chose the reference second token 82/194 and 81/210 times. Fixed suffix boosts and best-continuation lookahead did not consistently win. Preserve the original scorer as the control.

1. Collect training records offline. Start with a single sequence. At a verifier step starting at position p, retain the draft encoder output for the last committed input at p-1, the newly sampled anchor at p, and the first draft slot gate and candidate IDs/unary scores. Label with the target choice following the anchor at p+1, including rejected proposals. Check row indices against a host replay on first prefill, zero/partial/full acceptance, rollback and SWA wrap. Never use the target activation following the anchor or any rejected suffix as input. Skip missing state. Keep data local and split by prompt family, not by token.
2. Freeze the draft. First compare existing scoring, unary-only, scalar transition calibration, and a gate + anchor-only correction. For the context variant, reuse the draft fc + hidden_norm output (6656), project with the existing frozen selector matrix (256 x 6656), and reuse the predecessor codebook row (256). Sharing the projection is a hypothesis, not evidence the feature spaces match. RMS-normalize the gate, predecessor and projected context separately. Concatenate and apply a zero-initialized bias-free 768-to-256 residual to the first gate only. Keep unary scores, predecessor multiplication, successor codebook, softcap and later slots unchanged.
3. Fit only 196608 parameters in FP32 initially. Train candidate cross-entropy on in-set labels, record misses separately, and evaluate unconditional top-1 and accepted prefix length. Compare a learned context projection or final target state only if the small version fails. Check held-out coding, math, retrieval and repetition. Test export to BF16, then Q8 only if useful. Do not train on the evaluation generations.
4. If offline gains hold, prototype opt-in GPU inference. Verify that the committed encoder row is still available on the selector device before reuse. Retain one row per sequence with ordered lifetime if necessary. Precompute the context and anchor contributions during draft work if profiling supports it. Avoid host readback, another vocabulary pass or a separate full transformer layer. Fall back to the unmodified path without valid state. Keep probabilistic selection off for this prototype until rejection uses the corrected proposal distribution.
5. Benchmark paired runs at 116K and 1M with CPU load, per-position acceptance, tokens/round, draft and verifier time, and end-to-end tokens/s. Use identical targets and flags. Require improved held-out throughput and no quality or latency regression before enabling. Only then test later-slot conditioning and DSpark-style length selection using actual measured graph costs.

Local prototype in D:/DeepThought/llama-p2p/muse-head-v1 uses meta-models/Muse-Glimmer-1.5-30B-assistant revision f8417c127ef82fd30337acd210ea2a89c9f9f65c. initial.pt stores residual weights only, not a runnable GGUF. Synthetic CPU test with real projection and codebooks reproduced all 512 scores exactly with nonzero gradients on all three inputs to the residual matrix. No trained weights or runtime speed result yet.

### Muse Glimmer 1.5 30B, review of 652e93165

Use the full-context command below with --dflash-gpu-greedy in place of --no-dflash-gpu-greedy. Keep peer slots off. The 4x16 tile and activation cache default on. Use --no-cuda-fa-gqa16 and --no-cuda-mmq-few-cache for controls. The tile requires SM 8.6, 128-wide heads, 16 queries, 16 Q heads per single KV head, aligned dense GQA and at least 32768 KV positions. Indexed KV stays on the original path.

- GPU 0 microbenchmark at 1044480 KV positions, FP16 8x8 / 4x16 / experimental 8x16 took 2288 / 2242 / 2425 us. The 4x16 output matched byte for byte. Dropped 8x16. Q8_0 took 3150 us on the original path.
- 116428 input and 2048 generated before enabling 4x16, FP16 cache on / off gave 88.60 / 88.52 t/s, identical tokens and 1397/9718 accepted. Q8_0 dense with FP16 SWA gave 81.35 t/s and 1358/10273 accepted.
- Matched traced 995736fce vs reviewed build with 4x16, 1044480 input and 3072 generated. Prefill 615.01 vs 614.51 t/s, decode 59.65 vs 60.75 t/s. Both accepted 2300/11512, retrieved all three labels and matched token SHA256. System CPU during decode 21.2% vs 40.2%. Single runs, do not infer an untraced throughput gain.
- Nsight Systems 5116 vs 5127 ms, 969 long dense kernels on GPU 0 took 2210.6 vs 2164.5 ms. Quantization calls fell from 34584 to 17362 and 85.4 to 40.4 ms. Fused RMSNorm/RoPE already active, unchanged at 24.3 ms. New trace includes 75 GPU greedy calls and 74 batched 16 KiB candidate copies on rank 0.
- Both devices without kernels or copies for 731.8 vs 836.4 ms, of which gaps over 1 ms account for 102.9 vs 228.8 ms. The 208 KiB copy to AllReduce add gap remains 270.6 vs 301.5 ms. Peer slots removed copies in a shorter trace but retained waits. Next isolate the 60-byte greedy readback to 64-byte upload gap (137.5 ms) under matched host load. Local captures in %TEMP%/llama-event-graph-20261207/muse-dense/old.sqlite and muse-review/new.sqlite.

### Muse Glimmer 1.5 30B, full-context trial

Target unsloth UD-Q4_K_XL and matching dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf on two NVLink RTX 3090s. CUDA_SCALE_LAUNCH_QUEUES=4x. Append to the target and draft arguments:

```
-sm tensor -ngl 999 -fa 1 -c 1048576 -np 1 -ctk f16 -ctv f16 -b 2048 -ub 1024 -t 4 -tb 4 --backend-sampling --spec-type draft-dflash2 --spec-draft-n-max 15 --batch-candidates --cuda-fa-stream-k-shared --cuda-ar-fuse-add --no-cuda-gdn-prepare --no-cuda-expert-pack --no-cuda-mmvq-split-gate --no-cuda-fa-balance --no-dflash-gpu-greedy --muse-causal-mask --reasoning off --seed 42 --no-cache-prompt
```

- Nsight Systems, 116428 prompt, 1M allocation, Q4_0/Q8_0 KV, ubatch 2048: 5092 ms active trace span, both devices without recorded kernels or copies for 806 ms. GPU 1 spent 1774 ms in mul_mat_q_few, 581 ms in flash_attn_ext_f16 and 241 ms in K/V dequantization. These are kernel sums, not mutually exclusive wall times. FP16 KV avoids that conversion and fit with ubatch 1024. No matched million-token quantized baseline. Target KV per rank: 6656 MiB for 13 dense layers, 58.5 MiB for 39 SWA layers. Next investigate long dense attention throughput, not just launch gaps.
- --muse-causal-mask (experimental, off by default, --no-muse-causal-mask for control) uploads physical key positions with holes and query positions and constructs the dense FP16 mask on the backend. For 1048576 keys and 1024 queries, about 4 MiB of positions replaces a 2048 MiB host mask per batch. The GPU still materializes the mask. Only single-sequence Muse causal FA, at least 32768 keys and 8 queries, no indexed rows, 2D positions or ALiBi. SWA and DFlash unchanged. Observed Meta() placement. CPU and both GPUs passed test-causal-mask, including 1048576 columns, gaps and reordered keys.
- Uncached FP16 A/B, 1044480 input tokens plus 3072 generated, no context shift. Standard vs compact: prefill 595.20 vs 614.69 t/s (1754.85 vs 1699.19 seconds), decode 58.74 vs 61.56 t/s. Last ~127K prefill 365.15 vs 384.29 t/s. CPU prefill 8.0 vs 21.6 percent, decode 9.4 vs 16.2 percent. Pinned host compute reserve 2106 vs 62 MiB. Sampled peak 19550 vs 19522 MiB per card. All generated tokens and text identical, 2300/11512 drafts accepted in both. All three synthetic codes at offsets 3000, 522000 and 1038000 occurred in order in the first 350 characters. Completion capped, implementation quality not graded. One pair only. 116428-token check matched all 2048 tokens; prefill 1631 vs 1613, decode 83.40 vs 85.98 t/s.
- Local evidence under %TEMP%/llama-event-graph-20261207/muse-million (trace), muse-full (FP16 pair) and muse-current (256K depth sweep). Harness muse-mask.py uses a repeated engineering-notes filler, token-ID prompt and local streaming completion with seed 42 and temperature zero. Allow over 30 minutes for the long request on this machine.

### Speculative prompt reuse

--spec-borrow-prompt (default on) / --no-spec-borrow-prompt. Scan for null placeholders with std::find before draft dispatch. The slot lends its existing vector to synchronous drafters until handle_last_sampled_token updates the prompt. Use persistent filtered scratch for media or other null IDs. This removes the per-round allocation and copy on text, but still searches for nulls. Static Windows CPU test-server-component passed all 282 assertions.

- %TEMP%/llama-event-graph-20261207/borrow-prompt. No-loop compact GPU greedy, 122083 prompt, 5064 generation, identical tokens (874e3f89) and 3947/7812 accepted. Copy 175.98 t/s at 41.8 percent CPU, borrow 180.36 at 37.0 percent. One pair with varying CPU load is insufficient to establish a speedup.

### Greedy DFlash2 selector and device handoff work orders, 2026-12-21

WO-G1 (implemented). --dflash-gpu-greedy / --no-dflash-gpu-greedy, default off. Select the tail of a single DFlash2 or DMTP block on the lattice backend. For each position, compute all 16 predecessor choices in parallel with strict first-maximum semantics, then follow the chain from predecessor zero. Only IDs return to the existing host output buffer. The host still synchronizes and assembles the verifier batch. Fall back to the existing lattice for sampling, positive p_min, multiple sequences, unsupported shapes, split batches or an unavailable CUDA extension. The DMTP MTP prefix is unchanged.

- Standalone test-dflash-greedy passed on each RTX 3090. Covers predecessor changes, ties, NaN in slot zero, random padded data, 1/6/15 steps and rejected layouts. Parser test passed. At p_min 0.1 the fallback matched the 256-token control. Muse 15-step math and popcount returned identical chat content and acceptance counts. GPU/CPU rates were 124.36/133.15 and 116.56/128.85 t/s respectively.
- Qwen4 no loop, seven proposals, balanced FA, mask repeat and PLE prefetch skip. 122083 prompt tokens, 6091 generated, identical token hash and 4738/9464 accepted. GPU selector 189.21 t/s at 17.6 percent CPU, host 181.44 at 30.4 percent. No speedup established. Trace recorded 186 GPU walks averaging 4.38 us. Median selector download 7.68 to 2.50 us (65536 to 24 bytes). Median time from last stream synchronization return to next upload 476 to 469 us. Do not treat the small download as elimination of the CPU dependency. Evidence under %TEMP%/llama-event-graph-20261207/selector-{gap-eos,gap-trace,muse-test,cutoff}.

WO-G2 (implemented, diagnostic only). --dflash-device-shadow / --no-dflash-device-shadow, default off. Shadow takes precedence over compact GPU selection. With one sequence, an eight-token Qwen4 DMTP block and a CUDA0 lattice on a two-device peer-capable tensor setup, the target owns alternating slots. A ready event covers selection and the 32-byte peer copy. Two consumed events guard reuse. The CPU still walks the full lattice and supplies the verifier. At target input setup the diagnostic uses the first row of real KV history and the device IDs to recompute the PLE rows on both GPUs. It checks both sets of IDs and rows against the actual host inputs. A different position, sequence or block size skips the check. This validates separate device buffers, not graph binding or removal of a host wait.

- test-dflash-greedy passed with both devices (including missing history, EOS, discarded slots, negative test and teardown with pending work) and separately on each GPU. test-arg-parser passed.
- Evidence in %TEMP%/llama-event-graph-20261207/device-shadow. Same no-loop settings as G1, 122083 prompt, identical 5064 generated tokens (874e3f89), 3947/7812 accepted for both runs, no mismatch reported through completion. Last periodic counter 1024 including warmup. Server forcibly terminated by harness after request, no destructor total. Shadow 139.83 t/s at 39.7 percent CPU, compact control 180.01 at 41.6 percent. Leave shadow off for performance. Both differ from the earlier G1 run at token 33, cause unresolved. Do not compare speeds across those different outputs.

Original G2 scope. Add context-owned double-buffered device IDs with per-slot ready and consumed events. Include the anchor and MTP prefix once. Start with one greedy sequence, fixed depth and no penalties. Keep the existing CPU batch authoritative in shadow mode. Compare token IDs, Qwen4 PLE row indices including EOS and previous-token history, and both tensor ranks over repeated graph replays and KV bucket changes. Do not reuse the short-lived CUDA pool allocation as persistent input. No changes to acceptance in this step.

WO-G3a (implemented in shadow mode). Read the anchor's preceding tokens from the target attention cells during draft submission. Queue both PLE hash kernels and pinned readbacks behind selector readiness. Check the pre-draft history against the applied verifier batch as well as IDs and rows. The updated registry entry is versioned because queue and check changed signatures. The two-device test includes a stale-history negative case and abandoned slot reuse. Both single-device tests and test-arg-parser passed.

- %TEMP%/llama-event-graph-20261207/early-shadow. With prompt reuse enabled, same 122083 prompt, 5064 generated tokens (874e3f89), 3947/7812 accepted. 176.96 t/s, 46.1 percent decode CPU. Last periodic count including warmup showed 1024/1024 already ready on both GPUs. No mismatch logged to completion. The earlier late shadow check ran at 139.83 t/s, with different CPU load and prompt copying. This is a diagnostic improvement, not evidence of production speedup.
- Actual GET_ROWS placement: token_embd.weight on Meta(CUDA0,CUDA1) with Meta indices. per_layer_token_embd.weight (10986 MiB) on CPU with CUDA_Host indices. A device-only binding cannot cover both. Next test one compact pinned readback containing the IDs and PLE rows for the CPU gather, with the ordinary token input handed off on device. Validate the current history and IDs before using staged rows. Readiness here was measured after the CPU lattice walk and host input setup, not before either. Keep CPU authority for stale, mixed or truncated batches.

WO-G3b (pending, verifier submission). Prepare position-only metadata while the selector runs. Bind the persistent IDs and PLE inputs to the existing event-linked two-rank graph. Queue the verifier behind readiness without a device spin loop. Defer host token history updates until IDs are available. Fall back before submission for short blocks, mixed batches, prompts, cancellation or unsupported samplers. Check for stale reads on graph recapture and measure the selector-to-verifier gap and end-to-end time at matched CPU load.

WO-G4 (after G3, acceptance). Compare device greedy prefix and replacement token with the server sampler in shadow mode for every prefix length. Only then drive rollback selection from device state. Verify KV positions, recurrent snapshots, EOS, context reset and subsequent requests. Keep grammar, rejection sampling and host-dependent stopping on the established path. Do not combine this change with graph scheduling experiments.

### No-loop host gaps and DFlash mask expansion, 2026-12-21

Both switches are opt-in with --no- counterparts. --dflash-repeat-mask uploads one dense mask row for single-sequence non-causal DFlash ISWA batches of 2-16 tokens at 32768+ KV cells. It expands that row with GGML_OP_REPEAT. The original host input must be retained separately because the scheduler can redirect the repeat source to its device copy. Sliding-window masks stay independent. --qwen4-ple-skip-prefetch skips the mapped row prefetch hint for up to eight tokens, preserving all lookups. Keep prefetch for cold files or memory pressure if testing shows a regression.

Qwen4 tensor split, no loop adapter, --cuda-fa-balance, DFlash2 seven proposals, reasoning off. Across seven 122083-token normal-stop runs, all 6091 output token IDs matched (101f0462 prefix), 4738/9464 accepted. Decode t/s (CPU percent) in order: control 175.55 (45.7), skip prefetch 190.54 (17.5), single row 195.56 (9.1), both 197.43 (7.0), control 192.94 (11.6), control 192.42 (11.7), both 194.33 (11.7). The last pair gained 1.0 percent at matched load. No cold-cache or multi-user throughput claim.

Paired Nsight Systems traces confirm the 1970176-byte dense upload fell to 246272 bytes (162 to 24 us). Time without recorded GPU work was 30.1 percent control and 30.5 percent combined at different CPU loads (47.8 and 60 percent). In control, median time from last stream sync return to next upload call was 549 us after the 65536-byte readback and 453 us after the 40-byte copy. Combined: 543 and 419 us. These intervals include host scheduling. Next investigate preparing position-only inputs while selector computation is outstanding. Do not mutate KV state or consume token-dependent rows before acceptance. Local evidence under %TEMP%/llama-event-graph-20261207/{gap-probe,gap-trace,gap-eos}.

### Muse Glimmer smoke tests and Qwen4 depth follow-up, 2026-12-20

Muse Glimmer 1.5 30B is now available in the local Hugging Face cache, unsloth/Muse-Glimmer-1.5-30B-GGUF at 3fd47b689ebdc2e160b537717cae869a85e1811a. Pair Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf with dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf. Draft metadata reports block size 16. Use --spec-type draft-dflash2. Tensor split, 32768 context, Q4_0/Q8_0 KV, temperature 0. Chat completions returned 649 and C++20 std::popcount with natural stops. Seven proposals measured 149.77/118.73 t/s (math/code), fifteen 159.56/135.66. Different answer lengths, one sample each. No image test. Raw completions can include self-directed text. Use chat for user-visible responses.

Qwen4 normal-stop reruns with reasoning off, 122083 prompt tokens, default/balanced FA. Base four proposals 158.52/157.87 t/s (18.3/18.5 percent CPU), loop 2 seven proposals 137.54/137.59 (22.2/31.7 percent CPU). All recovered the labels. Base seven proposals below remains fastest in these trials. With reasoning enabled both base seven modes answered the modular arithmetic question correctly. Both reached the code generation cap of 8192, 123.85/121.96 t/s, no repeated 64-token spans. This does not verify completion or rule out semantic repetition.

No-loop Nsight Systems windows (default/balanced) show 33.29/26.22 percent of the combined timeline without kernels, memcpy or memset on either GPU. CPU load varied (51.3/25.9 percent). Common gaps over 50 us included 65536-byte copy to 32-byte copy (median 747/501 us) and 40-byte copy to 32-byte copy (657/401 us). Measure host dispatch around these boundaries before assigning a cause. Local artifacts in muse-test, depth-eos, depth-think and depth-trace under %TEMP%/llama-event-graph-20261207.

### Base model vs loop 2, 2026-12-20

Build 11cfc5723. Use the same tensor split, 256000 context, Q4_0/Q8_0 KV, loop-tail benchmark settings below with --spec-draft-n-max 7. For the base model remove --loop-file, --loop and --loop-prefill-tail together. Reasoning off. Fresh servers, greedy, 122083 prompt tokens. Artifacts in %TEMP%/llama-event-graph-20261207/depth-perf (forced) and depth-eos (normal stopping).

| Base model, normal stop | Decode t/s | Tokens | Prompt t/s | Wall s | Accepted | Decode CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 176.10 | 5387 | 3364 | 67.09 | 4195/8337 | 31.4% |
| --cuda-fa-balance | 181.41 | 6091 | 3445 | 69.25 | 4738/9464 | 26.5% |

Both returned all three labels and stopped without a repeated 64-token span. This is one pair with different answers and CPU loads. Subtracting warmup counters from draft-dflash2 statistics gives 1191/1352 rounds averaging 25.68/24.83 ms including 5.57/5.40 ms drafting. The remainder includes verification, sampling and host work.

Forced 8192 tokens gave 200.26/195.26 t/s base and 119.81/118.66 loop 2 (default/balanced). Repeated closing tags or tool syntax after the base answer inflated acceptance. Do not rank configurations on those forced rates. With normal stopping the short modular arithmetic check returned 649 in all four modes. The standalone coding check reached its 4096-token cap in all modes. Discard the interrupted four-proposal run because a live server loaded on both GPUs.

### Sparse attention block balancing, 2026-12-20

Experimental --cuda-fa-balance / --no-cuda-fa-balance, default off. On GA10x sparse 256-dimension 8x8 MMA attention with a single output tile, use the device count to divide compacted KV batches across the existing grid. Keep at least one batch per block so fixup slots stay unchanged. No additional synchronization or host reads. Reduction boundaries can change FP rounding.

Nsight Systems, 122083 prompt and 1792 decode, 164-block sparse kernels only. GPU 0/1 mean time was 73.92/73.84 us control (2056 calls each) and 37.40/36.92 us balanced (2014 calls each). Both builds use 255 registers per thread. The 33280-cell backend cases passed 3/3 per GPU per mode, including Q4_0 values. Parser tests passed.

Unprofiled 122083/8192 using the loop 2 DFlash2 setup below. Balanced then control ran 120.72 vs 128.02 t/s at 13.3 vs 8.9 percent CPU, 5985/15436 vs 6105/14600 acceptance, 2206 vs 2086 draft rounds after warmup. Both recovered all labels. Output diverged at zero-based token 22 with a heading before the code. No end-to-end gain established. Prefer the original schedule for this workload. Compare on fixed tokens before further tuning. Local evidence under %TEMP%/llama-event-graph-20261207/fa-check-1220 and fa-balance-1220.

### HC post coverage correction, 2026-12-20

The initial --cuda-hc-post-pack activation log overstated coverage. Nsight Systems node traces at 122083 prompt tokens, 1792 generated tokens showed only six fused calls per GPU. The allocator frequently reuses the old residual exactly for normalized output. Permit matching addresses, shapes and strides because each thread reads its own float4 before storing. Reject other overlaps as before.

With that change, 6618/17377 packing calls on GPU 0 and 6618/15831 on GPU 1 fused in the sampled window. Many other updates already fuse with AllReduce. Mean fused time was 3.06/3.05 us vs about 3.13 + 2.68 us separately. All three trace workloads matched token hashes. Nsight Compute on CUDA0 HC_NORM_PACK nt=8 measured 24 registers/thread, zero local spills, 32 blocks of 512 threads and about 33 percent achieved occupancy in both pack variants. Small grid size limits coverage. The separate update used 26 registers and about 45 percent occupancy.

Both GPUs passed 24/24 focused tests per mode. Full unprofiled 122083/8192 control vs revised fusion gave 120.80 vs 116.76 t/s with 29.4 vs 46.3 percent CPU load. Same token hash and 6105/14600 acceptance. Keep off pending matched-load trials. Local evidence in hc-check-1220 and hc-alias-1220 under %TEMP%/llama-event-graph-20261207.

### QSA mask reuse and Qwen4 HC post packing, 2026-12-20

Both experiments default off and accept matching --no- switches. Long runs used 122083 prompt tokens and 8192 forced decode tokens, loop 2, tail 2048, tensor split, Q4_0/Q8_0 target KV, DFlash2 n=7, seed 42 and temperature 0. All six long runs matched the full token hash (e16dd2c9 prefix), all three retrieval labels and 6105/14600 accepted proposals.

- 0b4c0bf68, --cuda-fa-mask-bits. A temporary rank-0 probe sampled 124 eight-query masks. Existing wide tiles already share 16396 visits as 5015 mean distinct positions. This option saves the count pass ballots for scatter on a single wide GA10x list. Extra scratch is 15 KiB at 122880 cells. Control/bits/bits/control decode rates were 117.26/126.64/127.64/127.98 t/s at 48.8/18.5/11.6/13.2 percent CPU. No clear win under comparable CPU load. FLASH_ATTN_EXT kv=33280 passed both modes on both GPUs.
- 901fb53c7, --cuda-hc-post-pack. In the earlier expert-profile-2 decode trace, hc_norm_pack immediately followed 11826/12750 GPU 0 post kernels. Fuse the identity sigmoid-gated update with the next RMSNorm and Q8 pack for eligible 5-8 token groups. Preserve the FP32 residual and normalized streams. Path logging confirmed use. HC_NORM_PACK passed 24/24 per device per mode. Fused/control decode was 128.00/129.17 t/s at 13.3/10.2 percent CPU. One pair does not establish a speedup. Measure kernel durations and register pressure before widening this path.

Local runs are under %TEMP%/llama-event-graph-20261207 in qsa-1220, qsa-bits-1220 and hc-post-1220.

### CUDA recurrent preparation and expert packing, 2026-12-20

Code commit `ccc66f086`. The MMVQ output row bound and RMSNorm/RoPE fusion safety checks are unconditional. Three opt-in experiments accept matching `--no-` switches.

- `--cuda-gdn-prepare` gathers convolution state and GDN input nodes before allocation. Meta prepares one common order before splitting. The CUDA matcher requires compatible state stores, shapes, strides and aliases. Keep the existing fallback for other graphs.
- `--cuda-expert-pack` packs the broadcast gate/up activation once per token per dispatch, then writes the eight expert layouts. Requires 2048 input elements, eight routes and up to eight tokens in the grouped Q8_1 activation path. Down projections and separate hot/cold dispatches still have independent inputs or routing lists.
- `--cuda-mmvq-split-gate` separates gate and up reads inside the small-K single-column fused Q4_0, Q4_K and Q5_K matvec. The long run tests the switch, not the kernel hit rate.

Two RTX 3090s, Qwen4 UD-Q4_K_XL, full residency, tensor split, loop 2 with 2048-token tail, 256000 context, Q4_0/Q8_0 KV, 2048 batch and ubatch, DFlash2 seven proposals, greedy seed 42, reasoning off. Each fresh server warmed up on 1704/256 then ran the uncached 122083/8192 forced generation. Local results are under `%TEMP%/llama-event-graph-20261207/cuda-recurrent-1220`. The first four runs preceded the Meta callback lookup cache and small-K option. The final three used both code changes.

| Run | Prompt t/s | Decode t/s | Decode CPU | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| Control | 3458.3 | 125.49 | 12.2% | 6105 / 14600 |
| GDN | 3493.7 | 129.24 | 11.1% | 6105 / 14595 |
| Expert pack | 3448.0 | 126.00 | 17.1% | 6105 / 14600 |
| GDN + expert pack | 3486.1 | 129.08 | 12.6% | 6105 / 14595 |
| GDN repeat | 3402.9 | 126.81 | 15.2% | 6105 / 14595 |
| Control repeat | 3480.9 | 127.74 | 11.5% | 6105 / 14600 |
| Small-K | 3478.4 | 124.41 | 21.6% | 6105 / 14600 |

All runs recovered all three labels and matched token SHA-256 `e16dd2c9b1be5a299710ac9f60006cbe5c8a245b08cb01d6ffab12f4aedf64f0`. GDN gained 3.0% then lost 0.7% against the paired controls. Leave all three off pending more samples. A separate short run with `LLAMA_OPT_PATH_LOG=1` confirmed convolution state, GDN prologue and expert packing on the actual tensor model. The upstream DeepSeek/GLM HC weight fusion did not match Qwen4 and was excluded. Muse Glimmer has no local checkpoint in the standard HF cache and was not benchmarked.

### Windows CUDA checkpoint on `origin/cuda-allreduce-p2p-loop`

- Windows CUDA uses one event-ordered graph across both GPUs when peer capture is eligible. The segmented path covers bulk prefill and other ineligible graphs. CUDA draft handoffs wait on producer events on the consumer stream.
- The long-context configuration uses tensor split and DFlash2 depth 7 with a 2,048-token full-depth prefill tail, a 2,048-token microbatch, and a 1,024-token KV bucket. The long-mask and selected Q8_0 V-row paths apply automatically on eligible GA10x workloads.
- The latest checkpoint validated 122,083 prompt tokens and 8,192 generated tokens on two RTX 3090s. The per-segment Meta allocation change produced the same tokens and draft acceptance as the reference. See [Host dispatch at 122K context](#host-dispatch-at-122k-context) for the throughput, host CPU load, and the remaining graph cache finding.

### Earlier Milestones on `origin/cuda-allreduce-p2p`
- `01da0c16b`: WO-2 (`allreduce.cu` PTX `st.release.sys` / `ld.acquire.sys` + small-tensor register cache) + `topk_moe` bounds + DMTP draft `n_ubatch` cap.
- `65a2c4b1f`: WO-3 (D2D `t1_hidden` handoff via `h_nextn_dev` + Meta `_simple` events).
- `0c54ec626`: WO-5 (unified per-GPU CUDA graph capture across AllReduces).
- `af32693d3`: Cap `DFlash2` scored tail slots to active `n_max`.
- `72c959763`: Cache multiple allocated graphs for small contexts (`gf_cache`).
- `16b30f778`, `d62feafaa`, `2dd84fe3e`: WO-4 (Meta split-state query, sharded `TOP_K`, exact axis-0 `allgather`, async `simple -> Meta` D2D/P2P copy, sharded zero-output `PAD`, vocab-sharded `output.weight` `SPLIT_AXIS_1`, distributed two-stage GPU `top_k`/`greedy`/`logit_bias` sampling with automatic host fallback, and `dflash2` sharded selector).

### Calm-CPU Benchmarks (`CUDA_SCALE_LAUNCH_QUEUES=4x`, 2x RTX 3090)

| Case | `8d56d7816` Initial | `72c959763` Pre-WO4 | `2dd84fe3e` Baseline | Notes |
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

The twelve-slot variants reported 428-447 graph reuses, 59-60 reallocations, and 70.08-70.44 MiB of MTP compute buffers across backends. Enabling the cache preserved generated text and draft acceptance within each batching setting, for both limits. The larger cache reduced reallocations and brought throughput close to the controls. These runs show a lifetime repair and no isolated throughput gain. The runtime switches were opt-in at this checkpoint. The scheduler suite passed 449/449 cases, including the new external-view regression test.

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

Each prompt produced identical output bytes and token IDs across all eight requests. Draft acceptance was 704/1,275 on the short prompt and 716/1,225 on the long prompt. Mean host CPU during individual decode runs was 21.1-41.8%. FA alone led on the long decode workload. The short decode and long prefill differences were small or inconsistent, and the AllReduce fusion did not improve on FA alone. AllReduce fusion remains opt-in.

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

- Qwen4 tensor split defaults to 1,024-token KV buckets in single-sequence contexts of at least 128K and 512 elsewhere. Set `LLAMA_QWEN4_KV_BUCKET=512` to select the previous default or `256` for the original extent. In single-sequence runs, the indexer's pooled extent follows the KV bucket while retaining its sentinel slot. Shared draft KV views follow the source cache.
- `GGML_CUDA_META_PARALLEL_CAPTURE=1` prepares the two ranks concurrently for large unified graphs. Both ranks must finish preparation before replay. `GGML_CUDA_META_PREP_STATS=1` with `--log-verbosity 4` reports capture, instantiation, and the caller's wait for deferred preparation.
- On Windows event graphs with two SM86 devices, background preparation records a new shape after its first eager pass is queued and prepares its executable on the host in the background. Elsewhere `GGML_CUDA_META_PREPARE_WARMUP=1` requests background preparation. The next compatible replay uses the prepared executable. The cache joins pending preparation before destroying an entry or checking its captured buffer generations for reuse.
- `LLAMA_QWEN4_KV_LOOKAHEAD=1` selects the next 512-token extent up to 16 occupied cells early so the same warmup path can prepare it before the nominal boundary. This uses the larger masked extent during those steps. It does not build a separate future llama scheduler graph while replaying the smaller extent.
- Standalone Windows `llama-server` now requests Above Normal at startup. `--prio 0` explicitly requests Normal.

Before the pooled indexer was aligned to the KV bucket, the 512-token trial decoded at 126.20-126.48 tok/s versus 116.24 tok/s at 256, with different tokens and speculative acceptance. That intermediate trial still captured 33 large verifier graphs because the indexer changed shape independently. Parallel rank preparation reduced median wall time per large capture from 64.95 ms to 46.38 ms under approximately 68% host CPU load. The final aligned build and long comparison are under `%TEMP%\llama-ampere-buckets-20261207\final`. Full-model measurements of the aligned build and live priority verification were pending at this checkpoint.

### Upstream QSA row lists and CUDA fixes

Backported CUDA integer subwarp reduction and RMSNorm/MUL/RoPE fusion correctness fixes from `648018d44` and `5feeada59`. Ported the Qwen4 QSA K/V row-list path from `d521ac526` against the branch's Meta scheduler, incremental QSA inputs, and Flash Attention changes. The port reuses the existing K/V row-list kernels and shares the row index list across Meta ranks. Each GPU passed 57 top-k row selection cases and 30 selected attention cases, including Q4_0 K / Q8_0 V with one query per list and grouped prefill. The backend scheduler, sampler, and Qwen4 layer-capture tests passed.

The A/B/B/A used two RTX 3090s with NVLink, tensor split, the 122,083-token coding prompt, 8,192 output tokens, DFlash2 depth 7, the bounded MTP cache and both grouped-MoE thresholds at 4, with 256K context and a 2,048-token microbatch and full-depth loop tail.

| Run order | Prefill tok/s | Decode tok/s | Mean CPU prefill / decode | Drafts accepted / proposed |
|---|---:|---:|---:|---:|
| Row lists | 3384.06 | 118.43 | 34.9% / 30.8% | 6305 / 13202 |
| Mask | 3318.93 | 130.70 | 39.0% / 33.5% | 6501 / 11828 |
| Mask | 3316.08 | 123.90 | 40.0% / 52.1% | 6501 / 11828 |
| Row lists | 3321.19 | 105.42 | 50.4% / 100.0% | 6305 / 13202 |

Both token streams repeated within their mode and both recovered every planted label. The row-list stream differed from the mask stream from the first token, and its lower draft acceptance increased the number of verifier rounds. In the first pair, estimated decode time per verifier round was 36.65 ms with row lists and 37.06 ms with the mask. The reverse pair ran under different host loads, including sustained CPU saturation. The mask remains the default. The raw runs are under `%TEMP%/llama-event-graph-20261207/upstream-qsa-ab-20261210` and the backend tests are under `upstream-qsa-port-20261210`.

The final build keeps `LLAMA_QWEN4_QSA_ROWS` opt-in. Set it to `1` for all eligible batches or `prefill` to use grouped lists only for larger batches. The prefill setting now retains the mask for batches of up to 64 tokens total; the historical comparison below used the older limit of eight tokens per sequence and 64 tokens total. Leave the variable unset for the mask path. The existing `LLAMA_KV_ROWS_DISABLE` override disables row lists.

| Final build | Prefill tok/s | Decode tok/s | Mean CPU prefill / decode | Drafts accepted / proposed |
|---|---:|---:|---:|---:|
| Prefill row lists | 3328.08 | 127.57 | 49.0% / 38.2% | 6497 / 11856 |
| Mask default | 3125.44 | 129.00 | 82.9% / 41.0% | 6501 / 11828 |

The prefill-only mode recovered most of the draft acceptance, and the final mask run matched the initial mask runs token for token. Host load differed substantially during prefill, so the final pair does not establish a prefill gain. All modes recovered the three planted labels. The extracted C++ from the sampled full-row, prefill-row and mask responses failed the MSVC syntax check in every mode. The final build passed the scheduler, sampler, and Qwen4 layer-capture tests again. The mode checks and syntax logs are under `%TEMP%/llama-event-graph-20261207/upstream-qsa-modes-20261210` and `upstream-qsa-port-20261210`.

On 2026-12-10, tightened the `prefill` mode gate so every batch of at most 64 tokens uses the mask, including 9-64 token batches that previously selected grouped row lists. The full CUDA build and 467/467 scheduler tests passed. On the 122,083-token prompt and 8,192-token generation, one prefill-row run reached 3,505.45 prefill and 143.36 decode tok/s at 22.7% and 24.7% machine CPU. The following mask control reached 3,441.74 and 142.46 tok/s at 26.4% and 19.0% CPU. Both recovered all three labels, but row mode differed from the control at token 1 and changed acceptance from 6,582/11,258 to 6,622/10,980. The ordinary workload uses 2,048-token prefill batches and at most eight-token verifier batches, so it does not exercise the new 9-64-token boundary. Keep prefill rows opt-in: one pair with different outputs and CPU loads does not establish a throughput or quality benefit. Results and CPU samples are in `%TEMP%/llama-event-graph-20261207/prefill-rows-gate-20261210`.

An ascending-cell QSA list without the dense mask is a candidate for further work, not a proven token-identical fusion. It must deduplicate overlapping picks and tail cells, match the original mask for every query and cache layout, and preserve the attention kernel's effective accumulation behavior. Compare selected sets and attention outputs on both GPUs before a long generation; ascending order alone does not prove equal output. Do not replace Windows event-graph dependencies with peer spin waits based only on gap duration: establish forward progress under graph replay, rank delay, warmup, and competing GPU work first.

### Host dispatch at 122K context

The late-decode trace used two RTX 3090s, 122,083 prompt tokens, 8,192 generated tokens, DFlash2 draft depth 7, 1,024-token KV buckets, a 2,048-token loop tail and microbatch, tiled sparse masks, and selected Q8 V rows. In 3.08 seconds of tracing, both GPUs had no recorded kernels or copies for 397 ms in gaps of at least 100 us. The next CUDA call had yet to start for 344 ms of that time. An annotated repeat placed the largest parts of that time in backend graph dispatch, context graph preparation, and graph input setup. The timings include any time the submitting thread spent blocked or descheduled.

Each Meta subgraph now sizes its host graph and hash table for its own segment, rounded up in blocks of 32 nodes. It retains capacity when shapes alternate. The replay path continues to use the existing CUDA dependencies and tensor-view lifetimes. Check whether the frequent two- and four-segment captures come from alternating layouts sharing a cache entry before changing the CUDA graph cache.

| Run order | Prefill tok/s | Decode tok/s | Prefill CPU | Decode CPU |
|---|---:|---:|---:|---:|
| Reference | 3078.51 | 111.76 | 38.5% | 34.7% |
| Per-segment capacity | 3081.32 | 111.69 | 47.3% | 36.5% |
| Reference | 3080.62 | 113.36 | 36.2% | 33.0% |
| Per-segment capacity | 3133.17 | 112.78 | 32.7% | 30.8% |

All four runs matched all 8,192 token IDs and accepted 6,582 of 11,258 drafts. The scheduler passed 456/456 tests in each of the event graph copy, event graph peer-read, segmented peer, and segmented host modes. The decode ranges overlap. Keep the metadata sizing change as an allocation improvement. Process-wide private memory varied across runs, so it does not isolate the change. Each run recorded 189 synchronous four-segment and 33 synchronous two-segment event graph captures. Raw results and CPU samples are under `%TEMP%\llama-event-graph-20261207\host-gap\meta-capacity`.

A 2,048-output-token diagnostic with the same prompt, `GGML_CUDA_GRAPH_DEBUG=1` and verbosity 5 recorded 150 four-segment captures across nine shape keys. One key alone accounted for 120 captures and 119 warmup resets. The reset occurs when captured node properties change under the same shape key. Measure which properties change and whether the same sets recur before adding graph cache entries. The debug log is in `%TEMP%\llama-event-graph-20261207\host-gap\meta-debug`.

### Gemini host-path follow-up

Gemini evaluated async Meta host uploads, CUDA executable graph updates and broader cache reuse, cached attention-mask rows, and incremental QSA pool metadata. Their 122,083-prompt-token, 8,192-output-token run reached 3,117.63 prefill tok/s and 114.47 decode tok/s at 47.3% and 44.1% mean host CPU. All generated token IDs matched the established reference. The 2,048-token graph diagnostic recorded fewer warmup resets with the revised cache key, while the number of four-segment captures stayed close to the previous probe.

The verification rebuilt the Windows targets and ran the long request against the candidate and the saved reference binary from before the per-segment Meta allocation change. Both generated the same 8,192 token IDs, retrieved all three labels, and accepted 6,582 of 11,258 drafts.

| Build | Prefill tok/s | Decode tok/s | Prefill CPU | Decode CPU |
|---|---:|---:|---:|---:|
| Saved reference | 3170.89 | 119.55 | 22.5% | 17.2% |
| Gemini candidate | 3310.04 | 123.84 | 22.4% | 17.9% |

The candidate recorded 5 two-segment and 177 four-segment synchronous captures. The saved reference recorded 33 and 189. Deferred graph preparation waits totaled 46.7 ms on the candidate and 128.1 ms on the reference. These totals cover the full request.

The Meta uploader uses the synchronous setter for partial tensors, which owns the temporary contributor data. The scheduler test covers offset writes to ordinary and repeated shards along axes 0 and 1. Set `GGML_META_SYNC_HOST_INPUT=1` to compare the scheduler's original synchronous path with batched async copies on the same build. Run logs and half-second CPU samples are under `%TEMP%\llama-event-graph-20261207\host-gap\gemini-verify`.

| Upload mode and run order | Prefill tok/s | Decode tok/s | Prefill CPU | Decode CPU |
|---|---:|---:|---:|---:|
| Synchronous | 3227.64 | 121.87 | 18.9% | 15.3% |
| Async | 3285.93 | 120.90 | 23.3% | 24.6% |
| Async | 3258.95 | 118.04 | 30.9% | 36.2% |
| Synchronous | 2830.53 | 116.51 | 98.3% | 27.6% |

The four runs matched all token IDs and draft acceptance. The first pair measured 1.8% faster prefill with async uploads, with decode within 1%. Host CPU saturation during the final prefill makes the reverse pair unsuitable for quantifying that gain. Async remains the default, with the synchronous setting for comparisons. All four CUDA scheduler modes passed 457/457. These long runs exercised DFlash2.

### Current DFlash2 late-decode trace

The profiled build included the Gemini host changes and bounded MTP cache. It used the 122,083-token prompt, 8,192 generated tokens, two loop passes, a 2,048-token full-depth tail and target microbatch, a 1,024-token KV bucket, DFlash2 depth 7 with its MTP first stage, and async Meta uploads. The run matched all token IDs and accepted 6,582 of 11,258 drafts. It reached 111.43 decode tok/s under node-level tracing and 37.3% mean host CPU during decode. The 5.10-second capture began around output token 4,800, with 44.1% mean host CPU and a 31–68% range in the half-second samples.

- Both GPUs had no traced kernels or copies for 1,778 ms (34.9% of the window). GPU 0 alone had 599 ms of work, GPU 1 alone had 319 ms, and both had 2,401 ms. The draft scope accounted for 283 ms of the GPU-0-only time.
- In the 701 ms of common gaps of at least 100 us, 566 ms elapsed before the CUDA call supplying the next work began. Eleven llama graph rebuilds accounted for 186 ms of this time. Eight MTP first-stage rebuilds took 148 ms, two DFlash2 second-stage rebuilds took 10 ms, and one verifier rebuild took 29 ms. Input setup accounted for another 77 ms, including 51 ms in the DFlash2 stage. Host accept sampling took 0.76 ms across 102 rounds. The verifier output wait overlapped 800 of its 988 ms with recorded GPU work.
- All 101 large dual-rank verifier graphs started executing before their launch API returned. The median interval from API entry to the first recorded node was 131 us in this node-level trace. CUDA graph instantiation totaled 48 ms across 13 calls.
- The two ranks spent 47.3% and 47.6% of kernel-active time with fewer total launched blocks in flight than their 82 SMs. This is a conservative grid-size bound. Hardware warp occupancy counters were unavailable in this session. Few-row quantized matmuls led aggregate kernel time at 1,819 ms summed across the GPUs, including 474 ms in grids with fewer than 82 blocks. Floating-point matmuls and radix selection were the next largest contributors among small grids.

Inspect the MTP first-stage graph reuse keys and allocations before changing the verifier. For kernel work, test the few-row quantized matmuls and nearby operations with fixed inputs. The temporary timing markers were removed and the normal server was rebuilt. Raw data is under `%TEMP%\llama-event-graph-20261207\current-decode`.

### MTP graph reuse and DFlash2 input packing

The 122,083-token prompt and 8,192-output-token DFlash2 depth-7 workload replayed the same verifier rounds with a 1,024- or 2,048-token KV bucket on the DMTP first-stage MTP context. The verifier and DFlash2 tail kept their original settings. All four runs matched the full token stream and accepted 6,582 of 11,258 drafts. The 1,296 logged top-three MTP candidate IDs, probabilities, and scores also matched exactly between the first control and the wider-bucket run.

| Run order | First-stage KV bucket | Prefill tok/s | Decode tok/s | Mean decode CPU |
|---|---:|---:|---:|---:|
| Control | 1024 | 3286.56 | 119.00 | 33.1% |
| Wider bucket | 2048 | 3351.01 | 118.99 | 35.0% |
| Control repeat | 1024 | 3304.33 | 118.13 | 29.6% |

At the KV boundary near position 126,976, the MTP context missed once for each catch-up width from 1 through 8 tokens as its attention and pooled-indexer inputs changed shape. The wider bucket reduced misses from 12 to 8 over the instrumented 2,000-position interval. It did not resolve a throughput gain, so the experiment retains the original bucket setting.

In the separate setters and allocation probe, 12 MTP misses took 176.3 ms across setup, reset, model graph construction, and scheduler allocation. Scheduler allocation accounted for 174.2 ms and model graph construction for 1.7 ms. Time the allocator's split, reserve, buffer allocation, and synchronization phases separately before choosing a reuse strategy. The DFlash2 base/SWA attention input setter accounted for 188.5 ms out of roughly 190.5 ms of timed DFlash2 input work over the window. Measure the base and SWA masks separately before changing the representation or staging path. Logs with the candidate scores, CPU samples, and phase timings are under `%TEMP%\llama-event-graph-20261207\host-gap\mtp-reuse`.

### Host allocation and attention input plan

1. Break down MTP cache misses at the 1,024-token boundary. Time backend split planning, synchronization, CPU reservation, device and pinned-host buffer allocation, and Meta view setup separately. Record per-slot byte sizes and distinguish first use from eviction or growth. Use the same verifier inputs and candidate scores as the previous probe.
2. Target the largest allocation phase. If buffer growth dominates, give the common small MTP batch shapes reusable storage sized for the current and upcoming KV extent. Use a byte budget, retain the 16-token limit, and keep bulk prefill on the primary scheduler. If the fence dominates, retire a slot behind a completion event and reuse it after the event fires. If split planning or view setup dominates, cache the compatible plan with its graph-owned views. Try preparing one upcoming bucket during verifier execution only after graph preparation can be isolated from the live scheduler and KV state.
3. Time base and sliding-window input packing separately inside the DFlash2 attention setter. Measure row selection, mask filling, and uploads. First test retaining stable row metadata and updating only rows affected by appends, rollback, or shifts. For the single-slot path, test a batched GPU kernel that expands compact positions and bounds into the exact masks. Compare against vectorized host fills. If uploads still cause a host fence, use two pinned staging slots with copy-completion events and reuse each slot after its event.
4. Compare each change independently with the established 122,083-prompt-token and 8,192-generated-token DFlash2 run. Check mask and index parity across a bucket boundary, rejected drafts, and sliding-window wrap. Check draft IDs and scores on the same verifier inputs, token output, peak VRAM, CPU load, and the median and p95 of boundary stalls. Run the scheduler and sampler tests and repeat under comparable CPU load before enabling a candidate by default.

### Meta split-state and DFlash2 mask experiments

The detailed MTP probe attributed 117.9 ms to tensor binding across 12 misses. Reservation took 12.9 ms, split planning 0.45 ms, and the explicit allocator fence 0.03 ms. Within binding, resolving Meta split state dominated. The graph-owned tensor initializer assigned its slice pointer after caching the tensor metadata. Subsequent lookups saw a stale snapshot and cleared split-state entries for the entire buffer.

Refreshing the still-valid snapshot at the pointer assignment reduced invalidations from 1,454 to 10 across ten matched late-decode allocations. Median allocator time fell from 11.67 to 1.80 ms, and the largest sampled miss fell from 13.52 to 3.59 ms. Split-state resolution fell from 99.12 to 2.95 ms in the sample. Decode increased from 119.43 to 121.06 tok/s at 30.5% and 30.7% mean decode CPU. Peak dedicated memory matched to the sample resolution at 20,160 and 18,836 MiB on the two ranks. The runs matched all 8,192 tokens and accepted 6,582 of 11,258 drafts.

The DFlash2 input breakdown measured 135.9 ms for the base attention mask, 24.5 ms for the sliding-window mask, and less than 1 ms for their index setters over the sampled interval. Uploading one non-causal base row and repeating it on the GPU produced exact sampled mask rows and the same token stream. Median host mask preparation fell from 297–299 to 248 us, while decode was 121.59 tok/s against 121.66–122.69 for the controls. The GPU expansion experiment was removed.

The kept DFlash2 change allows the existing sequence bitmap path for non-causal 2D positions. Base mask visibility in that case depends on sequence membership. Median preparation fell from 308 to 70 us and p95 from 409 to 90 us over 432 sampled masks per run. All eight rows matched byte for byte in each of 56 checks. The bitmap run reached 125.05 decode tok/s with mean decode CPU at 18.5%.

The final combined validation used tensor split on two RTX 3090s, two model loops, DFlash2/DMTP depth 7, a 2,048-token full-depth prefill tail and microbatch, 1,024-token KV buckets, and a 256K context. The 122,083-token prompt ran at 3,404.08 tok/s and the 8,192-token decode at 125.63 tok/s. Mean host CPU was 22.7% during prefill and 19.1% during decode. Peak dedicated memory matched the allocator control on both adapters. All generated token IDs and all 1,296 sampled candidate IDs, probabilities, and scores matched the reference exactly. The decode rate is a single observation under lighter CPU load than the allocator A/B pair above.

The normal server binary was rebuilt after removing the probes. The backend scheduler, backend sampler, and Qwen4 layer-capture tests passed. Logs and CPU/VRAM samples are under `%TEMP%/llama-event-graph-20261207/host-gap/allocator-attn`.

### DFlash2 first-fork coverage

An observation-only probe recorded the DFlash2 stage of DMTP on the same 122,083-token prompt and 8,192-token greedy generation. All output token IDs and draft acceptance (6,582 of 11,258) matched the reference. The probe recorded 1,609 lattice starts and matched each to the emitted target token at its absolute position. Confidence is normalized over the selector's 16 candidates. Mean decode CPU was 36.5% during the instrumented run and 19.1% during the reference. Use the reference rate of 125.63 tok/s to price the extra work, rather than interpreting the probe throughput as tree overhead.

At the first position with confidence at or below 30%, 401 verifier steps would have widened. The target reached the fork in 123 steps and chose a token other than the primary draft in 97. Verifying a matching alternate row could commit one more token beyond the correction token already returned by the linear verifier.

| Total choices at the fork | Alternate hits out of 97 | Extra commits per widened step | Break-even extra time per widened step |
|---:|---:|---:|---:|
| 2 | 18 | 0.045 | 0.36 ms |
| 4 | 34 | 0.085 | 0.67 ms |
| 8 | 55 | 0.137 | 1.09 ms |

With one extra continuation row per alternate, the lattice predicted a matching continuation in 8, 20, and 29 of those hits. That raises the projected budgets to 0.52, 1.07, and 1.67 ms, respectively, at the cost of more verifier rows. The budget is the total projected extra commits divided by the reference tokens/s and the number of widened steps. This replay holds the original draft trajectory fixed and does not measure wider-batch latency.

Keeping the row count fixed by replacing the farthest linear row with one alternate at 30% recovered 18 tokens and lost 3. The same replay at 50% recovered 83 and lost 29, yielding 54 net tokens and a 0.58 ms budget on 741 changed steps. This is the smallest useful pilot if tree verification is revisited. Broadening to eight choices at 30% projects only 0.67% more useful tokens at zero extra cost. Keep the linear verifier for now. Raw logs, CPU samples, and the threshold sweep are under `%TEMP%/llama-event-graph-20261207/host-gap/fork-coverage`.

### Verifier SM utilization

Nsight Systems 2026.6.1 captured 3.13 seconds near output token 4,800 of the same long workload. CUDA reports 82 SMs per adapter. Q8_0 few-row matmuls with fewer than 82 blocks took 168 ms on rank 0 and 141 ms on rank 1 in summed kernel time. The two common small grids had 17 and 32 blocks and 68 KiB of shared memory per block. Grouped Q4_K gate/up and Q6_K down kernels had 2,048 launched blocks and about 40 and 34 us median kernel time per rank. Launch geometry does not show how many routed blocks exit early or how many warps are eligible to issue.

Matching the ordered collective launches by grid geometry gave 7,826 pairs. Rank 1 started later in about 52% of pairs, and absolute start skew was 8.5 us median and 37.0 us p95. Across both GPUs, 31% of the capture had no tracked kernel, copy, or memset. Several of the longest common gaps overlapped pinned-host allocation/free or CUDA graph setup. The capture averaged 43.6% host CPU during decode. Hardware counters for achieved SM occupancy and eligible warps were unavailable on both devices.

On SM86, `GGML_CUDA_MMQ_FEW_SINGLE_STAGE=1` selects a one-stage shared-memory buffer for eligible Q8_0 and grouped Q4_K, Q5_K, and Q6_K few-row kernels when each warp has at most one chunk of work. It keeps the existing warp-to-output mapping and accumulation order. In the candidate trace, the grouped Q6_K down projection used 15 KiB per block instead of 45 KiB. The 32-block Q8_0 projection used 34 instead of 68 KiB. The 17-block, 8,192-by-260 Q8_0 hyper-connection projection has a longer reduction and was outside this optimization.

| Matmul | Control medians across ranks | Single-stage medians across ranks |
|---|---:|---:|
| Grouped Q4_K gate/up | 40.22 us | 38.27-38.43 us |
| Grouped Q6_K down | 34.19-34.27 us | 27.94-28.13 us |
| Q8_0, 32 blocks | 5.34-5.70 us | 4.67-5.06 us |
| Q8_0, 384 blocks | 21.54-21.95 us | 18.72-18.75 us |

In the first unprofiled A/B/B/A series, control ran at 116.66 and 119.32 decode tok/s with 52.9% and 31.8% mean decode CPU, and single-stage ran at 110.29 and 115.41 tok/s with 80.1% and 57.8% CPU. All runs matched the 8,192 reference token IDs and accepted 6,582 of 11,258 drafts. The selected backend operation suite passed 145 cases per GPU, and the scheduler, sampler, and Qwen4 layer-capture tests passed.

After rebuilding with only the single-stage change, the final control and candidate ran at 115.61 and 115.02 decode tok/s with 49.7% and 60.5% mean decode CPU. All eight long runs, including the two profiled runs, matched the reference tokens and draft acceptance. The kernel savings are measurable, and the varied host load leaves the end-to-end effect unresolved. The single-stage path is now enabled for eligible SM86 shapes.

The existing MMVQ path increased the grid of the 8,192-by-260 Q8_0 projection from 17 to 130 blocks. With 24 distinct weight matrices in the graph to avoid measuring one L2-resident layer, eight-row MMQ replay took 11.72-11.78 us per projection across the ranks. MMVQ took 16.32-17.94 us including packing and replay. The five-row case also regressed on both GPUs. The alternate dispatch was removed. The full-model captures, per-rank launch analysis, and isolated A/B are under `%TEMP%/llama-event-graph-20261207/profile-sm-20261209`.

### Split-K and independent projections on SM86

The elevated 8.11-second decode capture recorded hardware counters on CUDA0. GPU Active averaged 75.0%, SMs Active 36.5%, and Compute Warps in Flight 8.95% of capacity across the capture and 9.99% inside the verifier windows. The profiler returned `NVPA_STATUS_INVALID_ARGUMENT` for CUDA1 counters. Both devices have CUDA kernel traces.

The 8,192-by-260 Q8_0 projection launches 17 blocks per rank. With 24 distinct weight matrices and five or eight verifier rows, contiguous four-way split-K brought replay from 11.70-11.76 us to 9.46-9.54 us across the two GPUs, including the reduction kernel. The maximum synthetic output delta was 3.34e-6. The long workload used 122,083 prompt tokens and requested 8,192 generated tokens with DFlash2 depth 7, the two-loop setting, tensor split, and blocking CUDA sync.

| Run order | Prefill tok/s | Decode tok/s | Mean decode CPU | Accepted / proposed |
|---|---:|---:|---:|---:|
| Control | 3350.54 | 136.43 | 18.6% | 6501/11828 |
| Contiguous split-K | 3421.36 | 131.11 | 17.9% | 6455/12146 |
| Contiguous split-K | 3474.34 | 131.24 | 22.6% | 6455/12146 |
| Control | 3419.58 | 136.08 | 17.7% | 6501/11828 |

The two control streams matched. The two candidate streams matched each other and first diverged from the control at token 44. Mean decode throughput dropped 3.7% with this variant, so it was discarded. Artifacts are under `%TEMP%/llama-event-graph-20261207/decode-sm-metrics-20261210-000710`, `sm86-split-k-20261210`, and `sm86-split-k-ab-20261210`.

Moving each of the original four warp stripes into its own block retained the original accumulation order. The ordered device reduction kept the isolated outputs byte-identical. Median replay was 10.18-10.31 us versus 11.69-11.77 us in its control. In the long A/B/B/A, every run matched all 8,192 token IDs and accepted 6,501 of 11,828 drafts.

| Run order | Prefill tok/s | Decode tok/s | Mean decode CPU |
|---|---:|---:|---:|
| Control | 3395.39 | 128.95 | 39.8% |
| Fixed-order split-K | 3453.71 | 135.47 | 21.2% |
| Fixed-order split-K | 3377.06 | 136.42 | 23.3% |
| Control | 3418.02 | 122.20 | 66.6% |

The fixed-order runs landed near the 136.08-136.43 tok/s controls from the earlier, quieter comparison. The later controls ran under heavier host load. The long throughput data cannot isolate the effect of the kernel change. Artifacts are under `%TEMP%/llama-event-graph-20261207/sm86-split-k-exact-20261210` and `sm86-split-k-exact-ab-20261210`.

An isolated one-device CUDA graph replayed Q8_0 projection pairs sharing one input with five or eight verifier rows. A second stream forked before the pair and joined before the next pair. Timing includes both activation packs and the graph dependencies. All compared outputs were byte-identical.

| Outputs per pair | Sequential replay | Two-stream replay |
|---|---:|---:|
| 512 + 512 shared expert shape | 12.90-12.97 us | 10.14-11.07 us |
| 4096 + 256 attention projection shape | 21.66-21.88 us | 19.44-19.91 us |

All shapes had 2,048 input values per row. The trace showed 56 adjacent shared expert pairs per rank in a verifier graph, equivalent to roughly 0.1-0.15 ms per replay from the isolated timings. The large and small attention projections have intervening nodes in the model graph and were left out of the production-graph test. Isolated artifacts are under `%TEMP%/llama-event-graph-20261207/sm86-overlap-20261210`.

The Windows two-rank event graph forked 56 adjacent shared expert pairs per rank and joined each pair before SwiGLU. The captured kernels overlapped for about 0.22 ms per rank per verifier replay. The split-K version used 68 single-warp blocks and 17 KiB of shared memory per block. The original projection took 10.14-10.21 us per rank. In the combined run, the split projection and its ordered reduction took 9.34-9.38 us from matmul start to reduction end.

| Nsight run order | Matched verifier replays | Median replay | p95 replay | Decode tok/s | Mean decode CPU |
|---|---:|---:|---:|---:|---:|
| Shared expert overlap | 207 | 28.576 ms | 29.473 ms | 122.07 | 45.0% |
| Control | 205 | 28.707 ms | 29.502 ms | 123.03 | 35.7% |
| Overlap and fixed-order split-K | 208 | 28.697 ms | 29.636 ms | 126.96 | 24.7% |

Each compared replay contained 226 all-reduce additions. All three runs matched all 8,192 generated token IDs and accepted 6,501 of 11,828 drafts. Overlap shortened the median replay by 0.131 ms (0.46%). Adding split-K increased median internal gaps from 3.249 to 3.431 ms, and the combined median replay was within 0.010 ms of the control. Host load varied across runs and the measured replay gain is too small to establish a decode throughput gain from the end-to-end timing. The regular dispatch stays in use. The two-stream and fixed-order split-K prototypes, CUDA traces, and replay analysis are under `%TEMP%/llama-event-graph-20261207/sm86-meta-overlap-20261210` and `sm86-meta-overlap-trace-20261210`.

The hidden-state handoff control reached 128.42 decode tok/s at 41.3% machine CPU with 6501/11828 drafts accepted. The local-tensor candidate reached 139.68 tok/s at 31.3% CPU with 6591/11200 accepted. Outputs first differ at token 232. The candidate is opt-in via --dflash-local-h-nextn pending direct row comparison, repeated runs, and a trace of the 64.03 MiB copy. Results are in %TEMP%/llama-event-graph-20261207/handoff-ab-20261210.

The following experimental CLI switches are implemented disabled by default: --dflash-local-h-nextn, --qwen4-indexer-indirect, --dflash-meta-async-copy and --cuda-ar-peer-slots. The indexer path is restricted to single-sequence Qwen4 with CUDA Meta devices and F32 or Q4_0 indexer storage. The selector path changes small Meta-to-CUDA transfers only. The peer-slot path uses separate 32 KiB outbound buffers and explicit per-slot consumer events.

On 2026-12-10 the server and backend test targets built and all switches appeared in server help. The four indirect indexer cases passed on CPU and each RTX 3090 for F32 and Q4_0. The scheduler suite passed 467/467, including eight small Meta-to-CUDA copy configurations and a 32 KiB peer-slot test with repeated and queued unified graph replays. A short deterministic model smoke test with the loop and DFlash2 enabled generated the same 256-token text with all three new switches off and on; both accepted 179 of 527 drafts. Logs and responses are in %TEMP%/llama-event-graph-20261207/gpu-correctness-* and test-sched-peer-selector-20261210.log. This smoke test does not establish which eligible branches were taken in the model, long-context parity, cross-replay stress safety, or performance. Keep the switches opt-in pending those checks.

Later on 2026-12-10, `LLAMA_OPT_PATH_LOG=1` confirmed Q4_0 indirect indexing, the small async Meta-to-CUDA copy, and 32 KiB AllReduce peer-slot graph capture together in the actual long workload. The usual 122,083-token prompt and 8,192-token greedy decode used 256k context, tensor split, loop 2 with a 2048-token prefill tail, and DFlash2 n_max 7. All seven runs returned the same 8,192 token IDs, retrieved all three context labels, and accepted 6,582/11,258 drafts. This is parity with the control, not an independent proof of generated code correctness or of arbitrary concurrent replay safety.

| Mode | Prefill tok/s | Decode tok/s | Machine CPU prefill/decode |
|---|---:|---:|---:|
| Combined | 3374.34 | 143.81 | 22.8% / 17.0% |
| Control | 3411.91 | 142.93 | 32.2% / 18.7% |
| Peer slots | 3435.30 | 140.29 | 29.3% / 21.0% |
| Indirect indexer | 3408.66 | 147.31 | 21.7% / 16.9% |
| Async selector | 3469.89 | 146.49 | 21.0% / 11.7% |
| Combined | 3325.61 | 139.61 | 28.9% / 31.1% |
| Control | 3337.04 | 138.88 | 44.5% / 31.3% |

Logs, raw output and CPU samples are under `%TEMP%/llama-event-graph-20261207/opt-path-long-20261210`. A similar-load combined/control pair differs by 0.73 decode tok/s, while CPU load varied substantially across the individual trials. These measurements do not establish a reliable performance win; keep the switches opt-in.

With `--qwen4-indexer-indirect --dflash-meta-async-copy --no-cuda-ar-peer-slots` and `LLAMA_DMTP_DEVICE_STATE_EARLY=1`, one further long run confirmed the early update was active and produced the same 8,192 tokens, all three labels, and 6,582/11,258 draft acceptance. It measured 3,252.15 prefill tok/s and 149.08 decode tok/s, with 41.4% prefill and 15.4% decode machine CPU. The prior combined run at 17.0% decode CPU measured 143.81 decode tok/s. The configuration differs in two settings and this is one run, so the result does not isolate the effect of early update or peer slots. Logs, output, and CPU samples are under `%TEMP%/llama-event-graph-20261207/early-no-peer-slots-20261210`.

### Meta external view pool exhaustion at 325K

Two Unsloth runs at 325,000 context stopped during generation at `ggml_new_object`: a tensor metadata allocation needed 94,576 bytes from a 94,208-byte context. A focused scheduler test allocating 600 external views over one Meta buffer reproduced the exact 257th-view assertion. Meta compute tensor containers now add 256-tensor host metadata contexts as needed, preserve previously allocated tensor addresses, and reset the extra contexts with the existing rotating compute container. The CUDA build and 468/468 scheduler tests passed; the new test reads back all 600 views after growth.

A full-model 325K run with Q4_0 K/V, tensor split, DFlash2 depth 7, loop 2, MTP cache, the vision projector and `-ub 2048` completed a 122K-token prefill but failed after 655 generated tokens when CUDA0 could not allocate 243.88 MiB. This was a separate VRAM failure, not the metadata assertion. With `-ub 512`, two successive requests in the same process each completed a 122,082-token prompt and 2,048 generated tokens without either failure. They use fresh prompts and do not prove prompt-cache or all sampler configurations. Logs are in `%TEMP%/llama-event-graph-20261207/meta-pool-325k-20261210` and `meta-pool-325k-ub512-20261210`.

After testing, installed the matching `ggml-base.dll` into `D:/DeepThought/llama-p2p/build/bin/Release`, the directory used by Unsloth Desktop, with the prior DLL retained as `ggml-base.before-meta-pool-20261210.dll.bak`. The server, llama, ggml, CPU, and CUDA binaries in that directory matched the tested build before the replacement.

### Qwen4 prefill compute buffer lifetime

#### Decode VRAM follow-up (2026-12-11)

The Unsloth crash after a 223,389-token prompt was a CUDA0 allocation failure during decode, even though target prefill reclamation had run. The last failed allocation requested 444.96 MiB. The log does not show the amount of VRAM still free. The earlier 325K-context validation used a 122K-token prompt and did not cover this occupancy.

The existing `--no-mmproj-offload` option keeps the image encoder on CPU and completed a 224,409-token prompt plus 2,048 output tokens at 325K context. New disabled-by-default experiments `--mmproj-reclaim-compute` and `--qwen4-reclaim-mtp` reset the vision-only encoder scheduler and the MTP scheduler after prompt processing. The vision scheduler is rebuilt when another image is encoded; before a later image, the target and MTP decode schedulers are released if the target prefill transition is enabled. Audio and combined vision/audio encoders are excluded. A GPU vision run with both flags also completed the 224,409-token workload, with identical output token IDs and draft acceptance to the CPU-encoder run. Median sampled decode use was 23,321/21,207 MiB on GPU0/1; this is close to the GPU0 limit and does not prove the original request will fit.

At 8K context, two successive image requests matched the control text and acceptance for each of the vision-only, MTP-only, and combined flags. GPU dedicated-memory samples after the first request were 14,933/13,325 MiB for control, 14,711/13,353 MiB for vision-only, 14,899/13,289 MiB for MTP-only, and 14,649/13,289 MiB for combined. These process-wide Windows counters include background activity. The loaded vision compute reservation was 248.10 MiB GPU plus 24.93 MiB CPU. Logs and comparison scripts are in `%TEMP%/llama-event-graph-20261207/decode-vram-image-isolation-20261211` and `decode-vram-223k-20261211`. These tests did not measure the DFlash scheduler independently.

For the 224,409-token prompt, an isolated CPU-mmproj comparison measured median decode memory of 23,197/21,945 MiB without MTP reclamation and 22,463/21,207 MiB with it, savings of 734/738 MiB. The two runs generated the same 2,048 token IDs and accepted 1,368 of 4,746 drafts. Decode rates were 74.16 and 73.65 tokens/s, with mean machine CPU during decode 23.3% and 15.3% respectively; these are single runs under variable load. The GPU-mmproj plus both reclaim options reached 74.22 tokens/s and also matched token IDs and acceptance. CPU-mmproj plus MTP reclamation offers the most decode headroom tested; its image-encoding speed is a separate tradeoff.

With CPU-mmproj, two successive test image requests completed in 7.14 and 6.11 seconds of prompt processing versus 2.27 and 1.40 seconds in the GPU control. They produced equivalent descriptions but different wording and draft acceptance, so image outputs are not bit-identical between CPU and GPU encoders. Raw logs and results are in `%TEMP%/llama-event-graph-20261207/decode-vram-image-cpu-20261211`.

The final `build-p2p` server build passed 469/469 backend scheduler tests. The updated binaries have not been installed into the Unsloth Desktop binary directory.

The normal fused `ggml_top_k_mask` output is `[n_kv, n_tokens]`, F16 with Flash Attention, and is mirrored on the two Meta ranks. At a 325,120-cell reservation it is 1,270 MiB per rank for 2,048 tokens, versus 4.96 MiB for eight tokens. The cited large-buffer TODO belongs to the non-fused scatter fallback, not the normal fused path. `sched_reserve` reserves a worst-case prefill graph and the allocator grows buffers but does not shrink them on the decode graph. Tensor lifetimes can reuse the larger allocation, so the difference between mask sizes is not necessarily the amount reclaimable from the whole buffer.

On 2026-12-10, loaded the 325K tensor-split loop-2 DFlash2 setup with Q4_0 K/V, MTP cache and vision projector, then generated 128 tokens from a short prompt. Windows dedicated-memory counters measured GPU 0/1 at 19,367.4/17,016.9 MiB on load and 19,663.6/17,293.1 MiB after decode with `-ub 512`; with `-ub 2048` they measured 21,299.9/18,949.5 MiB on load and 21,632.1/19,261.7 MiB after decode. Target Meta compute reservation was 1,291.79 MiB versus 3,222.16 MiB per rank. This roughly 1,932 MiB difference includes other microbatch-dependent tensors and is not a mask-only or bit-identical A/B. Raw data is under `%TEMP%/llama-event-graph-20261207/qsa-mask-memory-20261210`.

An opt-in decode transition that synchronizes outstanding work, safely retires the prefill scheduler and cached graphs, and allocates a right-sized decode scheduler could reclaim part of the reservation without changing the prefill microbatch. It must invalidate CUDA graph executables and scheduler-owned views before freeing buffers, preserve output and target-to-draft references, support later prompt processing by reallocating, and measure transient peak allocation. Test repeated requests, cached-prefix and multimodal paths, rejected drafts, exact token parity, dedicated VRAM, and decode throughput. No such reclamation has been implemented or proven yet.

Implemented `--qwen4-reclaim-prefill` as a disabled-by-default single-slot Qwen4 tensor-split server experiment. After prompt sampling it synchronizes target and draft consumers, joins and clears target CUDA graph preparation and executables, invalidates graph results, and replaces the target scheduler. Before a subsequent large prompt it also clears the MTP cache and target compute buffers so the prefill graph can grow again. Unsupported backends leave the scheduler unchanged. The CUDA build and 469/469 backend scheduler tests passed, including CUDA graph-cache clearing and replay.

On the 256K long workload, flag-off and flag-on runs matched all 8,192 token IDs and accepted 6,582/11,258 drafts. Median dedicated decode memory on GPU 0/1 fell from 20,134.0/18,809.6 MiB to 17,723.4/16,403.0 MiB. Prefill was 3,331.57 vs 3,347.67 tok/s and decode was 144.27 vs 142.05 tok/s; mean machine CPU during decode was 21.5% vs 30.6%, so the throughput difference is not isolated. Samples and responses are under `%TEMP%/llama-event-graph-20261207/reclaim-long-20261210`.

After the final CUDA stream-map cleanup, a reverse-order repeat again matched all token IDs and draft acceptance. Flag-on/off decode was 145.45/145.25 tok/s at 22.0%/21.6% machine CPU, with the same respective median decode VRAM figures above. Prefill was 3,366.15/3,392.95 tok/s. This pair does not show a meaningful decode throughput change. A three-request cached-prefix and fresh-follow-up check also matched 256 tokens per request on the final build.

At 325K, Q4_0 K/V, `-ub 2048`, loop 2, DFlash2 and vision projector, a short-prompt run went from 21,299.9/18,949.5 MiB after load to 18,283.4/15,916.9 MiB after decode. A 122K-prompt/2,048-generation test completed, but a second fresh request initially failed allocating the large prefill buffer; clearing the target and MTP graph caches before the next large prompt allowed two such requests to complete. Three shorter tests including a reused 3,252-token prefix and a fresh follow-up matched flag-off tokens and text. The 325K long tests do not prove parity against flag-off, because the flag-off `-ub 2048` run ran out of VRAM, and they do not establish how much memory remains free throughout long generation. Keep the option experimental and validate multimodal input and longer multi-request workloads before making it default. Logs are under `%TEMP%/llama-event-graph-20261207/reclaim-325k-20261210`, `reclaim-memory-325k-20261210`, and `reclaim-cached-prefix-20261210`.

### Programming and math quality check

On 2026-12-10, compared the current build using tensor split, loop 2 with a 2,048-token prefill tail, DFlash2 depth 7, early DMTP device state, indirect Qwen4 indexer, async DFlash handoff, and peer slots disabled against the same build and model using layer split, no loop and no speculative decoding. Both used greedy sampling and seed 42. Context was 256K for the current configuration and 32K for baseline; the longest prompt used 24,317 tokens.

Both configurations passed four generated Python functions (lower bound, interval merging, longest unique substring, and bracket matching) against 600 identical seeded randomized inputs per function. Both produced C++20 solutions to the earlier long-context digest task that compiled with MSVC and passed the 12 saved reference cases. Both answered 7/8 arithmetic, algebra, fraction, combinatorics, probability, congruence, discount and recurrence questions correctly. For the recurrence `a_1=2, a_n=3*a_(n-1)+1`, both answered 163 instead of 67 for `a_4`. Two answers initially hit a 128-token cap and were rerun for both configurations at 512 tokens; both then answered correctly. Several answers included explanations despite a final-answer-only instruction. This small deterministic test is a sanity check, not a general quality benchmark. Responses and test harnesses are under `%TEMP%/llama-event-graph-20261207/quality-program-math-20261210` and `quality-program-math-retry-20261210`.

### Decode follow-up in implementation order

Use the two-RTX-3090 tensor-split DFlash2 depth-7 configuration with the 122,083-token prompt and 8,192 generated tokens. Keep loop depth, KV bucket, quantization, and optional kernels fixed. Measure unprofiled throughput and host CPU alongside short matched traces around late decode. Keep the current event-ordered and segmented fallback paths until each candidate proves parity and a benefit. Track token IDs, draft acceptance, prefill throughput, and peak dedicated memory.

1. **Remove the full hidden-state handoff copy.** Label scheduler transfers with the source tensor and rank, then verify that the 207 off-graph 64.03 MiB copies come from the MTP hidden buffer. Resolve the consumer through its model devices and prefer a full-layout local tensor for the CUDA0 drafter, following the layer-input resolver. Preserve the Meta-to-simple producer wait and consumer completion record, including the synchronization fallback. Do not unwrap a physically sharded hidden tensor. Verify that the copy disappears and that repeated drafts, rejected drafts, readback, and buffer reuse remain correct across a KV boundary.
2. **Remove the QSA pooled-key repack.** The verifier launches 14 large pooled-key gathers per rank, totaling about 1.02 ms per replay on CUDA0. Pass the pooled-cache view and cell IDs to an indexed lightning indexer path so its CUDA tile reads the needed rows directly. Keep existing CPU and non-indexed paths as references. Validate strides, interleaved key-gate storage, padding, pool reuse, and QSA row-list opt-ins. Compare index scores, selected cells and candidate IDs before measuring the full request.
3. **Remove host synchronization between DFlash2's sharded head and local selector.** In the 17 adjacent replays of graph IDs 443 and 446, the median interval before the selector was 313.7 us with six small D2D transfers and six stream synchronizations. The selector itself spanned about 77 us. Instrument the split scheduler with tensor names and the reason for each synchronization. For GPU-resident compatible inputs, test grouping transfers and substituting producer/consumer events or same-stream ordering where slot lifetime allows it. Keep the selector on CUDA0 and preserve the lattice readback. If copies still dominate, test aliasing a local mirrored view of the compact gathered candidates or capturing the transfer and selector as part of the producer graph. Avoid duplicating the full selector weights. The two vocab-indexed predecessor/successor tables occupy 64.41 MiB each in the current GGUF, in addition to the 0.53 MiB hidden projection.
4. **Prototype alternating outbound BF16 slots for the 32 KiB AllReduces.** The matched verifier cohort has 3.253 ms of median internal common gaps. The copy-to-add intervals provide a target for the experiment, and the trace alone cannot assign their entire duration to a copy/compute engine transition. The current two-slot mode alternates incoming copy destinations and is disabled when peer reads are enabled. For a separate 32 KiB peer-read candidate, use two outbound slots per rank (64 KiB per rank if allocated separately). Convert into slot `i % 2`, signal peer readiness, then add from the peer's matching slot after its ready event. Prevent overwrite until the last remote consumer of that slot has completed. Keep launch-boundary and mixed-size ordering explicit. Use the regular copy path for other sites and separate its staging storage from the live peer-read slots. Start with an explicit per-slot consumer dependency. Remove it from an interior site only after proving another graph dependency already orders slot reuse on both ranks. Compare with current alternating copies and single-slot peer reads. Require bit-exact BF16 wire results, repeated queued replays, a delayed rank, mixed sizes, graph rebuilds and segmented fallback. Measure verifier replay median and p95, GPU idle intervals, and full decode throughput before enabling it.
5. **Address remaining measured overhead in separate changes.** Attribute graph-cache misses to topology, storage movement, reuse distance, or eviction per Meta context. Test a more discriminating logical key with the existing address and pool-generation checks. Then compare narrower F32 matmul tiles and exact batched top-k, preserving tie order. Consider pinned readback, mask generation on the GPU, and prefill capture bypass only where an annotated trace shows that the relevant work delays submission.

The first four steps target separate paths. Do not sum their trace intervals as an expected throughput gain.

### Common GPU gaps and pinned graph buffers

In the 3.13-second verifier trace, 474 ms of the 965 ms with no tracked GPU operation fell between nodes of the same CUDA graph replay. Of that internal time, 457 ms was between the BF16 conversion, peer-copy, and reduction nodes. The gaps before and between the copy nodes were much longer than the recorded transfer of the 32 KiB payloads.

The annotated control run separated the longer gaps between submissions. Across 84 verifier rounds, common gaps of at least 100 us outside a replay totaled 489 ms. About 382 ms elapsed before the CUDA call that supplied the next recorded work. The graph preparation scopes accounted for roughly 95 ms of the long gaps, and input setup for 35 ms. Host acceptance took 0.66 ms across the window. The draft and verifier submission also included short copies, graph dispatch, and waits that are excluded from the preparation and input figures.

The existing `GGML_CUDA_AR_GRAPH_PEER_READ_BYTES=32768` removed the 32 KiB copy nodes from the verifier. Across 83 copy-path and 82 peer-read replays, each with 226 addition kernels, the median GPU graph span moved from 33.55 to 34.21 ms and internal gaps from 6.54 to 7.69 ms. The unprofiled copy and peer-read runs reached 119.98 and 120.07 decode tok/s at 29.5% and 27.2% mean host CPU. Both produced identical tokens and draft acceptance. Use the regular copy path for these shapes.

The allocator annotation put all five pinned-host resizes in scheduler graph buffers. Together they occupied 12.90 ms near the same KV boundary. With `GGML_SCHED_PINNED_GROWTH=1`, the Windows allocator rounds eligible 1–8 MiB GPU host buffer chunks up to a 256 KiB boundary, adding less than 256 KiB of host capacity per eligible chunk. It retries the exact size if the padded request fails or falls back to a different buffer type. There was one pinned-host resize in the candidate capture, taking 2.34 ms. Median internal gaps in the 226-add verifier graphs were 6.54 ms for the control and 6.58 ms with host growth. The setting addresses occasional allocator pauses.

The rebuilt server with allocator growth enabled reached 119.00 decode tok/s at 32.8% mean host CPU. The unprofiled copy control above reached 119.98 tok/s at 29.5% CPU. All six runs matched all 8,192 output tokens and accepted 6,582 of 11,258 drafts. The backend scheduler, sampler, and Qwen4 layer-capture tests passed on the clean build. Traces and analyses are under `%TEMP%/llama-event-graph-20261207/profile-idle-20261209`.

### Alternating all-reduce receive buffers

The Windows event graph can alternate two receive slots within the existing scratch allocation with `GGML_CUDA_AR_GRAPH_PINGPONG=1`. The current transfer still has to finish before its peer reduction starts. Inside the graph, the previous peer transfer already follows the reduction that last used the slot, so a separate previous-consumer event is unnecessary after the first transfer. The graph keeps its boundary ordering. The option uses the copy engine and preserves BF16 wire values. It requires a nonzero large-copy cutoff of at most 2 MiB and the default zero peer-read threshold. No extra VRAM is allocated for the two receive slots.

| Graph capture mode | Matched verifier replays | Median replay | p95 replay | Median gaps within replay |
|---|---:|---:|---:|---:|
| BF16 copies | 84 | 33.29 ms | 34.46 ms | 6.42 ms |
| FP32 copies | 90 | 33.13 ms | 33.97 ms | 6.40 ms |
| BF16 conversion and peer write in one kernel | 85 | 34.02 ms | 34.94 ms | 7.23 ms |
| BF16 copies with alternating receive slots | 97 | 29.53 ms | 29.99 ms | 3.25 ms |

Each compared replay contained 226 addition kernels. FP32 doubled the main payload to 64 KiB and diverged at output token 33. The direct BF16 write removed the copy nodes and kept exact output, but increased the replay latency. That prototype was removed. With alternating slots, the main payload stayed at 32 KiB. The profiled control and candidate reached 118.78 and 129.07 decode tok/s at 28.3% and 29.4% mean host CPU, with exact output and draft acceptance. Each of the four scheduler modes passed 457/457 tests, including queued replays and changes in graph shape. Traces and benchmark logs are under `%TEMP%/llama-event-graph-20261207/profile-wire-20261209`.

| Unprofiled run order | Prefill tok/s | Decode tok/s | Mean decode CPU |
|---|---:|---:|---:|
| BF16 copies | 3353.71 | 123.29 | 28.0% |
| Alternating slots | 3366.41 | 140.25 | 22.2% |
| Alternating slots | 3418.32 | 140.43 | 18.1% |
| BF16 copies | 3419.39 | 126.10 | 19.6% |

The workload used two RTX 3090s with NVLink, tensor split, a 122,083-token prompt and 8,192-token decode, two model loops, 2,048-token full-depth prefill tail and microbatch, 1,024-token KV buckets, and DMTP depth 7. The unprofiled alternating-slot runs averaged 12.5% faster decode. The reverse-order pair with closer decode CPU load gained 11.4%. All four unprofiled runs matched the BF16 reference's 8,192 token IDs and accepted 6,582 of 11,258 drafts. Prefill was effectively unchanged in the reverse pair. In the two node traces, common idle time fell from 33.1% to 25.2%, while gaps of at least 100 us still totaled roughly 427 ms. The final build passed the scheduler, sampler, and Qwen4 layer-capture tests with alternating slots enabled.

### One-bucket-ahead MTP graph preparation

The experiment prepared one forecast width on the server thread after submitting the verifier and before synchronizing it. It used a shape-only view of the next 1,024-token KV bucket. The regular MTP cache checks still decided whether to use the prepared graph. The first version allocated a fresh scheduler slot. It prepared two graphs in 23.66 and 26.21 ms, and neither matched the live inputs. The second version reused an existing scheduler slot, accounted for the live recurrent shape, and used both prebuilt graphs. Preparation took 25.84 and 0.64 ms.

The timed NVTX capture recorded the faster preparation at 0.80 ms, with 0.75 ms overlapping GPU kernels or copies. The graph was later reused. The costlier preparation was outside that capture window. In the unprofiled long run the reused-slot version reached 138.92 decode tok/s at 24.4% mean decode CPU. The controls reached 140.10 and 140.69 tok/s at 18.8% and 19.9% CPU. All runs matched the reference token IDs and accepted 6,582 of 11,258 drafts. The implementation was removed after the test. The trace demonstrates overlap for a cached allocation, with too few opportunities and no demonstrated throughput gain on this workload.

If revisiting graph lookahead, profile the source of the expensive reserve before expanding the forecast. Use a capacity check and keep allocator calls that can block CUDA out of the overlap window. Logs, timing analysis, and the discarded prototype diff are under `%TEMP%/llama-event-graph-20261207/profile-mtp-ahead-20261209`.

### December 10 Windows SM86 defaults check

The audit promoted three settings. Blocking synchronization applies by default to Windows NVIDIA SM86 devices, background preparation with early publication applies to Windows event graphs on a pair of SM86 devices, and candidate batching applies when the sharded sampler supports it. Each has an explicit off switch.

The before-build A/B/B/A used the 122,083-token prompt and 8,192-token generation on two RTX 3090s with NVLink, Qwen4-35B-A3B UD Q4_K_XL, DFlash2 depth 7, two model loops, a 2,048-token full-depth prefill tail and microbatch, and the default 1,024-token KV bucket at 256K. It isolated background preparation with the other defaults held fixed.

| Run order | Prefill tok/s | Decode tok/s | Mean CPU prefill / decode | Large-graph capture plus blocking preparation |
|---|---:|---:|---:|---:|
| Prior defaults | 3468.88 | 107.49 | 27.0% / 26.0% | 410 ms |
| Background preparation | 3448.19 | 108.77 | 35.1% / 26.0% | 308 ms |
| Background preparation | 3494.64 | 110.59 | 19.8% / 14.8% | 269 ms |
| Prior defaults | 3502.48 | 110.61 | 19.0% / 15.3% | 398 ms |

The last column sums synchronous capture time and either synchronous instantiation and cleanup or host wait for the deferred executable. It covers the 121-segment verifier graphs. The four runs matched every output token and accepted 6,234 / 13,692 drafts. The tuned reference with candidate batching, the bounded MTP cache, both grouped-MoE thresholds at 4, background graph preparation, and blocking sync reached 3,496.78 prefill and 140.72 decode tok/s at 15.8% and 10.6% mean host CPU. It matched the established tuned token stream and accepted 6,501 / 11,828 drafts. Artifacts are under `%TEMP%/llama-event-graph-20261207/current-defaults-20261210`.

The rebuilt server repeated the same request with the following settings. Only the first row enabled graph diagnostics. The two defaults runs consumed 0.22-0.23 CPU cores, versus 0.99 cores with blocking synchronization disabled. The diagnostic defaults run confirmed 12 deferred captures of the 121-segment verifier and 81.01 ms of caller waits. All four runs matched the earlier defaults' token stream and draft acceptance.

| Rebuilt settings | Prefill tok/s | Decode tok/s | Mean CPU prefill / decode | Server CPU cores during decode |
|---|---:|---:|---:|---:|
| Defaults with diagnostics | 3474.77 | 111.25 | 20.3% / 14.2% | 0.228 |
| Blocking synchronization disabled | 3487.45 | 109.57 | 25.2% / 20.8% | 0.986 |
| Candidate batching added | 3475.78 | 111.95 | 22.3% / 14.7% | 0.219 |
| Defaults | 3497.71 | 112.15 | 15.7% / 7.2% | 0.222 |

The backend scheduler, backend sampler, and Qwen4 layer-capture tests passed after the rebuild. Long-run logs, launch settings, token streams, and half-second CPU samples are under `%TEMP%/llama-event-graph-20261207/final-defaults-20261210`.

A diagnostic rerun with candidate batching enabled shortened the recurring verifier graph from 121 to 114 segments. It reached 3,503.89 prefill and 113.51 decode tok/s at 15.0% and 7.2% mean machine CPU. Draft acceptance and every token matched the other rebuilt runs. Candidate batching now uses its existing sampler and vocabulary-sharding checks by default. The MTP cache and grouped expert thresholds remain opt-in.

On the final build, the default run reached 3,498.66 prefill and 113.37 decode tok/s at 15.1% and 7.1% mean machine CPU. It used 0.223 server CPU cores during decode. With `--no-batch-candidates`, the same build reached 3,479.05 prefill and 112.42 decode tok/s at 15.5% and 9.0% machine CPU. The recurring verifier graph returned to 121 segments. Both runs matched all 8,192 output tokens and accepted 6,234 / 13,692 drafts. The scheduler, sampler, and Qwen4 layer-capture tests passed on this build. Final benchmark logs are under `%TEMP%/llama-event-graph-20261207/promoted-defaults-20261210`.

### Default performance settings

| Reduction | Disable or restore the previous behavior |
|---|---|
| Windows event-graph alternating AllReduce receive slots | `GGML_CUDA_AR_GRAPH_PINGPONG=0` |
| SM86 single-stage few-row MMQ | `GGML_CUDA_MMQ_FEW_SINGLE_STAGE=0` |
| Windows pinned scheduler allocation growth | `GGML_SCHED_PINNED_GROWTH=0` |
| Incremental QSA pool input uploads | `LLAMA_QSA_POOL_INPUT_DELTA=0` |
| SM86 shared Flash Attention Stream-K fixup | `--no-cuda-fa-stream-k-shared` |
| GA10x Qwen4 hyper-connection MMQ and fusion | `--no-qwen4-hc-mmq --no-qwen4-hc-fuse` |
| 1,024-token KV extent buckets for single-sequence Qwen4 tensor split at 128K context or more | `--qwen4-kv-bucket 512` |
| GA10x tiled long attention-mask scan | `GGML_CUDA_FA_LONG_MASK_TILES=0` |
| GA10x selected-row Q8_0 value conversion | `GGML_CUDA_FA_Q8_SELECTED_ROWS=0` |
| Async Meta scheduler input uploads | `GGML_META_SYNC_HOST_INPUT=1` |
| Single-sequence DMTP batched accepted-row readback | `LLAMA_MTP_BATCH_ACCEPT_READBACK=0` |
| Blocking CUDA synchronization on Windows SM86 | `GGML_CUDA_BLOCKING_SYNC=0` |
| Background preparation of Windows event graphs on two SM86 devices | `--no-cuda-meta-prepare-warmup` or `GGML_CUDA_META_PREPARE_WARMUP=0` |
| Batched candidate gathering for eligible vocabulary-sharded samplers | `--no-batch-candidates` |

The optional CUDA kernel paths retain their existing hardware and shape checks. The allocator and QSA changes target allocation latency and upload volume. Their individual decode throughput gains were inconclusive. The environment and command-line overrides remain available, and the explicit command-line switches take precedence over the legacy CUDA environment settings.

The two-RTX-3090, 122,083-prompt-token and 8,192-output-token DMTP run with the new defaults reached 3,000.80 prefill and 128.91 decode tok/s at 100.0% and 69.2% mean host CPU. It matched all reference token IDs and accepted 6,582 of 11,258 drafts. Disabling the promoted settings together and selecting 512-token buckets reached 3,112.56 prefill and 95.93 decode tok/s at 70.1% and 50.7% CPU. That run returned different text and accepted 6,330 of 13,024 drafts. Both recovered the three planted labels. The two runs exercise the defaults and overrides with different host CPU and speculative acceptance. Logs and half-second CPU samples are under `%TEMP%/llama-event-graph-20261207/default-reductions-20261209`.

### Early DMTP device state update

`LLAMA_DMTP_DEVICE_STATE_EARLY=1` queues the DFlash2 feature injection after target submission and before the server waits for verifier outputs. The draft stream waits on the target's existing layer-input event. The MTP update, which can read a verifier row back to the host, stays after target synchronization. Sampling, acceptance, and rollback still run after both state updates. The trial is limited to single-sequence greedy DMTP verification with up to 16 token rows and device layer features.

The unprofiled comparison used a 122,083-token prompt and 8,192-token generation. Both runs matched all reference token IDs and accepted 6,582 of 11,258 drafts.

| Unprofiled mode | Prefill tok/s | Decode tok/s | Mean prefill / decode CPU |
|---|---:|---:|---:|
| Control | 3437.82 | 144.43 | 16.4% / 12.5% |
| Early update | 3411.55 | 144.21 | 21.4% / 20.1% |

The unprofiled throughput was similar under different host CPU loads. An earlier Nsight run dropped the HTTP connection before it produced the decode capture. The early update remains opt-in.

A repeat with separate server logging captured both GPUs and completed the request. The two profiled runs matched all 8,192 tokens and draft acceptance. The rows below show elapsed time from the final GPU operation in the verifier to each scope's first CUDA kernel. The samples are from 97 control and 100 early-update rounds.

| First kernel after verification | Control median / p95 | Early update median / p95 |
|---|---:|---:|
| DFlash2 state update | 0.841 / 1.076 ms | 0.399 / 0.487 ms |
| Next draft | 2.061 / 5.050 ms | 1.808 / 3.900 ms |

The host entered the DFlash2 update scope 14.36 ms before the verifier ended at the median with early submission, compared with 0.39 ms after it ended in the control. The GPU kernel still started after verification. Profiled decode was 134.00 tok/s at 22.4% mean host CPU for the control and 135.67 tok/s at 17.1% for early submission. The timing probes were removed from the regular build. The reports, server log, and CPU samples are under `%TEMP%/llama-event-graph-20261207/profile-dmtp-device-state-20261209`.

### Verifier graph replacement

The longest decode gap in the event-graph traces preceded a two-rank verifier replay with 226 AllReduce additions. Measure cache misses, evictions, buffer generation changes, the first changed node, and executable update and replacement times with the existing CUDA preparation statistics switch. Keep the long DMTP prompt, output length, and CPU sampling fixed.

Test overlap by polling the background preparation of large Windows event graphs. Continue on the segmented path while the executable is being prepared. Cap concurrent preparation, retain cached executables that remain reusable, and keep address and buffer generation checks before replay. Compare the longest idle intervals, draft acceptance, output tokens, and unprofiled throughput before changing defaults.

The runtime thread IDs place the previous 44-47 ms stalls on the decode thread's wait for an existing worker. The worker was already instantiating and cleaning up the verifier graph. Preparation logging showed the same 114-segment verifier key being replaced repeatedly, with a storage change first visible at a `GET_ROWS` node. The instrumented unprofiled control reached 144.69 decode tok/s at 12.4% mean CPU. The segmented no-wait trial eliminated the long future waits in the log, matched all 8,192 tokens and draft acceptance, and reached 141.77 tok/s at 19.5% CPU.

In the nine-second matched traces, segmented fallback reduced graph lifecycle time inside common GPU gaps of at least 100 us from 45.08 to 31.20 ms. Total common gap time held at 741.34 vs. 741.87 ms. The trial was removed. A narrower change publishes the executable as soon as instantiation or update succeeds and lets the worker finish teardown after publication. The executable can be used during cleanup, and cache eviction or context teardown still respects worker lifetime.

Early publication is the default for Windows event graphs when background warmup preparation is enabled. Set `GGML_CUDA_META_GRAPH_EARLY_READY=0` to wait for teardown too. Set `GGML_CUDA_META_PREP_STATS=1` with `--log-verbosity 4` to log cache misses, eviction and allocator invalidation, the first changed tensor, rejected CUDA update results, instantiation and cleanup durations, and readiness before cleanup completes.

The unprofiled median wait across nine large verifier preparations fell from 16.35 to 6.98 ms, and total wait fell from 128.64 to 62.34 ms. All nine executables were available during cleanup. The same 122,083-token prompt and 8,192-token output ran at 144.69 versus 145.46 decode tok/s, with 12.4% versus 15.8% mean decode CPU. Both runs matched the exact token IDs and accepted 6,582 of 11,258 drafts. Logged rebuilds saw storage changes at `model.input_embed`; CUDA rejected executable updates for parameter and topology changes.

The rebuilt default path reproduced early publication for all nine preparations, with an 8.10 ms median wait and 69.49 ms total. It reached 144.00 decode tok/s at 16.6% mean decode CPU. Seven completed benchmark and trace runs matched all output token IDs and draft acceptance. The expanded diagnostics identified a CUDA memcpy node for the parameter-change rejections. The topology-change rejections did not identify a specific node.

In the nine-second captures, the graph-replacement idle interval fell from 29.73 to 18.04 ms. During early publication, at least one GPU was active for 20.01 ms of the 23.13 ms old-executable destruction call. Instantiation and teardown time inside common gaps of at least 100 us fell from 45.08 to 32.72 ms. The largest remaining common gap was 29.23 ms. It included host-side capture and ended at a four-byte device-to-host copy. The artifacts are under `%TEMP%/llama-event-graph-20261207/profile-graph-replacement-20261209`.

The earlier trace recorded 472 device-to-host copies of 32 KiB, the size of one Qwen4 MTP hidden row, during the four-second control capture. Gaps of at least 100 us that ended at a copy of that size totaled 14.68 ms. With early DFlash2 update they totaled 2.49 ms. Copy size alone cannot establish which call site issued the copy. The result puts graph replacement ahead of changing MTP rollback storage in this trial.

### Windows event-graph AllReduce post-op fusion

The largest remaining common GPU gap in the early-publication trace contained a 29.16 ms verifier capture with 8,756 kernel registrations. The kernel registration calls occupied 10.38 ms and ending capture took 1.36 ms. Measure capture with and without Nsight and check whether the existing residual and hyper-connection fusion matcher can reduce both capture work and steady replay work on the Windows event graph. Keep the peer copy, precision, and event dependencies stable across the comparison.

The Windows event-graph path now honors `--cuda-ar-fuse-add` for eligible F32 residual additions and Qwen4 hyper-connection post-ops. It applies the existing matcher symmetrically on both ranks and keeps the event-ordered peer copies and BF16 rounding. In the matched Nsight replay cohort, 56 post-ops per GPU removed 112 kernel launches per verifier graph, from 8,756 to 8,644. The sampled capture took 27.85 ms without fusion and 28.44 ms with it. The median of ten unprofiled 114-segment captures per setting was 15.58 vs. 15.29 ms.

Unprofiled decode was 144.32 vs. 144.37 tok/s at 15.4% vs. 16.1% host CPU. Both unprofiled and both traced runs matched all 8,192 output tokens and accepted 6,582 of 11,258 drafts. Keep the existing opt-in flag. Raw artifacts are under `%TEMP%/llama-event-graph-20261207/event-graph-fusion-20261209` and `profile-event-graph-fusion-20261209`.

### DMTP accepted-row readback

Deferred MTP catch-up now reads the contiguous accepted hidden rows together, including the pending row when it needs a refresh, through the existing backend getter. One reusable host buffer holds the transfer while the existing catch-up state keeps its per-token rows. This is enabled for single-sequence DMTP with device rows and deferred catch-up. Set `LLAMA_MTP_BATCH_ACCEPT_READBACK=0` to restore individual reads.

With AllReduce post-op fusion held constant, the long unprofiled pair decoded at 144.59 and 144.90 tok/s at 14.8% and 15.3% mean decode CPU. Across 1,609 accept calls, reported acceptance time fell from 207.53 to 115.07 ms. Both runs matched all 8,192 token IDs and accepted 6,582 of 11,258 drafts.

The nine-second Nsight windows recorded 1,405 device-to-host transfers in the 32–256 KiB range across 235 verifier graphs in the control and 717 across 237 with batching. The rate fell from 5.98 to 3.03 transfers per verifier graph, with similar total bytes. Individual 32 KiB copies fell from 1,168 to 274. The profiled outputs and acceptance matched exactly. Logs and reports are under `%TEMP%/llama-event-graph-20261207/dmtp-readback-20261209` and `profile-dmtp-readback-20261209`.

The final build confirmed batching with the environment override unset and AllReduce fusion disabled. Decode reached 144.20 tok/s at 15.9% mean decode CPU, and reported acceptance time was 115.44 ms. All eight complete runs matched the 8,192 reference token IDs and accepted 6,582 of 11,258 drafts. The backend scheduler, sampler, and Qwen4 layer-capture tests passed on the final build.

### CUDA host wait policy

The annotated decode trace spent 1.95 seconds of an 8.08-second window in verifier output synchronization. Only 10 ms of that phase overlapped common GPU gaps of at least 100 us. The decode thread was usually sampled on-core during the wait.

On Windows with NVIDIA CUDA, SM86 devices use `cudaDeviceScheduleBlockingSync` by default. The backend restores the calling thread's device selection after setup. CUDA dispatch and GPU-to-GPU dependencies stay asynchronous. Set `GGML_CUDA_BLOCKING_SYNC=0` to restore the prior policy, or `1` to request blocking synchronization on all visible NVIDIA CUDA GPUs.

The same-build A/B/B/A used two RTX 3090s with NVLink, 122,083 prompt tokens and 8,192 generated tokens. Fusion was disabled. Server and thread CPU time came from Windows cumulative process and thread counters sampled during decode. Machine CPU was sampled separately.

| Run | Prefill tok/s | Decode tok/s | Server CPU cores | Busiest thread, % of one core | Machine decode CPU |
|---|---:|---:|---:|---:|---:|
| Control | 3356.60 | 137.82 | 1.00 | 93.2% | 26.8% |
| Blocking | 3347.01 | 137.15 | 0.27 | 19.5% | 22.8% |
| Blocking | 3326.76 | 135.30 | 0.29 | 21.8% | 29.1% |
| Control | 3306.04 | 135.68 | 0.99 | 91.7% | 33.4% |

Mean decode was 136.75 tok/s with the existing policy and 136.22 tok/s with blocking. All four runs matched all 8,192 tokens and accepted 6,542 of 11,537 drafts. This comparison established the host CPU savings for making the mode the Windows SM86 default. Raw results are under `%TEMP%/llama-event-graph-20261207/blocking-sync-20261209`.

### Decode gaps before 32-byte input uploads

Nsight labeled these records as peer copies from GPU 1 to GPU 0. The source memory field indicated host memory, and NVTX probes matched all 1,317 records in the follow-up to the CUDA backend's asynchronous host-to-device setter. Inputs included token IDs, output row IDs, MTP hidden-state row IDs, positions, and KV indices. The scheduler already uploads mirrored inputs from the host to both ranks. The median GPU copy took 2.02 us.

Across the follow-up decode capture, 616 of these uploads ended gaps of at least 100 us with neither GPU active. Those gaps totaled 273.75 ms, of which 251.36 ms preceded the CUDA copy call. The longest was 25.77 ms before the verifier token IDs reached GPU 0. In the earlier capture with host phase annotations, about 108 ms of the associated gaps fell in graph preparation and 62 ms in input packing. The longest matched host graph preparation. Other recurring gaps contained graph buffer allocation or stream synchronization. Local computation on both GPUs cannot recover the time before the host delivers the token IDs or decides which rows to use.

The two long probe runs used the 122,083-token prompt, 8,192 generated tokens, and blocking CUDA sync. They reached 133.39 and 132.06 tok/s at 15.6% and 18.4% mean decode CPU, respectively. Both matched all reference tokens and accepted 6,542 of 11,537 drafts. Traces and tensor labels are under `%TEMP%/llama-event-graph-20261207/profile-tiny-peer-20261209` and `profile-tiny-input-20261209`.

A separate experiment passed each 32-byte input to a one-block CUDA kernel as a launch argument, replacing the asynchronous DMA upload. The control/candidate/candidate/control series reached 142.14, 142.42, 137.31, and 143.22 decode tok/s at 13.7%, 12.8%, 22.3%, and 10.4% mean decode CPU. All runs matched all 8,192 reference tokens and draft acceptance. The two runs with the closest CPU load differed by 0.2% in decode throughput. The experiment was removed. Results are under `%TEMP%/llama-event-graph-20261207/tiny-input-ab-20261209`.

A Qwen4 experiment skipped the output row ID upload and identity gathers when all rows were output and pipeline parallelism was disabled. The common verifier graph dropped from 10,241 to 10,238 nodes. The control/candidate/candidate/control series reached 142.56, 140.13, 143.64, and 136.12 decode tok/s at 13.4%, 16.4%, 9.0%, and 24.7% mean decode CPU. The throughput moved with host load, so the results do not establish a gain from removing the gathers. All four runs matched every reference token and draft acceptance. The experiment was removed. Results are under `%TEMP%/llama-event-graph-20261207/identity-output-ab-20261209`.

### Host metadata at verifier KV boundaries

The long decode trace split a 30.14 ms verifier gap into 22.65 ms of tensor binding, 2.53 ms of model graph construction, 2.05 ms of reservation, 1.98 ms of split scheduling, and the remaining submission and input work. The following Meta subgraph setup took 17.75 ms within a separate 20.81 ms gap. The allocator fence took 21 us at that boundary.

The first reuse test kept per-source split state scratch for each active recursion depth and stored slice pointers inline in the tensor map. Tensor binding fell from 22.65 to 16.24 ms and Meta subgraph setup from 17.75 to 11.31 ms at the corresponding boundary. Both runs matched all 8,192 output tokens and accepted 6,542 of 11,537 drafts. Mean machine CPU during decode differed at 42.6% and 59.4%. The CUDA instantiation and registration stages remained separate from the host metadata work. The node traces are under `%TEMP%/llama-event-graph-20261207/profile-prep-phases-20261209` and `profile-prep-reuse-20261209`.

Across 12 verifier rebuilds per setting in the longer NVTX-only captures, median binding plus Meta subgraph setup fell from 28.88 to 24.15 ms. The largest sampled total fell from 38.57 to 26.07 ms. The control/reuse/reuse/control series ran at 138.49, 136.74, 137.68, and 139.00 decode tok/s, respectively, with 21.2%, 24.4%, 23.8%, and 19.3% mean decode CPU. All runs matched every token and draft acceptance. Keep host metadata reuse for the measured reduction in rebuild latency. CPU load varied enough that the throughput comparison does not establish a change in steady decode speed. Raw reports are under `%TEMP%/llama-event-graph-20261207/prep-reuse-ab-20261209`.

The final build without profiling reached 138.88 decode tok/s versus 138.49 for the nearest control, both at 21.2% mean machine CPU during decode. It matched all 8,192 tokens and accepted 6,542 of 11,537 drafts. The Qwen4 layer-capture, backend scheduler, and backend sampler tests passed. The scheduler test passed with the Meta CUDA graph path both enabled and disabled. Final logs are under `%TEMP%/llama-event-graph-20261207/prep-reuse-final-20261209`.

### QSA constant-mask fusion experiment

The prototype scheduled the top-k selection before initializing the mask and folded that fill into the existing CUDA top-k mask kernel. In a matched 226-reduction verifier graph, fill launches dropped from 86 to 58 across the two ranks. Median graph replay was 29.02 ms with the fusion and 29.47 ms with host metadata reuse alone in separate node traces.

The fused run diverged at output token 6,036 and accepted 6,081 of 14,769 drafts. The metadata-only run accepted 6,542 of 11,537. Decode dropped from 119.90 to 98.88 tok/s even though mean machine CPU was lower, 35.3% versus 59.4%. The prototype was removed. The experiment did not isolate the contribution of the graph reorder from the fused write. Logs and the trace are under `%TEMP%/llama-event-graph-20261207/profile-qsa-fill-fusion-20261209`.

### Split-state reuse and repeated activation packing

The binding and subgraph planning passes currently key split states by whether they assume an AllReduce has completed. Only matrix multiplication, the AllGather form of PAD, and full-tensor views that inherit their source state can distinguish the two modes. The split-state sharing experiment reuses the binding result for other operations and keeps the existing tensor snapshot and invalidation checks.

Across 12 verifier rebuilds per arm, the median subgraph setup was 8.59 ms with separate keys and 5.52 ms with shared keys. Binding plus setup fell from 21.55 to 18.97 ms. The paired runs that produced the same 8,192 tokens and accepted 6,501 of 11,828 drafts reached 135.27 tok/s with separate keys and 135.20 tok/s with shared keys, at 21.8% and 21.2% mean decode CPU. A second separate-key run produced the previous reference token stream, so output variation was observed with the same setting. The logs and NVTX-only reports are under `%TEMP%/llama-event-graph-20261207/split-sharing-ab-20261209`. Set `GGML_META_SHARE_SPLIT_STATE=0` to use separate keys.

The final server with shared keys enabled by default reached 138.67 decode tok/s and 3,445.70 prefill tok/s at 14.7% mean decode CPU. It matched all 8,192 tokens and draft acceptance from the matched separate-key control. The scheduler, sampler, and Qwen4 layer-capture tests passed on the regular build. The scheduler test also passed with sharing disabled. Final logs are under `%TEMP%/llama-event-graph-20261207/split-sharing-final-20261209`.

The axis-only lookup returned the axis directly from a matching cache entry and retained separate keys. With packing reuse and key sharing disabled in both runs, median verifier subgraph setup was 7.95 ms for the control and 7.65 ms for the lookup prototype over six rebuilds each. At 10.8% mean decode CPU in both runs, decode was 139.80 and 139.53 tok/s with identical tokens and draft acceptance. The prototype was removed. Results are under `%TEMP%/llama-event-graph-20261207/split-axis-ab-20261209`.

The verifier recording contained 408 non-indexed few-row MMQ activation packs per GPU, with 282 unique source and layout combinations on each. The 126 repeated packs per GPU consisted of 56 shared-expert gate/up pairs with no intervening kernel, 42 linear-attention QKVZ/beta-alpha pairs with intervening work, and 28 repeats among Q, K and V projections. First test the consecutive pairs and keep the packing within one rank and one CUDA subgraph. Raw traces are under `%TEMP%/llama-event-graph-20261207/profile-split-sharing-20261209`.

The consecutive projection prototype removed all 56 shared-expert repeats per rank without changing matmul dispatch. In the matched verifier cohort, packing fell from 816 to 704 kernels and from 1.63 to 1.42 ms summed across ranks. Median matmul time remained about 14.38 ms summed across ranks. Median whole-graph replay was 28.53 ms in the control capture and 28.84 ms in the candidate capture.

The unprofiled control/reuse/reuse/control runs reached 136.00, 134.63, 139.44, and 140.22 tok/s at 21.3%, 25.7%, 14.2%, and 11.0% mean decode CPU. All four produced identical tokens and accepted 6,501 of 11,828 drafts. The prototype was removed after it showed no end-to-end speedup. Raw results are under `%TEMP%/llama-event-graph-20261207/packed-activation-ab-20261209` and `profile-packed-activation-20261209`.

The final rebuild passed the backend scheduler, sampler, and Qwen4 layer-capture tests in both modes. A final blocking run matched all 8,192 tokens and draft acceptance, with a busiest-thread load of 18.7% of one core. It decoded at 140.06 tok/s under 18.5% mean machine CPU, a lighter host load than in the A/B pair.

### Incremental QSA pool inputs

With `LLAMA_QSA_POOL_INPUT_DELTA=1`, small single-sequence Qwen4 tensor-split graphs keep the two pooled index arrays in stable scheduler storage. Appends preserve the packed prefix and update only the changed ranges. A pool removal or regroup invalidates prefix reuse. A GPU input copy receives the full array on first use or after missing multiple versions. Attention reads the retained arrays through the existing graph inputs. The scheduler regression covers first use, an unchanged replay, one partial write, and multiple changes before a replay.

Across 6,350 scheduler input requests counted in the log, the option uploaded 592 MB of the 2.00 GB represented by full logical copies. The count is measured before the Meta backend distributes uploads to the two ranks. The final build passed 50 sampled device readbacks and sampled comparisons of the packed CPU arrays against the full layout. All seven runs with the 122,083-token prompt and 8,192-token generation matched the output tokens and accepted 6,582 of 11,258 drafts. The backend scheduler, sampler, and Qwen4 layer-capture tests passed.

| Handoff from verifier completion | Control median / p95 | Incremental median / p95 |
|---|---:|---:|
| First draft-state update kernel | 0.80 / 1.00 ms | 0.83 / 1.03 ms |
| First kernel for the next draft | 2.16 / 4.28 ms | 1.99 / 4.20 ms |

The traced cohorts matched 95 control and 97 candidate intervals. Same-build unprofiled decode reached 142.13 tok/s for the control and 141.64 tok/s for the candidate, both at 13.6% mean host CPU. The small median handoff reduction and lower upload volume did not establish a throughput or p95 improvement. CUDA traces, exact token streams, and half-second CPU samples are under `%TEMP%/llama-event-graph-20261207/profile-qsa-delta-20261209`.

### Native MTP cache at 256K

The native MTP check used the same 122,083-token prompt and 8,192-token generation, with `draft-mtp` at depth 7, tensor split, a 256,000-token context, 1,024-token KV buckets, and a 2,048-token microbatch. Windows GPU Adapter Memory counters sampled dedicated usage on each RTX 3090. The cache-off reference reached 3,778.36 prefill and 106.32 decode tok/s, at 22.5% and 18.8% mean host CPU. Dedicated memory peaked at 20,287 and 20,284 MiB.

The relaxed MTP cache guard enabled caching for bulk prompt shapes. The cache-on run stopped at 34,816 prompt tokens after CUDA0 could not allocate another 428.73 MiB. The revised cache uses dedicated slots for MTP microbatches of at most 16 tokens and reuses the primary scheduler for larger batches.

| Native MTP configuration | Prefill tok/s | Decode tok/s | CPU prefill / decode | Peak dedicated MiB, GPU 0 / 1 | Accepted / drafted |
|---|---:|---:|---:|---:|---:|
| Cache off, first reference | 3778.36 | 106.32 | 22.5% / 18.8% | 20287 / 20284 | 6536 / 11578 |
| Small graph cache on | 3768.54 | 120.43 | 22.1% / 18.6% | 20523 / 20520 | 6696 / 10459 |
| Cache off, rebuilt reference | 3773.81 | 106.46 | 24.5% / 18.1% | 20287 / 20284 | 6536 / 11578 |
| Small graph cache on, draft microbatch 512 | 3697.01 | 100.03 | 23.4% / 20.3% | 18938 / 18936 | 6405 / 12501 |

Both references matched all 8,192 token IDs. The cache-on run at draft microbatch 2,048 filled 12 slots, logged 10,400 graph reuses in the native MTP context, and diverged at output token 567. Estimated decode time per verification round fell from 46.5 ms to 45.5 ms, assuming one verified token per round in addition to accepted drafts. Changed speculative acceptance accounts for much of the throughput difference. The 512-token draft microbatch saved about 1.55 GiB of dedicated memory per GPU relative to the 2,048-token cache-on run. The 512-token run diverged at output token 168 from the cache-off reference. All four recovered the planted labels and all four generated C++ examples with syntax errors, so this prompt leaves relative coding quality unresolved. The cache remains opt-in.

The rebuilt backend scheduler, backend sampler, and Qwen4 layer-capture tests passed. Raw outputs, CPU and GPU samples, launch arguments, and shutdown cache statistics are under `%TEMP%\llama-event-graph-20261207\host-gap\native-mtp`.

### Windows prefill hang and scheduling plan

On `bba8972f3`, a long Qwen4 prefill stopped logging progress at 73,426 tokens. Repeated non-invasive CPU stacks showed the server in `cuGraphLaunch` -> `cuGraphUpload` during the first rank's submission. GPU 0 stayed near 125 W and reported 100% core utilization with no VRAM activity. GPU 1 was idle. The captured peer-polling kernel is consistent with this failure. Its execution was not directly captured. The current workaround is `GGML_CUDA_META_GRAPH=0`.

1. **Use CUDA dependencies for peer synchronization.** First verify that this Windows CUDA driver can capture compute on both devices, asynchronous peer copies and cross-device events in one host-launched graph. Model each collective as local preparation, peer transfer, and local reduction. Both outgoing transfers must finish before either rank overwrites an input that was sent. The next transfer must wait for the previous consumer of its scratch buffer. Capture and submit both ranks as one dependency graph if the probe works. Keep the existing segmented path as the fallback. Preserve wire precision and tensor placement.
2. **Cover the segmented path.** Windows segmented prefill should use the existing event-ordered copy-engine path rather than launching small standalone peer-polling collectives. Keep graph segments for the local operations. Verify asynchronous staging reuse and measure the kernel and submission overhead before choosing it for small decode collectives. Use host staging if direct P2P is unavailable.
3. **Measure the other host waits.** The target-to-draft hidden-state handoff currently synchronizes a producer event on the host. Test a CUDA stream wait at the copy consumer when the producer and consumer devices support it. Preserve other backends and the buffer reuse fence. Keep the server's output-ready wait until the host sampler and metrics can consume the correct completed batch. Compare fixed-input verifier time, CPU wait time and exact output before and after each change.
4. **Use duplicate work where it removes a measured dependency.** Local rounding or small shared computations can be cheaper than an extra transfer or synchronization. Keep tensor-parallel partial sums on both ranks until the collective combines them. Use a timeline to select other candidates.
5. **Validate on both 3090s.** Test repeated replay, a deliberately delayed rank, shape changes and mixed reduction sizes. Then run the looped DFlash2 setup with a prefill long enough to cross the observed stall points and capture a late-decode window. Record CPU load, output and acceptance, prompt and decode throughput, and peak VRAM. Build and test separately from the active Unsloth server.

Candidate implementation and validation:

- Windows NVIDIA CUDA captures both ranks in one host-launched graph. Each copy waits until the peer has consumed its previous staging data. Each in-place reduction waits for the incoming copy and follows the outgoing copy on its own stream. Boundary events carry work queued on either rank into and out of the graph. The runtime routes the device-to-device copy between peer-accessible pointers. The driver accepts this form during capture and rejected `cudaMemcpyPeerAsync` in the standalone probe.
- The graph uses 8 MiB of dedicated scratch per GPU and supports up to 4 MiB per wire transfer. The existing copy threshold (1 MiB by default) selects segmented execution for bulk prefill. The first long trial captured bulk prefill shapes and lost prompt throughput, so keep unified capture for the smaller, repeatedly replayed graphs. Windows uses event-ordered segmented AllReduce when the graph is disabled or ineligible. Without direct P2P, the segmented path stages through host memory. Windows event capture uses one capture origin and supports deferred instantiation. The legacy parallel capture and fused AllReduce writeback apply to the previous graph path.
- Test direct peer reads for small BF16 reductions with `GGML_CUDA_AR_GRAPH_PEER_READ_BYTES=65536`. The existing conversion writes a stable outbound buffer. The peer add reads it after the ready event and signals when its reads finish. For small tensors this can remove a copy-engine dispatch and the incoming staging write. Keep bulk transfers on the copy engine and compare the two forms on the same graph before choosing a default.
- When peer reads are disabled, let BF16 conversion overlap the peer's previous local sum. The event only needs to guard the subsequent write to the peer's incoming buffer. With peer reads enabled, wait before writing the outbound buffer that the peer can still be reading.
- For segmented two-rank Windows P2P, enqueue small and medium peer copies directly on the producer streams. The copy still uses the DMA engine. This removes the compute-to-copy stream handoff and the redundant wait for the local copy. Preserve the peer's staging-reuse and receive events. Keep the dedicated copy streams for large transfers and host staging.
- The MTP hidden-state and DFlash layer-feature handoffs enqueue producer-event waits on the CUDA consumer backend. They retain the producer's buffer-reuse fence. The server still waits for the current output batch before host sampling and accounting. The remaining loop-state sync is followed by synchronous cache copies and is limited to the initial skipped loop prefill. Profile that boundary separately before moving the copies into the graph.
- The standalone probe passed 64 dual-GPU graph replays with exact results, including a delayed rank. The initial backend run passed 456/456 tests, including deferred capture, shape changes, residual and hyperconnection cases. The full-model harness uses the same target, loop, and DFlash weights as the active configuration, 512-token microbatches, a 256,000-token context, a 122,020-token coding prompt and 8,192 generated tokens. It samples total host CPU every 0.5 seconds.
- The first full-model trial compared the deployed `bba8972f3` executable with unified graphs disabled to the initial event graph, before the handoff and segmented-copy changes. Both completed and generated exactly the same 8,192 tokens, with 5,985 of 8,822 draft tokens accepted. Results are single runs under variable CPU load.

| Full-model run | Prefill tok/s | Decode tok/s | Prefill CPU | Decode CPU |
|---|---:|---:|---:|---:|
| `bba8972f3`, segmented workaround | 1389.13 | 60.74 | 80.6% | 79.1% |
| Initial event graph, including bulk prefill | 1197.72 | 68.04 | 77.7% | 68.7% |
| Event graph for small reductions, improved segmented prefill and CUDA draft handoffs | 1557.83 | 70.71 | 29.0% | 74.7% |

The final CUDA candidate repeated the exact baseline tokens and draft acceptance. Prefill ran under much lower CPU load, so the throughput difference does not isolate the backend changes. The scheduler suite passed 456/456 tests per mode with the graph copy, graph peer read, segmented P2P, and segmented pinned-host options. It also checked queued replays with distinct inputs and outputs.

- The verbose 9,427-token probe confirmed capture on both ranks with up to 118 segments. Joining deferred preparation took 6–10 us in that probe and up to 44 ms in the long CUDA candidate. The long candidate spent 0.40 s in those joins. Replaying a segmented batch while instantiation finishes is a possible way to reduce the longest gaps. The BF16 microbenchmark checked exact results on both ranks for 16, 64 and 256 KiB reductions. Direct reads had mixed timing at 16 KiB and lost both 64 KiB trials during high CPU load. Leave the peer-read threshold at zero by default.
- If graph-cache eviction appears in longer traces, consider tracking retired scheduler storage with completion events. Reusing the cache slot currently synchronizes the scheduler before resetting its graph and buffers.

### Qwen4 looped prefill plan

- The existing `--no-loop-pp` path requires all sequence caches to be empty at the start of a `llama_decode` call. It runs one pass on eligible microbatches within that call and then seeds the later loop slots. On a long server prompt, the next logical batch sees a populated cache and runs the full depth. A shorter first batch from a prompt checkpoint can reduce the skipped part further. A short prompt's final output can share a skipped microbatch under this legacy policy.
- Test an explicit full-depth tail for fresh single-slot text prompts. Run pass zero on the prefix, seed the later loops once at the boundary, and run all passes on the tail and in generation. Keep the independent KV, sparse indexer, and recurrent state slots. Pass zero's prefix cache and recurrent state are approximations for the later loops. The tail updates the recurrent state and fills deeper KV rows for its own tokens. Exported checkpoints must have complete state.
- Put the boundary at a real server batch split so the prompt output token always runs at full depth. Keep the experiment opt-in and preserve existing prompt behavior without the new option. Start with 512 and 2048 full-depth tail tokens. Compare against full depth and the existing first-batch mode with the same long coding prompt and generation, CPU sampling, and a retrieval check that needs information from the skipped prefix. Also try 1024- and 2048-token microbatches with full-depth prefill to see whether fewer launches can recover throughput while preserving the loop schedule.
- LoopDuet supports separating prefill and decode depth, and LoopCache illustrates why loop-specific KV matters. Their schedules are architecture-specific. This Qwen4 model also has recurrent memory and sparse indexer state, so test the approximate prefix against its own full-depth output before changing its default. [LoopDuet](https://arxiv.org/abs/2611.07211) [LoopCache](https://arxiv.org/abs/2611.24301)

`llama-server --loop-prefill-tail N` implements the experiment. It gives output-bearing batches and prompts of at most N tokens full depth. It uses the prefix mode only for fresh text completion in a single-slot server. The server uses full depth when it reuses a cached prompt, handles a shared prompt, or processes embeddings or multimodal input. Normal full-depth processing and state export settle any pending loop state before it can be consumed.

Two-pass loop and DFlash2 runs with a 122,083-token prompt and 8,192 generated tokens used the same model, seed and CUDA candidate.

| Prefill policy | Microbatch | Prefill tok/s | Decode tok/s | Prefill CPU | Decode CPU |
|---|---:|---:|---:|---:|---:|
| Full depth | 512 | 1536.8 | 79.6 | 30.7% | 21.6% |
| Legacy first-batch skip | 512 | 1550.4 | 72.7 | 30.3% | 22.8% |
| Full-depth 512-token tail | 512 | 2082.9 | 72.8 | 34.8% | 20.6% |
| Full-depth 2048-token tail | 512 | 2105.9 | 86.8 | 28.9% | 22.0% |
| Full depth | 1024 | 2026.1 | 73.6 | 23.5% | 19.5% |
| Full depth | 2048 | 2412.9 | 74.1 | 23.7% | 26.7% |
| Full depth, final build repeat | 2048 | 2354.9 | 74.7 | 43.5% | 18.9% |

All seven runs recovered the three labels placed across the prompt. The two tail sizes and both larger microbatches returned all 128 short-prompt tokens identically to the full-depth 512-microbatch reference. The long output differed by policy and microbatch size, and both full-depth 2048-microbatch runs matched all 8,192 tokens and accepted 5,896 of 9,173 drafts. The 2048-token tail accepted 78.7% of drafts versus 70.0% at full depth with a 512-token microbatch. The ring-buffer answers had compile errors across configurations, so syntax checks on that task alone cannot establish coding quality. Dedicated GPU memory was about 18,714 MiB and 17,439 MiB in one sample with a 1024-token microbatch, and 19,402 MiB and 18,466 MiB in one sample with a 2048-token microbatch. Run logs and raw results are in `%TEMP%\llama-event-graph-20261207`.

In a separate digest task, the prompt spread three algorithm rules across 24k tokens. Full depth and both tail sizes retrieved the rules and generated functions that passed all 12 compiled test vectors. A three-pass smoke test with a 512-token tail seeded both later loops once from 8,976 prompt tokens in 6.69 ms, then recovered all three labels and generated 256 tokens. A two-pass cache-reuse smoke test seeded those 8,976 tokens in 3.39 ms. The follow-up restored the checkpoint at position 8,975, reported 8,976 cached tokens, and evaluated the changed suffix at full depth. Seed timings measure the cache copy after the scheduler drained.

For this two-3090 setup, full-depth prefill with `-b 2048 -ub 2048` gave the fastest prompt processing while evaluating every prompt position at the requested loop depth. The warm-tail option remains available for experiments at smaller microbatch sizes.

### Long-context performance follow-up

The fastest recorded whole request for the 122,083-token prompt and 8,192-token generation was 152.4 s with a 2,048-token full-depth tail, a 512-token microbatch and DFlash2 depth four. The full-depth 2,048 microbatch remained the faster exact-depth prefill. The one-pass layer-split control processed the prompt at 5,067 tok/s but took 310.8 s end to end without a drafter. Older 126 tok/s results used a 9,427-token prompt and are a separate context-length regime.

Nsight Systems node traces of the long-request winner captured the same output tokens and acceptance count. In the prefill window, this process had CUDA work on either GPU for 64.9% of the measured span. With host CPU at 100% for prefill, the longest gaps (38–47 ms) had almost no recorded CUDA API activity. Use an unprofiled larger-microbatch comparison before assigning those gaps to any one CPU function. In the late-decode window, coverage across either GPU was 68.8%. The two largest common gaps were around graph rebuilds and preparation. Peer copies counted for 64 ms of aggregate transfer time in the 3.09 s window, while the single-block sparse-mask compaction took 541 ms across both GPUs.

Test a parallel, ordered compaction for long masks and only a few query lists on GA10x. Count selected positions in each 4,096-position chunk, then scatter using the preceding chunk counts. Preserve ascending KV indices, the union across queries, truncation, and -1 padding. Keep the existing path for larger query grids and other devices. Compare against the original kernel on both 3090s and validate the full-model output before judging any end-to-end speedup.

| Warm-tail configuration | Prefill tok/s | Decode tok/s | Wall time | CPU prefill / decode |
|---|---:|---:|---:|---:|
| Microbatch 512, DFlash2 depth 4 | 2105.9 | 86.8 | 152.4 s | 28.9% / 22.0% |
| Microbatch 2048, DFlash2 depth 4 | 3114.0 | 74.0 | 149.9 s | 31.7% / 28.6% |
| Microbatch 2048, DFlash2 depth 7 | 3062.2 | 98.0 | 123.5 s | 34.6% / 43.0% |

The new configuration winner is a 2,048-token full-depth tail with `-b 2048 -ub 2048 --spec-draft-n-max 7` on this workload. All three runs recovered the three labels. Token streams and acceptance differed, so the 123.5 s measurement compares configurations on the same input rather than identical verifier work. The compaction code matched the original index arrays and counts on both GPUs with empty, sparse and dense masks, one- and eight-query groups, non-divisible lengths, and a truncated output capacity. At 127,488 positions and five queries sharing one group, it took 23 us compared with 322–363 us for the original in the replay probe.

The depth-seven Nsight repeat produced the same 8,192 tokens and 6,584 accepted drafts as its unprofiled run. Its prefill trace had work on one or both GPUs for 75.9% of the measured span. In late decode, the combined timeline had traced CUDA kernels or copies for 53.6% at elevated CPU load while CUDA code was also compiling. Quantized matmul led summed kernel time (778 ms), followed by sparse-mask compaction (285 ms). Peer transfers accounted for 52 ms across both GPUs during that 3.13 s window. A 69 ms common gap overlapped graph instantiation and destruction. Several other large gaps had little CUDA API activity. Profile records are in `%TEMP%\llama-event-graph-20261207\profile-d7`. These trace percentages describe this process's recorded CUDA work.

The tiled scan is enabled on GA10x when the sparse mask has at least 32,768 positions and the batch builds at most 16 sparse lists. Set `GGML_CUDA_FA_LONG_MASK_TILES=0` for the original scan. The same-build A/B/A held the depth-seven configuration and workload fixed.

| Sparse-mask scan | Prefill tok/s | Decode tok/s | Wall time | CPU prefill / decode |
|---|---:|---:|---:|---:|
| Tiled | 3181.3 | 113.21 | 110.77 s | 21.3% / 18.5% |
| Original | 3184.5 | 106.81 | 115.08 s | 20.2% / 16.1% |
| Tiled repeat | 3175.1 | 113.20 | 110.84 s | 23.9% / 18.1% |

All three runs matched the 8,192 generated tokens and 6,584 of 11,244 accepted drafts. The tiled path improved decode by 6.0% and shortened the request by about 4.3 s. The rebuilt server and scheduler suite passed, including 456/456 tests in each of the four graph and fallback modes. Raw A/B results are in `%TEMP%\llama-event-graph-20261207\mask-ab`.

The post-change depth-seven Nsight trace confirmed the model used the tiled kernels. For the eight-query group, count and scatter had medians of 11.0 us and 12.5 us, versus 219.3 us for the original scan in the previous depth-seven trace. In the 3.06 s post-change decode window, quantized matmul was the largest aggregate kernel cost (1,072 ms across both ranks), followed by floating-point matmul (192 ms) and Q8_0-to-F16 conversion (181 ms). A 25 ms common gap overlapped graph instantiation and destruction. Additional common gaps of 21–41 ms included graph capture or little CUDA API activity. Next, identify which verifier graph shapes churn and test a larger KV bucket separately from any MoE kernel changes. The attention follow-up is to check why the V conversion takes its full-cache path and measure a strided selected-row conversion before considering fusion. Post-change traces are in `%TEMP%\llama-event-graph-20261207\profile-d7-tiled`. The model output and acceptance matched the unprofiled A/B.

### Wider KV buckets and selected Q8_0 V rows

Compare 512-, 1,024-, and 2,048-token buckets with the same depth-seven request and tiled sparse mask scan. Record decode time, graph preparation, label retrieval, token hashes, acceptance, and CPU load. Keep 512 as the default while testing.

The Q8_0 selected-row dispatcher can choose the full-cache converter even for a contiguous cache. It compares one block per selected row against a dense kernel that packs several rows into one block. Test a converter that gives each warp one row and groups eight warps in a block. Use the existing dense path for short contexts and wide or dense row lists. Keep the half-precision multiplication and the row-zero padding value. Use atomic 32-bit stores so repeated row indices from overlapping lists are safe. Validate exact FP16 output, then benchmark separately from the bucket experiments.

The first wider-bucket trial produced 37 large decode captures at both 1,024 and 2,048, compared with 19 at 512. The pooled indexer's shape padding explicitly checked for a 512-token bucket. Allow the same single-sequence padding for the wider buckets and rerun before evaluating the trade-off.

After indexer alignment, the bucket comparison with selected V rows disabled was:

| KV bucket | Decode tok/s | Total wall time | Large captures | Deferred prepare wait | Decode CPU |
|---|---:|---:|---:|---:|---:|
| 512 | 114.05 | 109.85 s | 19 | 219 ms | 15.6% |
| 1024 | 115.27 | 108.90 s | 11 | 88 ms | 18.3% |
| 2048 | 103.69 | 116.43 s | 7 | 46 ms | 17.7% |

The 1,024-token bucket preserved the generated tokens with a small change in draft acceptance. The 2,048-token run changed the token stream and accepted fewer drafts. All three recovered every planted label. Larger buckets stay opt-in.

The isolated Q8_0 converter matched dense conversion bit-for-bit on both GPUs, including widths 64, 256, and 512, empty and padded lists, duplicates, and row zero. With 127,488 cache rows of width 256, the dense kernel took about 106 us. The selected-row kernel took 6.1 us with 2,500 live list entries and 27–28 us with 16,000 live entries. At bucket 512, the same-build full-model test with selected rows on reached 117.86 decode tok/s versus 114.05 off, with identical 8,192 output tokens and matching 6,584 of 11,244 accepted drafts. The optimized path is enabled on GA10x for eligible long contiguous row lists and can be disabled with `GGML_CUDA_FA_Q8_SELECTED_ROWS=0`.

The rebuild with selected rows enabled by default reached 115.75 tok/s with bucket 512 at 19.2% mean decode CPU. Combining the default selected-row path with `--qwen4-kv-bucket 1024` reached 3,197.3 prefill tok/s, 118.74 decode tok/s, and 107.22 s total at 25.2% prefill and 19.8% decode CPU. The combined run matched all 8,192 tokens and the 1,024-bucket acceptance count of 6,582 out of 11,258. It recorded 11 large decode captures and 86 ms total waiting for deferred preparation. The backend scheduler passed 456/456 in each of the four graph and fallback modes. Raw runs and the isolated converter probe are in `%TEMP%\llama-event-graph-20261207\bucket-v`.

The combined Nsight repeat at 1,024 matched the tokens and acceptance. The prior 3.06 s decode trace contained 1,706 dense Q8_0-to-F16 launches at a 106.3 us median and 181.3 ms summed across GPUs. The new 3.08 s decode trace contained 1,732 selected-row launches at an 11.97 us median and 20.9 ms summed across GPUs. It recorded zero launches of the previous dense Q8_0 conversion kernel. Quantized matmul remained the leading GPU cost. A 23.7 ms common gap still overlapped graph instantiation and destruction. The new profile is in `%TEMP%\llama-event-graph-20261207\profile-bucket-v`.

### Potential Next Optimizations
1. **Profile captured BF16 AllReduce**: measure its cost per verifier step with fixed input and one-second host CPU samples. If revisiting candidate batching, compare per-row IDs and scores on identical logits before rerunning generation throughput.
2. **Verify the performance of the MTP cache with graph-owned Meta views**: track draft-round latency and scheduler reallocations independently of output and acceptance changes. The cache remains experimental.
3. **Mixed-type routed+shared expert fusion**: investigate `Q4_K` routed + `Q8_0` shared expert fusion in `fusion.cu` only if profiling shows `ffn_shexp` is a top residual bottleneck.
4. **Pre-PR cleanup**: remove `WORK_ORDER_TENSOR_PARALLEL.md` before opening any upstream PR.

---

## 1. Repository, Branch, and Workspace Rules

- **Workspace**: `d:\DeepThought\Projects\llama.cpp`
- **Target branch** `cuda-allreduce-p2p-loop` on the `zcomputerwiz/llama.cpp` fork.
- **Earlier baseline** `2dd84fe3e` on `cuda-allreduce-p2p` contains the original DFlash, DMTP, and Meta work orders.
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

### 2026-12-12 - Review of Meta allocation, speculative decode and encoder reuse

Meta compute metadata now starts at 16,384 tensor records per rank per rotation and grows on demand. Failed rank allocations release earlier ranks, clear stale references and invalidate failed graph plans for retry. The scheduler regression covers both compute and weight retries. The scheduler suite passed 470/470 and the CUDA0 LIGHTNING_INDEXER, TOP_K_MASK and TOP_K_QSA tests passed 306/306.

With separate MTP and DFlash2 contexts, --qwen4-reclaim-mtp now also drops eligible DFlash2 scratch after the prompt. The 325K Q4/Q4 run with GPU vision and all three reclaim options matched the prior 224,409 + 2,048 token run exactly (1,368/4,746 drafts accepted). Median adapter use was 23,155/21,199 MiB in both runs with DFlash2 cleanup, versus 23,321/21,207 MiB previously. These are system-wide samples on different runs. The final run reached 69.03 tokens/s at 31% mean decode CPU. Around 911-962 generated tokens, server private commit fell from 75.6 to 55.8 GiB after reducing Meta reservations. Resident memory stayed near 26 GiB. This is not a VRAM saving or evidence of a throughput gain.

Two consecutive image requests matched control messages and acceptance (28/140 each). Two 6,189 + 512 requests with loop tail 2048, early device state, peer slots and pooled-input verification matched each other's token IDs (343/1165 and 344/1158 drafts). Logs under %TEMP%/llama-event-graph-20261207 in review-dflash-20261212, review-image-20261212 and review-repeat-20261212. The original Unsloth allocation failure was not replayed.

### 2026-12-12 - SM86 routed expert tensor-core load ordering

Elevated Nsight Compute on CUDA0 measured 21.27% achieved occupancy and 67.19% scheduler cycles without an eligible warp on the isolated five-token Q6_K down case. The Q8_0 6144 x 2048 eight-token projection reached 73.93% DRAM throughput. The standalone five-token Q4_K case selected MMVQ. Use the model trace for fused gate/up timings.

Start the single-stage routed expert weight copy before loading activation fragments and make the one-iteration bound explicit. Keep the original dense schedule. The broader prototype made the 32-block dense Q8_0 median worse (5.024 to 5.536 us). Across 120 control and 130 prototype verifier replays with 226 reductions each, fused Q4_K fell from 34.400 to 30.144 us and Q6_K down from 24.992 to 20.544 us. Final binary register counts per thread fell from 191 to 145 and 138 to 71 respectively. The original dense Q8_0 count of 190 is preserved. GGML_CUDA_MMQ_FEW_SINGLE_STAGE=0 disables the entire single-stage path.

Unprofiled original vs expert-only build, 122,083 prompt + 8,192 generated, 256K Q4_0/Q8_0, loop 2, tail 2048, DFlash2 depth 7, grouped thresholds 4, indirect indexer, async selector, early device update and no peer slots. Decode was 144.58 vs 147.31 tokens/s at 22.2% vs 23.0% machine CPU, prefill 3341 vs 3353 tokens/s. One pair only. All token IDs matched, with 6582/11258 drafts accepted in both. Seven shape checks and six routed/fused checks passed on each 3090. Artifacts in %TEMP%/llama-ncu-1212 and %TEMP%/llama-event-graph-20261207/{tc-load-1212,tc-final-1212}.

### 2026-12-12 - Qwen4 hyper-connection normalization and activation packing

On SM86, the existing --qwen4-hc-fuse default now also packs normalized F32 stream values directly into the few-row Q8_1 activation layout for eligible Q8_0 down projections (8192 x 256 or 260, 5-8 tokens). The kernel retains the normalized F32 output for the gated mix. No weight repacking or new persistent allocation. GGML_CUDA_HC_NORM_PACK=0 disables only this optimization at process start. --no-qwen4-hc-fuse disables both this and the earlier gated projection fusion.

Nsight Systems showed a second reshape between the flatten and projection in the actual server graph. The first attempted capture with no matches is excluded. Across 130 control and 136 enabled verifier replays with 226 reductions, the median total kernel time for 113 affected pairs per replay fell from 564.4 to 301.7 us on GPU 0 and 568.9 to 301.9 us on GPU 1. These savings overlap across GPUs. The rebuilt default, with no explicit fusion option, showed 113 fused kernels and zero separate 8192-wide packs per rank in a 132-replay sample. Median verifier duration was 27.11 ms vs 27.17 ms in the control. Internal common gaps measured 3.36 vs 3.14 ms. Neither GPU had a tracked kernel or copy for 25.2% of the final 5.09-second window. These trace samples have different CPU loads and do not establish a change in idle time.

Unprofiled same-binary A/B/B/A used 122,083 prompt tokens and 8,192 generated, 256K Q4_0/Q8_0, tensor split, loop 2 with tail 2048, DFlash2 depth 7, early state, indirect indexer, async selector and no peer slots.

| Packing | Prefill tok/s | Decode tok/s | Machine CPU prefill / decode |
|---|---:|---:|---:|
| Off | 3365.66 | 144.40 | 30.4% / 27.4% |
| On | 3381.37 | 153.10 | 28.6% / 20.0% |
| On | 3394.52 | 148.76 | 30.5% / 24.2% |
| Off | 3346.96 | 148.89 | 32.4% / 19.7% |

Mean decode was 150.93 vs 146.65 tok/s (+2.9%). CPU load varied and the second pair was effectively tied. The final guarded default build was also profiled for the full 8,192-token generation (145.15 tok/s, 24.7% decode CPU), excluded from the averages. All five streams matched exactly and accepted 6582/11258 drafts. HC_NORM_PACK passed 12 cases per GPU in both modes for 4-9 tokens and both widths. Logs in %TEMP%/llama-event-graph-20261207/hc-profile-1212, hc-bench-1212 and %TEMP%/llama-hc-pack-1212.

### 2026-12-12 - DFlash2 state handoff and AllReduce overlap

Set LLAMA_DFLASH_STATE_PREFIX=1 before starting the server to test e774e39c1. Leave --dflash-local-h-nextn off. The single-sequence DFlash graph views the first n_tokens rows only when all requested row indices fit. A deferred MTP update can select a row after accepted tokens, so a row-zero-only shortcut misses this workload. Graph reuse checks the bounds again. Other shapes can use the full source. Reuse also rejects changes between host and device row input before dereferencing h_rows.

In sampled decode, the full handoff appeared 121 times at 67,141,632 bytes (140.576 us median). With the view, no full transfers remained and the 262,144-byte copy appeared 124 times (2.304 us median). The 2,048-token outputs matched with 1524/3654 accepted drafts. The separate local-h-nextn option had one profiled bad_function_call failure of uncertain cause. Its unprofiled repeat completed with different output and 6303/13214 accepted at 124.86 tok/s and 28.8% CPU.

A 5.085 s HC capture showed 25.2% of the timeline without recorded kernel or memcpy activity on either GPU. Of 468.5 ms inside graphs, 408.54 ms fell between 32 KiB transfers and the reduction add. Across graph boundaries, about 295 ms of 444 ms before async copies elapsed before API entry. These measurements do not isolate driver latency or prove the link is saturated.

Rejected experiments on the two 3090s
- Relaxing interior peer-slot dependencies left a 34.45 us median convert-to-add gap. Copy-to-add medians varied from 26.88 to 32.43 us with load. No convincing win.
- Forking the BF16 send onto a second captured stream allowed 55 independent Q8_0 shared projection pairs to run before joining. A new 27.88 us median projection-to-copy gap appeared. Median verifier span rose from 27.740 to 28.422 ms and median internal idle from 3.991 to 4.916 ms (129 control and 132 candidate graphs). Tokens and acceptance matched. Decode CPU was 44.0% control and 19.6% candidate. Removed the prototype and rebuilt. The other dense projections consume the normalized reduction result.

Long runs used 122,083 prompt tokens, 8,192 generated, context 256000, tensor split, Q4_0 keys, Q8_0 values, loop 2 with tail 2048, seven DFlash drafts, grouped thresholds 4, early device state, HC packing on and peer slots off. Logs under %TEMP%/llama-event-graph-20261207/idle-profile-1212 and idle-bench-1212.

| Prefix | Prefill tok/s | Decode tok/s | Machine CPU prefill / decode |
|---|---:|---:|---:|
| On | 3370.37 | 154.88 | 32.1% / 13.1% |
| Off | 3389.38 | 152.16 | 26.0% / 14.7% |
| Off | 3289.25 | 140.47 | 39.4% / 41.0% |
| On | 3300.57 | 141.31 | 43.1% / 39.1% |

Both pairs favored the prefix (+1.79% and +0.60%). The prefix also had slightly lighter decode CPU load in each pair, so the wall-time effect remains uncertain. All four token arrays matched exactly with 6582/11258 accepted drafts. The rebuilt scheduler passed 470/470. Keep opt-in pending wider coverage, including 325k Q4/Q4.

### 2026-12-12 - Automatic tensor-split DFlash2 tuning (3d8bba690)

The common CLI selects the validated settings when both -sm tensor and --spec-type draft-dflash2 are present. See tools/server/README.md for individual disable switches. --no-tensor-dflash-defaults skips the added defaults and retains existing flags, environment settings and backend defaults. The state prefix and early DMTP update now default on in this profile. Keep AllReduce add fusion, outbound peer slots, local h_nextn, and VRAM reclamation opt-in. The reference script replaces --cuda-ar-fuse-add with --no-cuda-ar-fuse-add before launch.

The old loop adapter (looped-qwen4-loop_old.gguf) was used for both runs. Keep -np 1 --loop 2 --loop-prefill-tail 2048 --spec-draft-n-max 7 and the model, loop and draft file arguments explicit. Other settings matched the 122,083 + 8,192 workload above. No tuning environment variables were required for the automatic run. Logs confirmed indirect Q4_0 pooled keys and async Meta-to-CUDA transfers.

| Configuration | Prefill tok/s | Decode tok/s | Machine CPU prefill / decode |
| --- | ---: | ---: | ---: |
| Automatic | 3413.38 | 154.42 | 20.3% / 12.6% |
| Profile disabled, previous explicit settings | 3286.64 | 138.96 | 47.9% / 47.0% |

All 8,192 token IDs matched, including the previous reference hash. Both runs accepted 6582/11258 drafts. CPU loads differed too much to infer a throughput improvement. Argument tests, 470 scheduler tests and help checks for the 17 added negative flags passed. Logs in %TEMP%/llama-event-graph-20261207/defaults-1212.

### 2026-12-14 - 128-resident Qwen4 expert cache plan

Scope: opt-in, exact 40 physical target layers x 256 experts x top 8, 128 resident per layer across both ranks. MTP, shared experts and dense weights stay fully resident. Loop slots 40..55 alias layers 12..27, with 56..71 for pass 3. The current CUDA tensor split shards every projection. Lanilen/llama.cpp polaris d98bc501e uses a host-expert cache and scheduler copies with CPU miss computation. Reuse its answer-frequency prior and predictor format, but do not put a synchronous host lookup into every captured split.

1. Capture the rank-0 fused top-k output on device, preserving batched token order, virtual layer and verifier rows including rejected drafts. Read once after completion. Check completeness against the graph and compare generated token IDs to the uninstrumented control. Profiled timing includes instrumentation.
2. Replay real batches against Lanilen's prior and adaptive 128-entry rankings. Count distinct cold experts per layer batch, recurring misses, loop-pass overlap and bytes per rank using actual Q4_K/Q5_K/Q6_K widths. Compare prediction against both fixed residency and a future-aware upper bound. Report prefill separately. No data-dependent pruning.
3. Validate the v2 predictor against held-out vectors before consuming live hidden states. Schedule prediction ahead of time, off the verifier thread. Track prediction completion, refill bytes, ready-before-use, spare exhaustion and wait time. No lookahead into rejected rows for quality-sensitive predictions.
4. For residency, separate bulk prefill streaming from decode. Stage cold gate/up before down, with separate upload and compute streams. Publish a replacement only after its copy finishes and reuse a slot only after both its prior consumers finish. Keep the previous map usable during refill. Budget spare slots separately from 128 resident slots. A missing route must always have an exact backing path. Require a fallback for unsupported graphs and shapes. Do not enable model placement until every dispatch can safely read all experts.
5. Gate on full token parity, acceptance, VRAM, CPU, H2D and uncovered transfer time in the usual 122K/8192 run. A simulator does not establish real latency or memory savings.

### 2026-12-14 - Trace, predictor and CUDA residency prototype results

See tools/qwen4-experts/README.md. Commits 9a6610a61 and 9c2da26fd. The live server still loads all weights. Use GGML_CUDA_EXPERT_TRACE only on a dedicated single-slot diagnostic process. The capture contains hidden states. The first fused-only capture missed part of prefill. The second captured the unfused argsort path, 61 prompt batches and 1,563 verifier rounds including the final four-row batch, with hidden taps at 13 and 26. The 122,083-token prompt, 8,192 generated tokens, 256K Q4/Q8, loop 2 with 2,048 tail, new adapter, and draft depth 7 produced the same token hash a588cc14d4cc9f4308bc7ebb65cf58cd252c5643437a11277732d47af2fee17b and 6,628/10,937 acceptance as the original. Instrumented decode was 147.96 tok/s at 36.1% machine CPU. Scheduler passed 470/470. The predictor matched top 128 on all 24 held-out vectors with maximum probability error 1.79e-7. CPU prediction time was 2.3-3.1 ms per forecast in two checks.

9,717/10,240 distinct physical experts in first-pass prefill and 10,057/10,240 in decode (all verifier rows). 93.47% of second-pass distinct selections also occurred during pass one of the same round and layer. A static 128-slot prior covered 72.97% of selections. Replacing all predicted slots hit 92.76% but required 152.89 MiB demand plus 114.94 MiB refills per GPU per round. Instead retain already transferred misses by exchanging slot indices. Recent counts alone hit 94.41% at 128. Adding the predictor reached 94.55%. These are replay measurements, not a speedup.

| Resident + spare per layer | Hybrid hit rate | MiB per GPU per round | Cache MiB per GPU | Parallel transfer ms/round | Slower rank p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 + 32 | 94.55% | 125.67 | 6375 | 16.64 | 30.91 |
| 160 + 32 | 97.33% | 62.97 | 7650 | 7.81 | 15.93 |
| 192 + 32 | 98.92% | 25.77 | 8925 projected | untested | untested |

Separate CUDA benchmark, actual quantized shards, known schedules, one nonblocking stream and host worker per rank. Machine CPU sampled at 100% during parallel replays. All final resident shards matched the packed host bytes on both ranks. Single-thread submission at 128 averaged 17.54 ms, slower rank p95 37.22 ms. No inference ran alongside these transfers. Do not subtract these numbers from decode time. Each 128-slot round touched cold experts in 33.3 layers on average (26.1 at 160), peak 30 cold in one layer (22 at 160). Whole-layer miss barriers are a poor fit.

Next integration target: 160 + 32 and a 128 + 32 comparison. Keep gate/up and down separately schedulable, reuse first-pass misses in the second, run ready expert groups before waiting on cold groups, and avoid host reads between layers. A CUDA graph-safe fallback for cold misses and spare exhaustion is required. Verify prefill separately: the transfer prototype only replays decode. Profile times from router to ready, ready to first cold use, and free-slot waits. The extra forecast work contributed just 0.14 percentage point at 128, so keep a recent-only control. Logs under %TEMP%/llama-event-graph-20261207/defaults-1212, run 091000. Do not publish the trace.

### 2026-12-14 - Shared branch scheduling and 160 + 32 cache plan

1. Measure the fully resident model first. On Windows GA10x capture, fork the seven shared-expert operations on each rank when the router input is ready. Join at the add after the routed AllReduce. Require exact dependencies, single-use intermediates and no concurrent writes to the activation. Use stream-local scratch because the serial graph reuses allocations. Leave generic concurrent events, grouped kernels, peer ordering, prefill and smaller verifier shapes alone. Count matches at capture, then measure overlap and elapsed verifier time with Nsight Systems. Check unprofiled output and acceptance separately.
2. Retain IDs for released spares. Keep the 160 primary slots and 32 temporary slots. Before uploading a primary miss, reclaim a matching spare or overwrite the oldest free slot. Score primary admission independently of spare hits. Use stream dependencies to protect leases and publish completed shards before consumption. Count actual upload bytes, overwritten spares, and exposed waits separately.
3. For live placement, handle 2,048-row prefill separately. Decode must preserve exact grouped dispatch on both ranks, allow hot rows to launch before a cold group and reuse pass-one shards through pass two. Provide a bounded fallback for excess demand. Measure router-to-dispatch, first cold access, copy completion, slot reuse and per-rank stalls. The pinned host store and device map lifetime must outlive all captured graphs. Keep the server fully resident until these paths are validated.

Transfer-only comparison using `llama-qwen4-cache-replay --parallel` and the 1,563-round 160-slot schedule. Same allocation of 7,650 MiB per GPU. Baseline 62.97 MiB/rank/round, 5.68 ms wall/round, slower-rank p95 11.56 ms, CPU 18.3%. With `--reuse-spares`, 27.90 MiB/rank/round, 2.60 ms wall/round, p95 5.68 ms, CPU 19.3%. All populated resident and spare shards verified on both ranks. The tool knows each round's merged misses and processes them in ID order. Measure again with live routing before estimating decode latency.

Separate pass-ordered simulation with `replay.py --slots 160 --spares 32` reserves matching spare IDs at each router before replacing the oldest unused spares. It does not look ahead to pass two. The same trace yielded 98.84% hits, 27.37 MiB per GPU per round (p95 59.44 MiB), 16.45 physical layers needing an upload on average and no overflow. This estimate uses the actual loop order. It needs a fallback for other workloads.

The fully resident path in bca76af95 is off by default. Set `GGML_CUDA_META_SHARED_BRANCH=1` before startup and look for `CUDA shared expert forks 55/55 in 114 subgraphs` on eight-row verification. Layer zero has intervening PLE operations. This path neither enables the generic graph optimizer nor changes cross-device synchronization. With Nsight Systems node tracing after token 400, 122,083 prompt tokens and 2,048 generated tokens, both outputs matched with 1,555/3,430 accepted. Logs in %TEMP%/llama-event-graph-20261207/branch-profile-1214.

| Schedule | Full verifier replays | Median / p95 ms | Kernel overlap ms GPU 0 / 1 | Median both-idle ms within verifier | Both idle across trace |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial 132033 | 136 | 26.617 / 28.195 | 0.011 / 0.011 | 2.900 | 23.05% |
| Shared branch 131907 | 144 | 25.530 / 27.205 | 2.038 / 2.018 | 3.036 | 23.06% |

Kernel overlap is summed kernel duration minus the union of kernel intervals on each rank. Median kernel count stayed at 4,251 per GPU. The overlap saved less than its full duration because concurrent kernels took longer. The 32 KiB peer copy to reduction add still dominated both-idle gaps inside graphs. This trial improved GPU scheduling without reducing that gap.

Unprofiled 122,083 prompt / 8,192 forced generation, loop 2 with tail 2048, new adapter, depth 7, 256K Q4/Q8. First pair used the prototype. Reverse pair used the final router and view guards and scratch lifetime through the join. All four token hashes matched a588cc14d4cc9f43 (prefix) with all three labels and 6,628/10,937 drafts accepted. The CPU replay tool ran briefly during 132159. Mean decode improved from 159.88 to 164.73 t/s (+3.04%). Keep opt-in pending wider workload coverage.

| Run | Schedule | Prompt t/s | Decode t/s | Decode CPU |
| --- | --- | ---: | ---: | ---: |
| 131419 | Serial | 3414.16 | 159.54 | 11.2% |
| 131604 | Shared branch | 3402.35 | 164.97 | 9.6% |
| 132159 | Shared branch | 3367.34 | 164.50 | 12.3% |
| 132345 | Serial | 3396.99 | 160.21 | 8.8% |

### 2026-12-14 - Live two-rank expert placement

See tools/qwen4-experts/README.md for settings. Full residency remains the default. Use a fresh build configuration to pick up expert-cache.cu. The opt-in path requires the exact Qwen4 UD-Q4_K_XL rank-local tensor shapes and quantization mix, two equal tensor ranks and Windows GA10x. It leaves MTP alone. Each rank maps 10,200 MiB of pinned host shards and allocates 7,650 MiB of device weights plus the route map. Confirm both placement messages before measuring. The original quantized kernels consume either a gathered full plane or remapped small-batch IDs. The device policy maintains one 192-slot pool, protects the current selection and evicts by decayed counts. The predictor remains offline. The live map can evict between loop passes and fetch an expert again if necessary.

The first small test (144825) matched all 192 tokens and 123/465 accepted drafts. The first long run (145154) overlaps down refills with gate/up. It staged large batches from the current device map and mapped host weights. Small-batch counters reported 175,248 dispatches per GPU, 47,050 and 47,046 fills, and 46,838 and 46,834 MiB respectively. Bulk staging requested 161,661 MiB per GPU including initialization. Replaced atomic ordering of misses with a ballot prefix to make tied eviction order reproducible. The hot-first option splits grouped gate/up into two complementary sets. The quantizer must preserve skipped output rows for both sets. A stream event protects each consumer and joins the down transfer before reusing the routing state.

Live tests of 31be2201d and its initial prototype. Same 122,083/8,192 forced workload as above, shared branch enabled throughout. Every token ID matched the original 131419 control, including all validation labels. Acceptance was 6,628/10,937 throughout. System CPU includes background tasks. Memory figures are median total used MiB per GPU from nvidia-smi during decode, sampled about every two seconds.

| Run | Placement | Prompt t/s | Decode t/s | Prompt / decode CPU | Decode MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 145154 | Initial cache with down overlap | 1301.98 | 122.26 | 37.6% / 32.9% | not sampled |
| 145637 | Cache with hot-first split | 1311.53 | 123.90 | 32.5% / 23.8% | 17268 |
| 145953 | Fully resident | 3292.78 | 156.34 | 41.0% / 25.4% | 19746 |

Hot-first reported 87,584 splits, 47,045 fills and 46,833.70 MiB of small-dispatch traffic on each rank. Counters are cumulative and include warmup. The 2,478 MiB per rank saved during decode costs 20.8% of decode throughput and 60.2% of prompt throughput here. The initial run differs in CPU load and tie handling. Keep hot-first experimental. Prefer full residency when it fits. The next high-value work is reducing bulk staging time, measuring the exposed transfer intervals with Nsight, and comparing the two schedules on identical builds with alternating order. Validate multiple requests and larger context sizes before deployment. The 325K Q4/Q4 setup is untested. The new build passed all 470 scheduler cases, argument tests and three offline replay tests.

### 2026-12-14 - Prefetching the next layer during prefill

Commit 1ea6670ca. Same 160 + 32 cache, hot-first and shared branch on, loop 2, tail 2048, Q4/Q8, 256K context, one slot. Both 122,083 / 8,192 runs matched every token from 131419 and accepted 6,628/10,937 drafts. The single pair shows a large prefill improvement and no clear decode change. CPU values include other tasks. VRAM is sampled median total usage on each GPU.

| Run | Prefetch | Prompt seconds | Prompt t/s | Decode t/s | CPU prompt / decode | Decode MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 170259 | off | 91.86 | 1328.98 | 134.41 | 17.8% / 14.2% | 17265 |
| 170048 | on | 42.51 | 2872.04 | 134.96 | 19.5% / 10.2% | 17336 |

All 47,045 small-batch fills matched per rank. The copy stream staged 154,081.25 MiB per rank with 154,011 MiB consumed. The loop restart discarded 70.25 MiB of lookahead. A 23,092-token diagnostic with 96 generated tokens also matched. Nsight Systems traces 165808 and 170000 in %TEMP%/llama-event-graph-20261207/expert-profile-2 show GPU 0 mean stage_plane duration fell from 5109.8 to 269.5 us. In the prefetch trace, 77.1% / 77.0% of large H2D copy time overlapped same-rank kernel intervals (copies >= 16,000,000 bytes). This includes any other large H2D traffic. Use the unprofiled long run for throughput.

Three uncached requests per fresh server (12,700 / 1,639 / 12,700 prompt tokens, 256 generated each). Without prefetch, the third request took 9.966 s to prefill. With prefetch alone it took 9.843 s because the first two generations evicted weights below ID 192. The fixed tail and mapped reads together transferred 32,734 MiB per GPU on request three. On the first uncaptured batch of at least 2,048 rows after decode, the revised path restores missing prefix weights using slots occupied by tail experts. This reduced that transfer to 20,800 MiB and prefill to 5.005 s. It also added about 1,751 MiB per GPU in subsequent decode refills. Total request time still improved from 13.35 s to 8.97 s. All three token arrays and draft counts matched their respective controls. Artifacts under repeat-ep2, runs 170600, 170705, 170845. Use GGML_CUDA_EXPERT_PREFETCH=0 for the original schedule. Prefetch defaults on only within the optional 160 + 32 cache.

Fresh-server decode trace 171243 in expert-profile-2, 122,083 / 2,048, 73.6% system CPU during decode. Output and 1,555/3,430 acceptance matched the earlier 2,048-token control. In 101 full verifier graphs (226 reductions across ranks), median kernel spans were 33.84 / 33.76 ms. Of 168 fill launches per rank, the aggregate median fill duration was 3.06 / 4.03 ms per graph, with 2.10 / 3.08 ms outside other same-rank kernels. The corresponding time for 112 route plans was 0.23 ms per rank outside other kernels. The median interval sum when only fill kernels ran across both ranks was 2.07 ms per graph. These are kernel intervals and can include simultaneous copies. They do not establish recoverable latency. Prioritize evaluating earlier cold-weight dispatch on the slower rank and eliminating the second map lookup when grouped gate/up and down consume the same selection.

Final-build warm check, 1,704 / 256 request then 122,083 / 8,192 on one server with prompt caching disabled. Runs 170946 (cache with prefetch) and 171445 (fully resident) matched all token IDs on both requests and accepted 6,223/13,773 drafts on the second. Both diverged from the fresh-server reference at generated token 164 on request two. These runs predate the MTP reset below. With 66.2% / 64.7% decode CPU respectively, cached prompt and decode were 2,860.53 / 95.40 t/s versus resident 3,255.52 / 115.74 t/s. All labels matched. Final regression checks passed 470 scheduler cases, argument parsing and three replay tests.

### MTP state on slot reuse

The MTP head pairs each token with the preceding target hidden state. On a reused slot, position zero inherited the previous request's pending vector even with prompt caching disabled. Reset that vector for each sequence starting at position zero. Keep it for later chunks and resumed prefixes.

Regression procedure: run the 122,083-token coding prompt on a fresh server and again after a 1,704-token prompt with 256 forced outputs, using one slot, no prompt cache, greedy DFlash2 depth 7 and loop 2 with a 2,048-token tail. Compare actual token IDs and draft counts. In the 320-token diagnostic replay, the first MTP route differed at prompt position zero. The target routes and hidden taps matched through prefill and 13 verifier rounds. The second proposal in round 14 changed after 52 emitted tokens. The first emitted difference was token 164 (" Capacity" vs " Tested"). With the reset, all 42,894,992 bytes of routing and hidden-tap records for the long request matched the fresh run. Diagnostic logging was removed before the full runs.

After the reset, reused-slot runs 195844 (fully resident) and 200034 (160 + 32 cache, both ranks confirmed) matched all 8,192 fresh-server token IDs and accepted 6,628/10,937 drafts. Prompt / decode rates were 3,475.91 / 166.37 and 3,062.01 / 136.92 tok/s respectively. System CPU during prefill / decode was 19.3% / 10.1% and 19.5% / 11.1%. These are single correctness runs with different CPU load from the original warm check. Do not attribute the timing changes to the reset.

### Loop state and reasoning on reused slots

Greedy seed 42, reasoning on, natural EOS allowed up to 12,288 generated tokens, DFlash2 depth 7, 256K Q4/Q8, 2,048-token full-depth tail. Each server received the 122,082-token coding prompt, a short modular arithmetic prompt and the coding prompt again with prompt caching off. Counts below are streamed IDs before the closing think marker (248069). Streamed ID counts can be slightly lower than server generation counts. See %TEMP%/llama-event-graph-20261207/loop-reason-1214.

| Passes | LoopCD | First | Repeat | Common output prefix | First / repeat decode tok/s | System CPU during decode |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 2 | 0.20 | 5,921 | 12,169 | 708 | 127.3 / 107.6 | 12.7% / 10.1% |
| 3 | 0.15 | 7,066 | 6,954 | 5,317 | 92.6 / 93.3 | 14.3% / 15.6% |

Only the first loop 2 coding answer reached EOS. All four exited reasoning. No identical 32-token reasoning span appeared more than three times. This checks exact repetition only. With LoopCD off, fresh loop 2 and 3 reasoning lengths were 10,089 and 11,725. The latter repeated one 32-token span six times. All four math answers ended naturally and returned 649. One prompt cannot establish a quality ranking.

Temporary per-rank comparisons after 120,034 prefix tokens checked distinct addresses and identical bytes at each copy. Each extra pass covered 144 copies across both ranks (569,627,392 bytes), covering K, V, indexer K, recurrent state, conv history and replay inputs. Slots 40-55 and 56-71 mapped to layers 12-27. Both depths passed. This checks the handoff, not numerical parity with full-depth prefill.

Loop 2 runs 204129 and 204338 varied the initial coding generation (1,024 vs 12,258 tokens), then ran the same math request and 1,024-token coding replay. The two replay traces matched in routing and hidden taps through prefill and 225 verifier rounds. The fourth proposal changed at n_gen=691. The accepted IDs still matched that round. Expert IDs changed for earlier rows by layer 5, before the loop, and output diverged at streamed token 709. The long initial trace exceeded the capture buffer, so comparisons use the replay traces and round logs.

### MTP graph lifetime and DFlash2 handoff

Run 205913 captured the MTP head vector and selector lattice. At position 122772 the target pending vector and first draft ID matched, but the MTP head differed by 0.046% in relative L2 norm. Scores for IDs 1510 and 198 changed from 20.0833 / 20.0051 to 20.0030 / 20.0295. The selector chose the higher score both times. Replaying just the second vector in a fresh process (210325) reproduced the entire disputed lattice and all 1,024 streamed IDs of the divergent replay.

In 210444, all 122,772 live MTP K, V and indexer rows matched. Clearing even the stale padding did not restore the original output. Resetting the Meta MTP graph slots at position zero (211219) restored the sampled hidden vectors, scores and output. Keep graph reuse within a request and on nonzero continuations. The exact operation responsible for the small numerical difference inside MTP remains unidentified.

With --no-meta-mtp-cache, two controls failed during the 256 KiB MTP prefix copy into DFlash2. The Meta view mapping was missing on readback. Give cached DFlash graphs their own Meta mappings so that rebuilding the producer cannot invalidate the view. The patched cache-off control (211602) completed 12,288 coding tokens, the math request and a 1,024-token repeat without the assertion. Different cache settings can still produce different text.

Final build, same reasoning workload and request order as above, graph cache on. Both repeated coding requests matched their original fresh-server token IDs, reasoning lengths and draft counts. CPU columns are system utilization during decode.

| Run | Passes | Streamed IDs per request | Reasoning IDs | Accepted / drafted | First / repeat tok/s | First / repeat CPU |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 212011 | 2 | 12,258 (EOS) | 5,921 | 9,221 / 21,252 | 128.11 / 130.70 | 13.1% / 7.6% |
| 212501 | 3 | 12,288 (limit) | 7,066 | 8,857 / 24,005 | 94.60 / 94.84 | 6.9% / 7.0% |

Both math responses matched the previous correct answers. Scheduler tests passed 470/470, including cached Meta views, and the argument parser passed. Temporary capture and replay code was removed. No new CLI flags are required.

### Qwen4 live residency and prediction experiments

Two RTX 3090s, equal tensor split, shared branch enabled, one slot, loop 2 with 2048-token prefill tail, DFlash2 n_max 7, greedy, reasoning off. Each fresh server received an uncached 1704 / 256 warmup followed by 122083 / 8192 forced generation at 256000 context and Q4_0/Q8_0 KV. See tools/qwen4-experts/README.md for controls. The environment budget includes 32 additional slots, so setting 160 means 192 actual slots. Memory for the full host backing remains 10200 MiB per GPU.

| Run | Policy | Prefill tok/s | Decode tok/s | CPU prefill / decode % | Small plans | Fills | Small MiB per GPU |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 074613 | 160 separate plans | 2986.86 | 132.03 | 19.6 / 9.1 | 175168 | 46508 | 46302.37 |
| 074948 | 160 reuse | 3016.62 | 133.85 | 26.8 / 14.4 | 87584 | 46508 | 46302.37 |
| 075425 | 192 reuse | 3159.61 | 148.32 | 20.8 / 21.5 | 87584 | 12028 | 11972.17 |
| 080250 | 160 reuse + predictor | 3014.99 | 134.44 | 39.1 / 41.5 | 87584 | 41405 | 41207.05 |
| 080507 | 160 reuse + longer history | 3009.73 | 136.99 | 39.2 / 25.7 | 87584 | 43366 | 43134.12 |
| 080722 | 160 reuse + early down | 2992.15 | 130.91 | 41.2 / 28.4 | 87584 | 46508 | 46302.37 |

Counters subtract the first request. MiB represents requested weight payload, excluding other PCIe traffic. All output token hashes matched (a588cc14d4cc9f43 prefix), including all three validation labels. All accepted 6628/10937 drafts. Exclude runs 075209, 075738 and 080022 from policy comparisons because a harness conditional skipped overrides. The corrected experiments logged both ranks' settings. System CPU utilization includes unrelated workloads. Single runs cannot establish small speed differences.

Use full residency for speed when it fits. The 192 setting saves about 1240 MiB per GPU relative to the 10200 MiB of routed experts, after 35.13 MiB staging. It cut small transfer bytes by 74% compared with 160 and halved bulk traffic. The two ranks need different quantized shards, so copying a rank's cached bytes across NVLink cannot satisfy the other rank's miss. The route map persists across loop passes. Down reuse only applies to identical router and activation tensors in the same graph scope and stream.

The asynchronous CPU predictor applied 458 forecasts on the long request. Its checker matched all top-128 sets on 24 reference vectors, max absolute difference 1.79e-7. Prediction changes eviction order only. Earlier speculative upload simulations incurred excessive refill traffic. Keep prediction, longer history and concurrent down and gate/up refills optional. Separate the latency of collecting features and reading mapped scores from transfer savings in future profiles.

### 325K context and Meta MTP slot growth

Same hardware, expert budget 192, no predictor, -c 325000 (rounded to 325120), target and draft K/V Q4_0, -b 2048 -ub 2048, text only. Each process handled a warmup and then a fresh 314553-token prompt. Run 080940 finished prefill but hit cudaMalloc failure on CUDA0 about 35 tokens into decode. Meta requested 623.93 MiB for a new graph buffer. A subsequent 619.27 MiB request also failed. The server returned HTTP 500. The expert cache had already allocated its weight pool during model loading. Windows dedicated-memory counters are preferable to nvidia-smi on this machine.

The Meta MTP cache can retain up to 12 schedulers. LLAMA_META_MTP_CACHE_MIB is an opt-in growth target. Read the allocated device buffer sizes on a miss and reuse the LRU slot when another slot of the largest observed size would exceed the target. This does not evict existing slots when they grow. Unset or 0 retains the original policy.

Run 081413 used 3072 MiB and --qwen4-reclaim-prefill --qwen4-reclaim-mtp. MTP grew to nine slots on the warmup and four on the large prompt (619-623 MiB observed per scheduler). All 8192 generated IDs streamed, no truncation. All three labels appeared in order. Prefill 2261.03 tok/s, decode 112.06 tok/s, system CPU 32.8% / 14.2%, draft acceptance 6532/11606. Peak sampled dedicated memory 19363 / 18207 MiB across the run, sampled every three seconds. Forced generation with ignore_eos repeated the phrase "End of implementation" 24 times. This is a capacity stress test. Throughput includes the repeated tail.

On the updated expert build, 081249 combined the predictor and history at 192 with a 1704-token coding prompt, a short math prompt and the same coding prompt again. Both 256-token coding outputs matched the baseline IDs and accepted 178/534 drafts. These short requests test reset behavior only.

Run 081828 isolated the growth target with the same 314553-token prompt and without either reclamation option. It grew to four slots and passed the earlier failure point. All 512 requested output IDs matched the prefix of 081413. Peak dedicated memory reached 22114 / 20849 MiB. Prefill 2589.03 tok/s, decode 73.55 tok/s, CPU 20.0% / 12.0%, acceptance 356/1079. Use both reclamation options for extra headroom. The short test does not measure steady state over 8192 tokens. The final build passed 470/470 scheduler tests, argument parsing and three offline replay tests.

### Fused predictor feedback

The 256-expert top-k kernel on CUDA0 can publish the eight selected IDs for each verifier row directly to mapped memory. The first eight lanes retain one ID each during selection and publish a contiguous row. Only the physical first pass contributes. A complete eight-row verifier no longer needs 40 separate route collection kernels. The two hidden taps, bulk prompt histograms, standalone argsort fallback, optional route trace, CPU predictor and eviction policy are unchanged.

A temporary SM86 test captured 40 softmax top-k calls per CUDA graph with mapped feedback and replayed each graph 500 times per sample, alternating order. The no-bias medians for separate / fused in microseconds per graph were 252.48 / 198.58 (1 row), 257.56 / 204.12 (4 rows), and 279.06 / 226.17 (8 rows). It checked the published IDs against device selections for every layer and compared IDs and weights across variants for rows 1 through 8, both with and without bias. Synthetic inputs included tied logits. At 1564 verifier rounds, 53 us per round would save about 83 ms if fully exposed in a 61-second decode. The isolated result does not measure the critical path of tensor-parallel inference.

Full server A/B, two RTX 3090s, 160 setting (192 actual slots), shared branch, learned predictor, statistics, 256K Q4_0/Q8_0, loop 2 with tail 2048, seven DFlash2 proposals, 1704 / 256 warmup then 122083 / 8192 forced greedy generation. Exclude the interrupted 125500 launch because the harness selected a different prefill mode. The second pair includes only a compiler warning annotation on the route variable.

| Run | Feedback | Prefill tok/s | Decode tok/s | System CPU prefill / decode |
| --- | --- | ---: | ---: | --- |
| 125735 | Fused | 2965.88 | 125.92 | 42.7% / 41.7% |
| 130002 | Separate | 3026.13 | 132.13 | 27.8% / 32.8% |
| 130301 | Separate | 3045.86 | 134.67 | 20.7% / 31.8% |
| 130517 | Fused | 3023.50 | 131.80 | 27.0% / 41.7% |

All four long runs matched token IDs, accepted route hash 309aa0996b52d3ab, 458 forecasts, 6628/10937 drafts accepted, and 41405 fills for 41207.05 MiB small weight transfers per GPU after subtracting warmup. Both fused runs logged coverage of all 40 layers. System CPU utilization was higher in both fused runs. No full-model speedup was established. Leave GGML_CUDA_EXPERT_FUSE_FEEDBACK unset by default. Set it to 1 to experiment with the learned predictor. The 192 budget and full residency without prediction do not need this setting.

### Layer budgets and one-layer lookahead

Replayed routes-1214-091000.bin (122083 prompt tokens, 1563 verifier rounds, loop 2). tools/qwen4-experts/lookahead.py estimates next-layer transfers before reading the next router. It charges at most one predicted expert per transition, gives every successful prediction perfect overlap and does not let speculative traffic evict demand hits. Only the first layer lacks a predecessor in each round. Highest score picks the highest decayed count among absent experts. The other two probes look up the last observed successor for each previous-layer route signature and select the highest-scoring absent candidate.

| Budget | Demand fills | Highest score useful / sent | First three IDs useful / sent | First three plus equal set useful / sent |
| --- | ---: | ---: | ---: | ---: |
| 160 | 46489 | 1493 / 85965 | 1883 / 13487 | 189 / 291 |
| 192 | 12037 | 683 / 85965 | 352 / 3186 | 25 / 46 |

The most selective policy could hide only 0.41% and 0.21% of fills. The less selective policies would add substantial traffic. Keep these probes offline. No speculative decode transfers were enabled. The existing next-layer bulk prefetch now uses each layer's actual tail size.

Physical layer miss frequencies were skewed. Fit per-layer slot counts to the first 350 rounds only. The remaining 1213 rounds cost 36301.93 -> 32008.29 MiB per GPU at 160 and 8743.18 -> 7428.13 MiB at 192 in simulation. The tool estimates slot ties using expert order. Actual CUDA eviction uses slot order. For a new workload use layout.py on one uniform server log. See tools/qwen4-experts/README.md. The following are the exact tested layouts, one per budget. Use only the line matching GGML_CUDA_QWEN4_EXPERT_CACHE.

```powershell
# 160
$env:GGML_CUDA_EXPERT_LAYOUT = "224,210,216,161,185,194,160,160,166,193,160,170,180,204,224,160,166,189,224,160,160,199,222,217,160,182,219,181,164,187,201,187,167,212,199,216,220,199,207,224"
# 192
$env:GGML_CUDA_EXPERT_LAYOUT = "229,228,232,214,226,230,201,211,220,225,202,219,228,231,238,203,213,222,236,192,212,224,236,232,213,223,233,219,214,219,224,229,222,237,228,230,235,222,231,241"
```

RTX 3090 pair, equal TP, shared branch, one slot, DFlash2 n_max 7, loop 2 with tail 2048, reasoning off, 256K Q4_0/Q8_0. Learned predictor off. Warmup excluded. The live benchmark reuses the same coding prompt as the trace, so these are whole-workload results. The 160 uniform control used the previous binary. All other runs used the revised binary.

| Run | Budget | Layout | Device MiB per GPU excluding map | Prefill tok/s | Decode tok/s | System CPU prefill / decode | Fills | Small MiB | Bulk MiB |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 155950 | 160 | Uniform | 7720.25 | 2359.50 | 109.89 | 80.8% / 70.8% | 46508 | 46302.37 | 155861.01 |
| 160340 | 160 | Profiled | 7719.37 | 2524.87 | 117.33 | 79.4% / 68.0% | 40361 | 39880.18 | 158055.02 |
| 160631 | 192 | Profiled | 8959.86 | 2922.84 | 133.80 | 76.1% / 70.6% | 10409 | 10273.74 | 79614.93 |
| 160905 | 192 | Uniform | 8960.12 | 3014.47 | 139.70 | 54.8% / 54.3% | 12028 | 11972.17 | 77941.80 |

All four runs generated the same 8192 token IDs with 6628/10937 accepted drafts. Small-dispatch bytes fell by 13.9% and 14.2% at 160 and 192. The larger maximum prefetch tails cost some resident capacity. Bulk traffic rose by 1.4% and 2.1%. The decode throughput differences were +6.8% and -4.2% in single pairs. System CPU load varied substantially. Uniform placement remains the default. The existing fused predictor feedback experiment also stays opt-in because prior full runs did not establish throughput neutrality.

Two unrelated requests with reasoning enabled, 192 budget and the same fitted layout. Both hit the 4096-generation limit with normal EOS behavior. These test parity, not solution quality. The math stream contained 4046 reported IDs, and the coding stream contained 4096. Streamed IDs and text matched exactly within each pair.

| Request | Uniform / fitted tok/s | Uniform / fitted small MiB | Uniform / fitted CPU | Accepted / drafted |
| --- | --- | --- | --- | --- |
| Last digits and CRT | 134.51 / 136.16 | 4035.66 / 3520.70 | 15.7% / 17.7% | 3108 / 6905 |
| CSV to SQLite importer | 98.41 / 100.88 | 4564.95 / 3722.57 | 12.2% / 14.2% | 2735 / 9513 |

The two runs were 161131 (uniform) and 161316 (profiled). The controller moved no weights between layers at runtime. Each layer's cache capacity was fixed at model load. The fitted layout retained more requested experts in the most active layers while the existing copy stream handled bulk prefetch.

Lower load reverse order repeat at 192. Uniform run 161511 reached 3168.10 prefill and 151.61 decode tok/s at 18.5% / 14.1% CPU. Profiled run 161717 reached 3167.33 and 152.13 at 21.8% / 13.3% CPU. The 0.34% decode difference is too small to claim a speedup. Both repeated their exact earlier fill counts and byte totals. All six long runs matched streamed IDs and text. The two ranks agreed on all counters. Keep placement opt-in. This setting helps reduce on-demand transfers. It can increase bulk traffic enough to offset those savings over a whole request.

Regression check: test_meta_failed_reserve originally hit GGML_ASSERT(reg) when the expert environment was inherited. Skip the optional CUDA placement hook for a device with no backend registry. After rebuilding, 470/470 scheduler tests passed both with layout and expert cache enabled and with them unset. Argument parsing and six Python tests passed. The benchmark runs predate this null-registry guard. The CUDA devices in those runs have registries.

### 2026-12-15 - CLI options for recent environment switches

Checked git history for 2026-12-15: all six commits (`f6c2bf7ec`, `564560c9e`, `81a3690d5`, `94f077042`, `4b2ded0ed`, `7e5e5308a`) were already committed and pushed on `origin/cuda-allreduce-p2p-loop`. Added startup CLI flags in `common/arg.cpp` for the environment-only runtime controls: `--cuda-meta-shared-branch`, `--sched-pinned-growth`, `--meta-sync-host-input`, `--meta-share-split-state`, `--cuda-mmq-few-single-stage`, `--qwen4-qsa-rows`, `--meta-mtp-cache-mib`, `--cuda-qwen4-expert-cache`, `--cuda-expert-layout`, `--cuda-expert-reuse`, `--cuda-expert-prefetch`, `--cuda-expert-history`, `--cuda-expert-early`, `--cuda-expert-serial`, `--cuda-expert-hot-first`, `--cuda-expert-predictor`, `--cuda-expert-fuse-feedback`, `--moe-predictor-threads`, `--cuda-expert-stats`, and `--cuda-expert-trace` (with matching `--no-...` or empty/0 reset forms). Updated `tools/server/README.md` and `tools/qwen4-experts/README.md`. Built `llama-server` and `test-arg-parser` in `build-p2p`, verified `test-arg-parser` (all tests OK), and verified all 20 flags in `llama-server --help`.

### 2026-12-15 - Speculative and context reset fixes for non-zero reuse

Added `common_speculative_reset_state()` in `common/speculative.h` and `common/speculative.cpp` (clearing `pending_h`, deferred MTP catch-up state, eval indices, `chain_h`, `dflash2_seed`, `lilicorr_pos`, and `eagle3` boundary state) and invoked it in `tools/server/server-context.cpp` on `prompt_clear()`, `load_slot_draft()`, and request start when `n_past == 0` or a prefix is truncated without restoring a checkpoint. Updated `src/llama-context.cpp` to reset `gf_cache_meta_mtp` and clear `loop_pp_pending_tokens` when `memory->seq_pos_max(seq_id) < 0` in `decode()`, rather than relying solely on `pos[0] == 0`. Built `llama-server`, `llama-speculative`, `test-arg-parser`, and `test-backend-sched` in `build-p2p` (`test-arg-parser` and `test-backend-sched` exited 0). Left checkpointing of `ctx_mtp` and resetting `ctx_dft` `gf_cache` unapplied because they carry extra checkpoint RAM/time or per-prompt warmup cost.

### 2026-12-16 - Loop 3 hard-coding test and probabilistic sampler bottlenecks

Compared `Qwen4-35B-A3B-UD-Q4_K_XL` on 2x RTX 3090 (`-c 65536`, `--reasoning on`, DFlash2 depth 7, `-sm tensor --cuda-meta-shared-branch`, `n_predict = -1`) with `--loop 1` vs `--loop-file looped-qwen4-loop.gguf --loop 3` (`LoopCD omega 0.150`) on an online dynamic graph connectivity (`DynamicGraph`) C++20 task (`503` prompt tokens):

- Greedy (`temperature: 0`, no penalties): both `--loop 1` (`227.77 tok/s`, `53,736 / 79,051` accepted) and `--loop 3` (`143.46 tok/s`, `53,635 / 79,744` accepted) hit the `65,536` context limit (`65,033` predicted tokens) in reasoning repetition loops without closing `</think>` (`248069`).
- Sampled thinking (`temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 0.5`, `seed: 42`): `--loop 1` still hit the `65,536` limit (`65,033` predicted tokens, `107.92 tok/s`, `43,183 / 152,915` accepted, no `</think>`), whereas `--loop 3` closed `</think>` at token `39,185`, reached natural EOS at `44,572` tokens (`73.38 tok/s`, `29,700 / 104,097` accepted), compiled cleanly with MSVC `/std:c++20 /O2 /W3`, and passed all self-tests and a randomized BFS differential oracle (though `component_size()` and `findReplacement()` took linear-scan shortcuts rather than full Euler Tour Trees).

Inspection of the sampled runs revealed four bottlenecks hurting probabilistic speculative decode throughput and acceptance (`28.24%` / `28.53%`, `107.92` / `73.38 tok/s`):

1. Host sampler fallback under vocab-sharded output: `presence_penalty = 0.5` causes `llama_sampler_chain_supports_vocab_split()` (`src/llama-sampler.cpp`) and `llama_sampler_penalties_backend_init()` (`n_outputs_max_per_seq > 1`) to fail, so `set_sampler` logs `sampler chain for seq_id = 0 requires full-vocab host fallback under vocab-sharded output` and copies full `248K`-float logits to CPU per verified token.
2. Greedy draft vs sampled target by default: `--spec-draft-sampling` defaults to `greedy`, forcing exact-match rejection (`common_sampler_sample_and_accept_n`) instead of probabilistic rejection sampling (`--spec-draft-sampling probabilistic`).
3. CPU rejection overhead and disabled early DMTP state: `common_sampler_sample_and_accept_n_rejection()` (`common/sampling.cpp`) linearly scans `q` inside the `cur_p` loop (`O(|cur_p| * |q|)`), and `tools/server/server-context.cpp` disables `LLAMA_DMTP_DEVICE_STATE_EARLY` whenever `use_spec_rejection()` (`temp > 0`) is true.
4. Draft/target filter mismatch: `spec_retune()` and `DFlash2::walk_lattice()` (`common/speculative.cpp`) only forward `temp` and `seed` (ignoring `top_p` and `min_p`), allowing draft draws outside the target nucleus that are guaranteed to reject.

Implemented fixes:

- `src/llama-sampler.h`, `src/llama-sampler.cpp`, `src/llama-graph.cpp`: added vocab-sharded (`meta_split0_penalties_ids_*` / `meta_split0_penalties_cnt_*`) and multi-output speculative verification support for `llama_sampler_penalties` (`n_outputs_max_per_seq > 1`), passing the sequence's output tokens from `llm_graph_input_sampling::set_input()` so row `r > 0` advances the penalty window assuming prior drafts accepted, using `ggml_scale(logits_rows, 1.0f)` before `ggml_set_rows` to avoid mutating shared/inactive `logits_t` rows, and batching `penalties` across rows inside `llama_sampler_chain_gather_batch()`. Added `test_multi_output_penalties` in `tests/test-backend-sampler.cpp`.
- `common/sampling.cpp`: replaced the nested `prob_of()` scan in `common_sampler_sample_and_accept_n_rejection()` with an open-addressed hash table (`O(|cur_p| + |q|)`) and combined the masked `p_x` / `p_sum` pass.
- `common/speculative.h`, `common/speculative.cpp`, `tools/server/server-context.cpp`: forwarded target `top_p` and `min_p` into `spec_retune()` and `DFlash2::walk_lattice()` so probabilistic draft `q` applies matching nucleus/min-p filtering, and re-enabled `LLAMA_DMTP_DEVICE_STATE_EARLY` when `use_spec_rejection()` is true.

Verification (`build-p2p`): `test-arg-parser.exe` (all tests OK) and `test-backend-sampler.exe` on `Qwen3.8-27B-UD-Q8_K_XL.gguf` (all 22 tests passed including `test_penalties` and `test_multi_output_penalties`, `max_diff=0.000000`) exited 0. On `Qwen4-35B-A3B-UD-Q4_K_XL` (`DynamicGraph`, `4,096` predicted tokens, `temp=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.5`, `seed=42`, `-sm tensor`, DFlash2 depth 7), host-sampler fallback warnings dropped to 0, early DMTP device state queued cleanly, and `--spec-draft-sampling probabilistic --spec-draft-p-min 0` improved throughput and acceptance from `106.85 tok/s` (`22.44%`) to `117.63 tok/s` (`25.69%`, `+10.1%`) on `--loop 1` and from `69.48 tok/s` (`23.61%`) to `80.31 tok/s` (`29.60%`, `+15.6%`) on `--loop 3` (`69.54 tok/s`, `24.20%` on a `--no-backend-sampling --no-dmtp-device-state-early` control).

Follow-up wave (draft penalty + `top_k` alignment, skip unused `common_sampler_clone`):

- `common/speculative.h`, `common/speculative.cpp`, `tools/server/server-context.cpp`: forwarded target `top_k`, `penalty_last_n`, `penalty_repeat`, `penalty_freq`, and `penalty_present` into `common_speculative_draft_params`, added a reusable flat open-addressed `spec_penalty_window` and shared `spec_sample_candidates()` helper for `DFlash2::walk_lattice()` and penalty-enabled `MTP::draft()` (with `mtp_seed` reset in `MTP::begin()` / `reset_state()`), shrank `sorted_idx` to `dp.top_k` before sorting, and kept Stage-1 MTP capped at `top_k <= 10` (`spec_retune()` + `llama_sampler_init_top_k(10)`) because expanding MTP `top_k` to `20`/`64` dropped `--loop 3` `presence_penalty=0.0` acceptance from `32.45%` (`2,843 / 8,760`) to `29.87%` (`2,770 / 9,273`).
- `tools/server/server-context.cpp`: moved `use_ckpt_tgt` before `common_sampler_clone(slot.smpl.get())` so per-verify sampler cloning is skipped whenever recurrent/RS snapshots avoid checkpoint restore (`use_ckpt_tgt == false`, e.g., Qwen4 with `n_draft <= llama_n_rs_seq`).
- Follow-up verification (`4,096` tokens, `seed=42`, same server setup): on `--loop 3` (`presence_penalty=0.5`), probabilistic drafting improved further from `80.31 tok/s` (`29.60%`, `52.54s`) to `87.04 tok/s` (`2,789 / 9,141` = `30.51%`, `48.53s`), greedy draft rose from `69.48` to `76.04 tok/s` (`60.73s -> 55.23s`, same `23.61%` acceptance), and `--loop 3` (`presence_penalty=0.0`) rose from `86.48` (`48.83s`) to `91.58 tok/s` (`46.27s`, identical `2,843 / 8,760` = `32.45%`), with zero raw-vocab MTP fallbacks. On `--loop 1` (`presence_penalty=0.5`, `seed=42`), the single 4,096-token run measured `113.43 tok/s` (`2,529 / 10,943` = `23.11%`); across 3 seeds (`42, 43, 44` at `2,048` tokens, `presence_penalty=0.5`), acceptance ranged from `21.00%` to `26.72%` on `--loop 1` (`104.85`-`113.61 tok/s`) and `24.86%` to `30.46%` on `--loop 3` (`70.25`-`87.16 tok/s`) from stochastic divergence after early rejections. With `top_k > 0`, host rejection overhead is already small (`35.7 ms/round` prob vs `34.8 ms/round` greedy on `--loop 3`); GPU-side `top_p`/rejection would mainly benefit `top_k = 0` under `-sm tensor` (measured at `61.18 tok/s`, `23.98%` on `086130148`).
- Tested and kept opt-in (`build-p2p`): (1) applying `top_p`/`min_p` at `T = 1.0` before `dp.temp` in `spec_sample_candidates()` plus backend `top_k(32)` on Stage-1 MTP was reverted because it hurt `--loop 3` acceptance (`32.45% -> 28.39%`, `76.56 tok/s` at `pp=0.0`; `30.51% -> 25.88%`, `71.40 tok/s` at `pp=0.5`) since DFlash2's 16-candidate logits are flatter than the target and retained tail noise before `0.6` temperature scaling; (2) tapping `DFlash2` `dflash.target_layers = [1, 11, 21, 31, 40]` inside `[loop.start=12, loop.end=28)` on final pass (`p = 2`) instead of pass `0` with base-trained DFlash2 weights dropped `--loop 3` acceptance across all modes: greedy target (`30.88%`, `84.09 tok/s` -> `26.67%`, `80.19 tok/s`), prob `pp=0.0` (`32.45%`, `87.60 tok/s` -> `25.18%`, `74.10 tok/s`), and prob `pp=0.5` (`30.51%`, `83.93 tok/s` -> `22.59%`, `67.81 tok/s`). Kept `LLAMA_QWEN4_LOOP_FINAL_TAPS=1` opt-in (default off, pass `0` preserved) in `src/models/qwen4exp.cpp` to support loop-tap teacher capture and fine-tuned draft testing. Verified `test-arg-parser.exe`, `test-backend-sched.exe`, and `test-backend-sampler.exe` (`Qwen3.8-27B-UD-Q8_K_XL.gguf`) all exited 0, and extracted `106,058` tokens (`81` `--loop 3` docs) into `d:\DeepThought\Projects\HybridModel\teacher-cache-loop-dflash2-pilot` at `479.0 tok/s`.

### 2026-12-17 - Graded `--loop 1` vs `--loop 3` evaluation and Qwen4 sampling findings (`--reasoning-loop-break`)

Evaluated `Qwen4-35B-A3B-UD-Q4_K_XL` (`-c 81920`, `-np 2`, `-fa 1 -sm tensor -ctk q4_0 -ctv q8_0 --reasoning on --reasoning-loop-break`, `DFlash2` probabilistic depth 7, `seed=42`, `max_tokens=38000`) on a 30-problem graded suite (15 `2024 AIME I` integer problems + 15 `livecodebench/code_generation_lite` `test5` stdin Python tasks: 7 medium, 8 hard) with `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repeat_penalty=1.0`:

- `--loop 1` (`Qwen4-35B-A3B-DFlash-b8-Q8_0.gguf`): `17 / 30` (`56.7%`) total - math `12 / 15` (`80.0%`), code_medium `3 / 7` (`42.9%`), code_hard `2 / 8` (`25.0%`), avg think `10,378` tok, `85.4 tok/s`, `41.5%` draft acc, `2` loop breaks, `2,179.7s` total wall.
- `--loop 3` (`--loop-file looped-qwen4-loop.gguf --loop 3 --qwen4-loop-final-taps`, `Qwen4-35B-A3B-DFlash-b8-loop3-v2-Q8_0.gguf`): `20 / 30` (`66.7%`) total - math `13 / 15` (`86.7%`), code_medium `5 / 7` (`71.4%`), code_hard `2 / 8` (`25.0%`), avg think `12,329` tok, `58.3 tok/s`, `46.5%` draft acc, `5` loop breaks, `3,715.4s` total wall.
- Qualitatively on the 6 failing `code_hard` tasks (`arc184_c/d/e`, `abc374_f/g`, `abc375_f`), neither mode held a clear code-quality edge: both timed out inside `<think>` on `arc184_c` and `abc374_g` and failed on implementation slips or wrong DP formulas on the rest (e.g., `abc375_f`: `--loop 1` queried the final rebuilt matrix instead of intermediate steps; `--loop 3` hit an in-place NumPy broadcast error and omitted input offset advances).

Checked the official `unsloth/Qwen4-35B-A3B-GGUF` Thinking preset (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`; README notes `presence_penalty` in `0..2` can reduce endless repetition at the risk of language mixing or a slight quality drop) against penalty variants under `--loop 3` with `--reasoning-loop-break` turned off:

- Induction replay (`4,096` tok on 2-cycle and 1-cycle `LinkCutTree` loop prompts): `T0.6_pp0.0` locked at `1cyc` (`hr12_max=1.000`, `copy16=3,927`) and `T1.0_pp0.0` locked at `2cyc` (`hr12_max=1.000`, `copy16=4,049`). Raising penalties to `T1.0_pp1.5` (`copy16=1,878` / `10`, `hr12_max=0.068` / `0.065`) or `T1.0_pp0.0_rp1.05` (`copy16=1,410` / `45`, `hr12_max=0.032` / `0.080`) broke verbatim cycle locking without language mixing, while lowering `DFlash2` draft acceptance to `32.5%-47.6%`.
- Live from-scratch runs (`32,768` max tok, `-np 2`) on the 4 tasks that thrashed/stalled under `T0.6_pp0.0` (`2024-I-8`, `2024-I-12`, `arc184_d`, `abc374_f`):
  - `T1.0_pp0.0` (official Thinking preset) solved `2024-I-8` cleanly (`197`) in `2,805` think tokens (`39.5%` acc, `73.0s`) and had the clearest trajectory on `2024-I-12` (`16 x 24 = 384` intersection structure), while `arc184_d` and `abc374_f` still entered non-verbatim `backtrack-thrash` (`maxHmm16=147/149`, `open16=101/93`).
  - `T1.0_pp1.5` and `T1.0_pp0.0_rp1.05` also solved `2024-I-8` (`197`) with equally clean final writeups, but bloated `<think>` by `6.2x-8.5x` (`17,494` and `23,971` think tokens), dropped `DFlash2` acceptance (`27.5%-41.9%`), failed to resolve `2024-I-12` / `arc184_d` / `abc374_f` (all still burned the `32.4k-32.8k` token limit), and added no final answer-quality advantage.
- Recommendation for Qwen4 Thinking runs: use the official `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repeat_penalty=1.0` preset paired with `--reasoning-loop-break` rather than `temperature=0.6` or high `presence_penalty` / `repeat_penalty`.
