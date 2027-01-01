# Work order for CUDA MoE router fusion

## Goal

Build the shared routed-expert map in the existing CUDA top-k router launch. Remove the standalone map-build node from the eight-row DMTP verifier on the two RTX 3090s. Preserve router outputs, activation quantization, and verifier numerics.

The routing-map prototypes, skipped-row hash fix, and experimental router fusion landed on development in 66fec8e02. See the [routing work order](WORK_ORDER_CUDA_MOE_ROUTING.md#device-routing-map-experiment) for the original controls and raw artifacts.

## Baseline

These measurements come from matched eight-row graphs with eight selected experts per row. Each GPU runs 40 four-tile gate/up packs and 40 one-tile down packs per verifier replay.

| Measurement | Existing counter | Shared map with standalone builder |
|---|---:|---:|
| Four-tile pack, median | 4.51 us | 2.62 us |
| One-tile pack, median | 3.42 us | 3.30 us |
| Map builds per GPU per replay | 0 | 40 at 3.49 us median |
| Router end to first routed matmul start, median across layers | 4.8-4.9 us | 6.4-6.6 us |
| Two-GPU verifier replay, median for the first steady graph | 18.04 ms | 18.23 ms |

The pack kernels together save about 2 us per layer before map construction. The router can absorb roughly that much extra kernel work before losing the saving. Measure the full interval to the first routed matmul to account for graph scheduling.

## Implementation

1. **Fuse map production into the router.** Add an opt-in variant of [topk_moe_cuda](ggml/src/ggml-cuda/topk-moe.cu) for SM86, 256 experts, eight rows, and eight selected experts per row. The current router uses one block of eight warps and already has a compact route-ID emission path. Publish the selected IDs to shared memory and use the block to populate the existing pair descriptors and token/slot map. Preserve the original IDs and weights, expert ordering, stable token-major and slot order, pair occupancy, and zero counts for unused pairs. Restrict the first prototype to exactly eight rows so every warp reaches the block barriers.
2. **Connect both projections to the same map.** Reuse the prototype's map-driven packer in [quantize.cu](ggml/src/ggml-cuda/quantize.cu) and [mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu). Require the same graph ID tensor, route order, and expert count within the same ordered stream region. Build the map on each graph replay before either consumer. Use separate scratch per CUDA backend context. Keep the existing counter for unsupported shapes and for remapped IDs, partial hot/cold dispatches, or concurrent-stream regions. Preserve the hash fallback's null destination guard.
3. **Make producer lifetime explicit.** The fused router also writes the ID tensor. Publish the map key after that write's invalidation or tie it explicitly to the producer. A later overlapping write must invalidate the map. Check capture boundaries, graph replay with changing IDs, and any graph split between the router and its consumers. Confirm that the standalone builder is absent when this path is active and that both projections consume the router-produced map on both GPUs.
4. **Measure the producer cost.** Check top-k duration, registers per thread, and spills. Keep the standalone shared-map arm available for comparison. If the fused variant adds too much latency, try emitting the reverse token/slot mapping from the existing wide counter pack. It already computes the pair index and slot while writing the pair descriptors. The down projection can consume that metadata on the same stream without a separate builder. Measure this smaller option separately.

## Validation

- Use one build for the counter, standalone shared map, and router-fused map. Set GGML_CUDA_MOE_GROUPED_MIN=4, GGML_CUDA_MOE_GROUPED_GLU_MIN=4, and GGML_CUDA_EXPERT_PACK=0. Hold the sampler, AllReduce, SoloKV, and expert-cache settings fixed.
- Compare router IDs and weights, pair descriptors, and both projection outputs on both GPUs. Cover changing IDs on graph replay, duplicate selections across tokens, repeated routes within one expert, and the transition between width eight and smaller fallback widths. Use fixed router logits to check the producer, and the local route-map-paired.cpp probe to check consumers with noncontiguous IDs and skipped routes.
- Capture the short workload with Nsight Systems CUDA graph node tracing. Match on verifier width and KV/attention shape, and record sample counts. Report median and p95 for top-k time, router end to first routed matmul start, whole two-GPU verifier replay, and verifier start-to-start. Include per-GPU map build count and summed routing and packing kernel time per replay. Use route-map-step-timing.py as a starting point. Match graph signatures rather than relying on graph IDs to remain stable.
- Run the long workload unprofiled in alternating order. Record CPU utilization, generated text, draft counts and acceptance, prompt and decode rates, and graph rebuilds. Use fixed-shape verifier time as the primary performance result. Confirm output parity separately.

Run from D:/DeepThought/llama-p2p/solokv-author. Use distinct tags per arm and repetition, and pass --server for a separate binary.

~~~powershell
python -u bench-dmtp.py extreme --dmtp --blocks 600 --ctx 32768 --ub 1024 --tokens 512 --modes code --tag moe-router-fusion-short
python -u bench-dmtp.py extreme --dmtp --blocks 4600 --ctx 147456 --ub 1024 --tokens 1024 --modes code --tag moe-router-fusion-long
~~~

Return the patch, exact switches, trace and benchmark paths, and matched timing results. Keep the path opt-in unless repeated captures show lower median verifier time with comparable p95 and the long workload preserves parity.

## Consumer gate handoff

Mode 3 emits the route map only when it sees a compatible grouped expert projection or a standalone few-row down projection using the same ID tensor in the current graph segment. The lookahead stops at a new router or an intervening write that overlaps the IDs, and it excludes cached expert weights that remap IDs. The existing counter remains the default with the option unset or set to 0. Mode 3 remains opt-in through `GGML_CUDA_MOE_ROUTE_MAP=3`.

Built llama-server and test-backend-ops with CUDA for SM86. The fixed-logit probe matched all 48 cases across modes 0 and 3 on the two RTX 3090s. All four matched DMTP captures produced identical text and accepted 397 of 798 drafts. Both positive mode 3 captures recorded 3,985 fused router launches per GPU, with one map-driven gate/up pack and one map-driven down pack per launch. The mode 3 negative control set both grouped thresholds to 0 and recorded zero fused router launches on either GPU.

### Matched verifier replay

Used 16,608 prompt tokens and 512 generated tokens, SoloKV Extreme, tensor split, eight verifier rows, and eight selected experts per row. Matched CUDA replays by width and KV/attention shape. The earlier bucket contributed 62 replays per capture, and the later bucket contributed 35. The capture order was 0, 3, 3, 0.

| Pair | KV bucket | Counter median / p95 (ms) | Gated router median / p95 (ms) |
|---|---|---:|---:|
| 1 | Earlier | 18.809 / 22.311 | 18.471 / 21.042 |
| 1 | Later | 18.912 / 22.350 | 18.055 / 20.361 |
| 2, reverse order | Earlier | 18.216 / 21.038 | 19.253 / 23.312 |
| 2, reverse order | Later | 18.773 / 22.268 | 18.612 / 23.359 |

Host CPU load was 34.7% and 24.2% in the counter runs and 30.2% and 32.0% in the fused runs. The gate preserves the intended dispatch. The median and p95 deltas vary across captures, so the counter stays the default.

The CUDA captures, JSON, parity logs, and `rf-consumer-timing.py` are under `D:/DeepThought/llama-p2p/solokv-author/rf-consumer-*`.
