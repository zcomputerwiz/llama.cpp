# SoloKV for Qwen4exp

SoloKV uses a trained sidecar to share one packed attention KV cache across the full-attention layers. Recurrent state and the sparse attention indexer retain their own caches. The base model must match the sidecar training checkpoint.

Convert the trained weights with `python tools/solokv/convert_solokv_to_gguf.py --help`. Load the resulting GGUF with `--solokv-file PATH -np 1` in llama-server. SoloKV requires unscaled RoPE and a single sequence. Context shifting and repeated model loops are unsupported. The sidecar selects its own cache formats through the exported quantization IDs.

Run `ctest --test-dir BUILD -R "^test-solokv$" --output-on-failure`. The test checks the CPU reference, Meta graph splitting, and the available CUDA and Vulkan devices. A synthetic sidecar can test graph construction and finite logits. Use a trained sidecar for quality or throughput comparisons.

For the author's Qwen4-35B-A3B weights, download a single tier from the [standalone sidecar repository](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) and convert it with `--n-layer 40`. The base GGUF may also contain a separate MTP block. The sidecar only contains the 40-layer trunk's global attention projections.

On tensor split, SoloKV caps the physical microbatch at 1024. A single-sequence target batch of up to eight tokens with all outputs can reuse a verifier graph. Its scheduler owns the compute buffers, and each graph owns its per-device tensor descriptors. Prefill uses the primary scheduler and rebuilds its graphs. Set `LLAMA_GRAPH_REUSE_DISABLE=1` to disable graph reuse. MTP has its own graph and KV cache. CUDA prefill reuses reconstructed rotary keys within each score operation when the scratch allocation is at most 32 MiB per GPU. Set `GGML_CUDA_SOLOKV_NO_ROPE_CACHE=1` to compare with per-query reconstruction.

CUDA precomputes the RoPE inverse frequencies per frequency base and rotary width. Sparse INT4 attention with eight query heads per KV head unpacks each value tile once for those heads. For batches of up to eight queries with at least 512 history entries, CUDA splits the history and sums the F32 partials. The partials use temporary compute memory and the packed cache layout stays the same.

For A/B tests, set `GGML_CUDA_SOLOKV_NO_ROPE_FREQ=1`, `GGML_CUDA_SOLOKV_NO_GROUPED_PV=1`, or `GGML_CUDA_SOLOKV_NO_SPLIT_PV=1` before launching llama-server.

On Ampere and newer NVIDIA GPUs, sparse INT4 scoring with eight query heads per KV head and 64 rotary dimensions uses Tensor Core tiles when the reconstructed rotary keys fit in the prefill cache. The tiles use F16 operands and F32 accumulation. Set `GGML_CUDA_SOLOKV_NO_TILED_SCORE=1` to use F32 scoring for these batches.

The tiled scorer stores reconstructed rotary keys in F16. The 32 MiB per-GPU cache budget covers twice as many rows at this width. Set `GGML_CUDA_SOLOKV_NO_HALF_ROPE_CACHE=1` to use F32 rotary storage for A/B tests.

Eligible prefill tiles can read queries converted to F16 once per score operation. The temporary query buffer is capped at 16 MiB per GPU. Set `GGML_CUDA_SOLOKV_NO_PACKED_SCORE_Q=1` to compare with conversion inside each tile.

CUDA batches single-column row gathers used by the history selector. Set `GGML_CUDA_NO_SCALAR_GET_ROWS=1` to use the general gather kernel for A/B tests.

On Ampere and newer NVIDIA GPUs, sparse INT4 value accumulation uses Tensor Cores for batches of at least 16 queries with at least 512 history entries. It uses F16 operands and F32 accumulation. Set `GGML_CUDA_SOLOKV_NO_TILED_PV=1` to use the grouped F32 path.

For eligible Ampere and newer CUDA verifier batches, two tokens use one rotary preparation dispatch. Wider batches use a per-device atomic lookup to share matching keys with the first token. Set `GGML_CUDA_SOLOKV_VERIFY_ROPE_LOOKUP=0` to force direct preparation or `=1` to force the lookup for A/B tests.

For smaller batches with 64 rotary dimensions, CUDA can reconstruct each rotary key dimension with eight cooperating lanes and F32 accumulation. Set `GGML_CUDA_SOLOKV_NO_PARALLEL_ROPE=1` to use the original reduction for A/B tests.
