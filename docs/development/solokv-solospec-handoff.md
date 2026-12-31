# SoloKV and SoloSpec Implementation Handoff

## Branch and Commit State

- Base: `origin/development` (`54f0ef9`, includes merged SoloKV `0eef0e0` and `f4a6a9d` plus subsequent Qwen4/SoloKV/top-k updates)
- Branch `solospec` (rebased onto `origin/development` at `54f0ef9`):
  - `a2bc85a` - SoloSpec Phase 1: two-pass LoRA self-speculation MVP (`draft-solospec`)
  - `90ed1e6` - SoloKV + SoloSpec joint optimizations #1-#4 (bidirectional `curr_mask`, draft write skip, `loras_reserved` toggle fix, Vulkan block-decode `solokv_score`/`solokv_pv`; CUDA `solokv.cu` kept `origin/development` version)
  - `01aaa3f` - SoloSpec Phase 2: verifier prediction carry, GGUF adapter metadata auto-detection, and PEFT converter updates
  - `e66abac` - Initial SoloKV and SoloSpec handoff notes
  - `0cc5c2a` - CUDA PDL launch and `ggml_cuda_pdl_sync` / `ggml_cuda_pdl_lc` on all SoloKV kernels (`solokv.cu`) and `dsv4_hc_pre_q8` (`dsv4-hc.cu`)
  - `068a6a4` - Explicit-rounding FMA (`__fmul_rn`/`__fmaf_rn`) in `gated_delta_net.cu` replay and recurrence loops
  - `ec1c205` - Single-CTA deterministic radix top-k (`top_k_radix_single_cta`, opt-out via `GGML_CUDA_TOP_K_NO_SINGLE_CTA=1`) and PDL in `top-k.cu`

## What Was Implemented

### SoloKV
- Sidecar converter (`tools/solokv/convert_solokv_to_gguf.py`) and shard loading via `--solokv-file` (`LLAMA_ARG_SOLOKV_FILE`).
- Single-tensor packed `GGML_TYPE_I8` KV cache storage supporting `fp16` (`qid=0`), `fp8_e4m3` (`qid=1`), and `int4_g64` (`qid=2`) via `ggml_solokv_get_layout` with 16-byte aligned rows and section offsets.
- Fused ops `GGML_OP_SOLOKV_PACK`, `GGML_OP_SOLOKV_SCORE`, and `GGML_OP_SOLOKV_PV` across:
  - `ggml/src/ggml.c`, `ggml/include/ggml.h`, `ggml/src/ggml-backend-meta.cpp` (tensor split)
  - CPU: `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/ops.cpp`
  - CUDA: `ggml/src/ggml-cuda/solokv.cu`, `ggml/src/ggml-cuda/solokv.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu` (uses `origin/development`'s F16 rotary cache, prepacked F16 score queries, Tensor Core INT4 score/PV, and split-K grouped PV, now launched via `ggml_cuda_kernel_launch` with PDL enabled)
  - Vulkan: `ggml/src/ggml-vulkan/vulkan-shaders/solokv_{pack,score,pv}.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h`, `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp`
- Block-decode kernel optimizations in Vulkan:
  - `solokv_score`: `tok_tile = 8` for dense and `1` for sparse (`sel_cells`), sharing each decoded `C_abs[cell]` load across up to `MAX_CHUNK = 16` `(tok, rep)` query vectors.
  - `solokv_pv`: dispatches `grid.y = n_tokens` and chunks `HEAD_CHUNK = 8` rep heads per `C_abs[cell]` decode (skipping cells where all chunk weights are `0.0`).
- Joint SoloKV + SoloSpec graph integration in `src/llama-kv-cache.{h,cpp}` and `src/models/qwen4exp.cpp`:
  - `set_input_solokv(..., bool causal_attn)` writes `curr_mask = 0.0f` for bidirectional draft passes (`!causal_attn`) while preserving `origin/development` tree mask checks.
  - `llm_graph_input_solokv` tracks `causal_attn` and checks it in `can_reuse`.
  - `solokv_write = use_solokv && cparams.causal_attn` skips the 10-layer `ek_rope`/`ek_nope`/`ev` encode GEMMs and `ggml_solokv_pack` commit during bidirectional draft passes.

### CUDA Ports (inspired by chi2liu/gguflash)
- PDL discipline (`ggml/src/ggml-cuda/solokv.cu`, `ggml/src/ggml-cuda/dsv4-hc.cu`): switched all SoloKV kernel launches to `ggml_cuda_kernel_launch` and added `ggml_cuda_pdl_lc()` / `ggml_cuda_pdl_sync()` to all 8 SoloKV kernels and `dsv4_hc_pre_q8`.
- Explicit-FMA determinism (`ggml/src/ggml-cuda/gated_delta_net.cu`): added `gdn_mul` (`__fmul_rn`) and `gdn_fma` (`__fmaf_rn`) across both `replay` and main `!KDA`/`KDA` recurrence loops so `ptxas` cannot contract them differently.
- Single-CTA deterministic radix top-k (`ggml/src/ggml-cuda/top-k.cu`): added `top_k_radix_single_cta` (4-pass 8-bit radix + single-pass warp-ballot ascending gather with no global scratch, active for `ncols <= 16384`, opt-out via `GGML_CUDA_TOP_K_NO_SINGLE_CTA=1`) and enabled PDL across all radix top-k kernels.

### SoloSpec
- `draft-solospec` speculative decoding type running on `ctx_tgt` (no `--model-draft` required; `manages_draft_kv() == true`, rollback budget accounted in `need_n_rs_seq()`).
- Two-pass loop in `common/speculative.cpp`:
  - Draft pass: enables LoRA adapter and sets `causal_attn = false`, runs `llama_process` on `[id_last, slot_1..slot_n]`, reads draft argmax with mask token suppressed, rolls back tentative state via `llama_memory_seq_rm`, and restores `causal_attn` and LoRA-off state.
  - Verify pass: runs causally with LoRA disabled on `ctx_tgt`.
- `loras_reserved` / `loras_reserved_max` tracking in `src/llama-context.{h,cpp}` so toggling an already-reserved LoRA adapter on/off no longer forces `sched_need_reserve = true` and device `synchronize()`.
- `solokv_lora` graph cache in `src/llama-context.cpp`: when SoloKV and LoRA are both present (`!loras_reserved.empty() || !loras->empty()`), allows `ubatch.n_tokens <= 32` (vs `8` without LoRA) and reserves `max_cache_slots = 2` (vs `1`).
- Hard-token verifier prediction carry:
  - `common_speculative_record_verify_logits` (`common/speculative.{h,cpp}`), called right before `common_speculative_accept` in `tools/server/server-context.cpp` and `examples/speculative-simple/speculative-simple.cpp`.
  - Captures masked-suppressed argmax verifier tokens for rejected rows `j = n_accepted + 1 .. n_batch - 2` (matching `NVlabs/SoloSpec` `arms.py` slot indexing) and seeds the next draft block's slots `1..` when `carry_pos0 == dp.pos0`.
  - Cleared on consumption, `begin`, `reset_state`, and `accept(is_other=true)`.
- Optional adapter GGUF metadata auto-detection via `llama_adapter_meta_val_str`:
  - `adapter.solospec.mask_token`
  - `adapter.solospec.block_size` (clamps `n_max <= block_size - 1`)
  - `adapter.solospec.shifted_logits`
  - `adapter.solospec.carry`
  - Explicit CLI flags override adapter metadata.
- `convert_lora_to_gguf.py` updates:
  - Named PEFT adapter parsing (`--adapter-name`) for `.lora_[AB].<name>.weight` and `.lora_embedding_[AB].<name>`.
  - `use_rslora`, `alpha_pattern`, and `rank_pattern` scaling support.
  - SoloSpec metadata loading from optional `solospec_config.json` / `manifest.json` (or `adapter_config.json["solospec"]`) plus CLI overrides (`--solospec-mask-token`, `--solospec-block-size`, `--solospec-aligned-logits`, `--solospec-carry`).

## Usage and Conversion Commands

### Convert SoloKV sidecar
```sh
python3 tools/solokv/convert_solokv_to_gguf.py solokv_pack.safetensors \
    -o solokv-sidecar.gguf \
    --n-layer 40 \
    --full-attn-interval 4 \
    --outtype f16
```

### Convert SoloSpec PEFT LoRA adapter
```sh
python3 convert_lora_to_gguf.py path/to/peft_adapter \
    --base path/to/base_model_config \
    --outfile solospec-lora.gguf \
    --outtype f16 \
    --adapter-name default \
    --solospec-mask-token <MASK_ID> \
    --solospec-block-size 32 \
    --solospec-carry
```

### Runtime flags
- SoloKV: `--solokv-file solokv-sidecar.gguf`
- SoloSpec:
  - `--solospec-lora solospec-lora.gguf` (auto-adds `draft-solospec` to `--spec-type`)
  - `--solospec-lora-scale <SCALE>` (default: `1.0`)
  - `--solospec-mask-token <ID>` (default: auto-resolve from adapter metadata, else vocab mask/pad/eos)
  - `--solospec-aligned-logits` (read `logits[i+1]` instead of shifted `logits[i]`)
  - `--solospec-carry` / `--no-solospec-carry` (default: enabled unless disabled by adapter metadata)
  - `--spec-type draft-solospec --draft-max <N>`

## Verification Status

### Verified on CPU-only Linux VM
- `ninja -C build llama-cli llama-server llama-perplexity llama-speculative-simple test-solokv test-solospec` (exit 0, no new warnings)
- `./build/bin/test-solokv`: 29/29 PASS (includes `n_tokens = 12` dense/sparse multi-tile cases and 2-device meta-backend `max_abs_diff = 0.000000e+00, kv_exact = 1`)
- `./build/bin/test-solospec`: 5/5 PASS (type registration, params/rollback budget, mask suppression/logit indexing, prediction carry shift, output limits)
- `ctest --test-dir build -R "test-solokv|test-solospec" --output-on-failure`: 2/2 PASS
- `python3 -m py_compile convert_lora_to_gguf.py` plus AST-isolated unit checks for `parse_lora_tensor_name`, `_match_peft_pattern`, and `compute_lora_b_scale`
- `./build/bin/llama-cli --help` confirms all SoloSpec flags and `draft-solospec`

### Not Yet Verified (requires GPU and Python ML packages)
1. CUDA build (`-DGGML_CUDA=ON`):
   - Compile `ggml/src/ggml-cuda/solokv.cu`, `dsv4-hc.cu`, `gated_delta_net.cu`, and `top-k.cu`.
   - Run `test-solokv` and `test-solospec` (with default PDL and with `GGML_CUDA_PDL=0`).
   - Run `test-backend-ops -o TOP_K` (both default single-CTA path and `GGML_CUDA_TOP_K_NO_SINGLE_CTA=1`).
   - Run `test-backend-ops -o GATED_DELTA_NET` (verify replay vs recurrence parity).
   - Test live multi-GPU `-sm tensor` inference.
2. Vulkan build (`-DGGML_VULKAN=ON`): compile `solokv_{pack,score,pv}.comp` with `glslc`, run `test-solokv`, and test live single-GPU RTX 3090 inference.
3. End-to-end converter runs for `tools/solokv/convert_solokv_to_gguf.py` and `convert_lora_to_gguf.py` with `numpy`/`torch`/`safetensors` and real checkpoints.
4. Live greedy AR vs two-pass SoloSpec token-ID equivalence check (`--temp 0`) on a real target model + SoloSpec LoRA adapter, plus combined SoloKV + SoloSpec run.

## Known Limitations and Watch-Items

- `ggml/src/ggml-vulkan/vulkan-shaders/solokv_score.comp` uses fixed shared-memory arrays `c_rope[512]`, `k_pre[256]`, and `k_rot[256]`. Bump or add assertions if testing a model with `r_dim > 512` or `d_rot > 256`.
- Vulkan `ggml_vk_tensor_subbuffer` requires 16-byte aligned offsets for SoloKV rows and sections (enforced by `ggml_solokv_get_layout` and asserted in `test-solokv`).
- Prediction carry currently feeds hard argmax token IDs into draft slots `1..` (matching `common_batch` token-ID inputs) instead of soft top-k expected embeddings (`sum_k p_k E[id_k]`).
- Recurrent/hybrid targets with `n_draft > llama_n_rs_seq(ctx_tgt)` fall back to checkpoints; `need_n_rs_seq()` already budgets `draft.n_max` for `draft-solospec`.
- If a LoRA adapter is freed and a new adapter is allocated at the exact same heap address without triggering `sched_reserve()`, `loras_reserved` could treat the pointer as already reserved.

## Next Steps

1. Run the GPU validation checklist on CUDA (`-sm tensor`) and Vulkan (single GPU RTX 3090), fixing any compiler, shader, or runtime issues.
2. Skip tentative QSA indexer cache writes (`mem_idx`) on `!cparams.causal_attn` draft passes in `src/models/qwen4exp.cpp` (same pattern as `solokv_write`).
3. SoloSpec Phase 3 (choose based on measured acceptance/speedup on real adapters):
   - Probabilistic rejection sampling for `T > 0` (populate `dp.result_q` during the draft pass to reuse `common_sampler_sample_and_accept_n_rejection`).
   - Soft top-k prediction carry embeddings (`sum_k p_k E[id_k]`).
   - LiteTree head loader and tree verification wired into `common_speculative_tree` / `llama_commit_verify_tree`.
