# SoloKV for Qwen4exp

SoloKV uses a trained sidecar to share one packed attention KV cache across the full-attention layers. Recurrent state and the sparse attention indexer retain their own caches. The base model must match the sidecar training checkpoint.

Convert the trained weights with `python tools/solokv/convert_solokv_to_gguf.py --help`. Load the resulting GGUF with `--solokv-file PATH -np 1` in llama-server. SoloKV requires unscaled RoPE and a single sequence. Context shifting and repeated model loops are unsupported. The sidecar selects its own cache formats through the exported quantization IDs.

Run `ctest --test-dir BUILD -R "^test-solokv$" --output-on-failure`. The test checks the CPU reference, Meta graph splitting, and the available CUDA and Vulkan devices. A synthetic sidecar can test graph construction and finite logits. Use a trained sidecar for quality or throughput comparisons.
