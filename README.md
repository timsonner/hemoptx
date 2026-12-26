# hemoptx

Blood in, PTX out.

hemoptx is a Blood-powered LLM inference engine for a single RTX 3060 (`sm_86`, 12 GB VRAM, Linux). It loads GGUF, emits PTX, and JIT-compiles through `libcuda.so.1`. The first baseline model is `Qwen4-35B-A3B` at `Q4_K_M`. Loaders, config dispatch, and kernels are organized around GGUF architecture metadata so other models can be added without rewriting the engine.

## Status

Phase 6 is complete: the full 40-layer `Qwen4-35B-A3B` forward pass and the hyper-connection output head run end to end through the `forward` CLI command.

- 39 PTX kernels on `main`.
- 185 host unit tests (`blood test`).
- `blood check` and `blood lint`: 0 findings.

Live verification on an RTX 3060 (`sm_86`, 12 GB VRAM) with the real `Qwen4-35B-A3B` `Q4_K_M` GGUF and the 8-expert streaming stage:

- Single token: exit 0, all 248,320 logits finite. A repeat run produced byte-identical output.
- Three-token prefill with two logit rows: exit 0, both rows fully finite.
- Out-of-range token id: clean exit 1 with `bad token id`.
- 0 B of device memory leaked across these runs.

The live run confirms the forward pass executes end to end and produces finite, deterministic logits. Numerical logit parity of the full 40-layer output against `llama.cpp` has not been measured yet.

Not implemented yet: text tokenization, chat templates, autoregressive decode, sampling, and serving.

## PTX kernels

| Area | Count | Kernels |
|------|-------|---------|
| Quant, dequant, matvec | 10 | `q4k_f32_matvec`, `q4k_q8_1_dp4a_matvec`, `q4k_q8_1_dp4a_vec4_matvec`, `q6k_dequant_row_f32`, `q6k_f32_matvec`, `q6k_q8_1_dp4a_matvec`, `q8_1_dequant`, `q8_1_quantize`, `bf16_f32_matvec`, `f32_f32_matvec` |
| Norms, activations, elementwise | 11 | `rms_norm_f32`, `rms_norm_bcast_f32`, `l2_norm_f32`, `silu_f32`, `sigmoid_f32`, `softmax_f32`, `swiglu_f32`, `scale_f32`, `add_f32`, `mul_row_f32`, `copy_strided_f32` |
| Hyper-connections | 2 | `hc_mix_f32`, `hc_combine_f32` |
| Gated DeltaNet | 3 | `ssm_conv1d_f32`, `ssm_alpha_gate_f32`, `gated_delta_net_f32` |
| PLE | 2 | `ple_gate_f32`, `ple_conv1d_bf16_f32` |
| Full attention and QSA | 7 | `imrope_f32`, `attn_gate_f32`, `gqa_attn_f32`, `lightning_indexer_f32`, `qsa_pool_mean_f32`, `qsa_select_f32`, `qsa_attn_f32` |
| MoE | 4 | `top_k_f32`, `topk_norm_f32`, `moe_weighted_sum_f32`, `shared_gate_add_f32` |

Non-expert weights stay resident on the GPU. Routed MoE experts are streamed from the GGUF into an 8-slot device stage, which keeps the working set of the 37.4 GB model within the 12 GB card.

## CLI

```text
usage: hemoptx inspect <file.gguf> | emit-ptx | probe | ref-op | gpu-check | forward <file.gguf> --tokens <id,...> [--max-ctx <N>] [--top-k <K>] [--logit-rows <R>]
```

| Command | Purpose |
|---------|---------|
| `inspect <file.gguf>` | Print the GGUF version, tensor count, alignment, and each tensor's name, type, and byte size. Rejects unsupported quant types. |
| `emit-ptx` | Validate and print the emitted PTX module. |
| `probe` | Report the CUDA driver, then JIT-load and unload the PTX module through `libcuda.so.1`. |
| `ref-op` | Run the host CPU reference Q4_K dequant and matvec. |
| `gpu-check` | Run GPU kernel checks against the CPU reference and print `gpu-check PASS` or `gpu-check FAIL`. |
| `forward <file.gguf> --tokens <id,...>` | Run the full 40-layer forward pass and output head on comma-separated token ids and print logits summaries. |

`forward` options:

- `--tokens <id,...>` is required.
- `--max-ctx <N>` defaults to 4096. It must be at least the token count and at most the model's context length.
- `--top-k <K>` defaults to 5. It must be between 1 and the vocab size.
- `--logit-rows <R>` defaults to 1 and selects how many of the last token rows to report. It must be between 1 and the token count.

For each reported row, `forward` prints the finite logit count, the greedy token, and the top-k token ids with logits, followed by the token count, `max_ctx`, and free VRAM before and after loading. If the weights or state do not fit in free VRAM, it refuses with a budget message and exits non-zero.

## Roadmap

Phase 7 is planned as model-agnostic work driven by GGUF metadata rather than one model's conventions:

- Tokenizer read from GGUF tokenizer metadata.
- General chat template rendering from the GGUF Jinja chat template, so other model families can be supported.
- Autoregressive decode and sampling.
- GPU performance work, including caching the CUDA driver API on the session.
- A lean, MIT-licensed, OpenAI-compatible serving layer.

## Setup

Blood 0.0.19 and Clang 19 (host linker only): `bash scripts/dev-env/bootstrap.sh`, then `blood pkg fetch`, `blood check`, `blood lint`, `blood test`, `blood build hemoptx.main --release -o hemoptx`.

First-party `pkg/gguf` is pinned from `anomalyco/blood` at `2d107f137191b2c89b36998034017627a48fbf34`. Blood opens `libcuda.so.1` at runtime with `dlopen`, `dlsym`, and `@indirect`. Tim's `QN4` note is recorded literally and is not mapped to a GGML type. MIT math sources: `docs/SOURCES.md`.

CI needs no CUDA toolkit, `nvcc`, `ptxas`, or `g++`.

## Build and review pipeline

1. Plan each change from MIT `llama.cpp` (`24cb0499`) reference source and standalone CPU reference models.
2. One concern per PR on an isolated branch; CI runs `blood pkg fetch`, `blood check`, `blood lint`, `blood test`, and the release build (Clang 19 host linker only, no CUDA toolchain).
3. Green CI plus an independent risk-sized review before title-only squash merge.
4. Verify emitted PTX and SASS (`ptxas`, `cuobjdump`) and live RTX 3060 results through `libcuda.so.1`.

## License

MIT. See `LICENSE`.
