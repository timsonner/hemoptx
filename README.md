# hemoptx

Blood in, PTX out.

hemoptx is a Blood-powered LLM inference engine for a single RTX 3060 (`sm_86`, 12 GB VRAM, Linux). It loads GGUF, emits PTX, and JIT-compiles through `libcuda.so.1`. The first baseline model is `Qwen4-35B-A3B` at `Q4_K_M`. Loaders, config dispatch, and kernels are organized around GGUF architecture metadata so other models can be added without rewriting the engine.

## Status

Phase 7 is complete: tokenization, chat templates, autoregressive decode, sampling, and OpenAI-compatible serving run through `generate`, `chat`, and `serve`.

- 39 PTX kernels on `main`.
- Host unit tests run with `blood test`.
- `blood check` and `blood lint`: 0 findings.

The engine targets a single RTX 3060 (`sm_86`, 12 GB VRAM). Routed MoE experts use an 8-expert streaming stage. Numerical logit parity of the full 40-layer output against `llama.cpp` has not been measured yet.

Serving defaults to `127.0.0.1:8081`. See `docs/SERVING.md` for `hemoptx serve` flags, endpoints, OpenCode and Hermes Agent client setup, optional Nginx or Caddy reverse-proxy configs, and graceful `SIGINT` / `SIGTERM` shutdown.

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

Non-expert weights stay resident on the GPU. Routed MoE experts are streamed from the GGUF into an 8-slot device stage, which keeps the working set within the 12 GB card.

## CLI

```text
usage: hemoptx inspect <file.gguf> | emit-ptx | probe | ref-op | gpu-check | forward <file.gguf> --tokens <id,...> [--max-ctx <N>] [--top-k <K>] [--logit-rows <R>] | generate <file.gguf> (--prompt <text> | --tokens <id,...>) [options] | chat <file.gguf> [options] | serve <file.gguf> [--host 127.0.0.1] [--port 8081] [--max-ctx 4096] [--model-id NAME] [--thinking LEVEL]
```

| Command | Purpose |
|---------|---------|
| `inspect <file.gguf>` | Print the GGUF version, tensor count, alignment, and each tensor's name, type, and byte size. Rejects unsupported quant types. |
| `emit-ptx` | Validate and print the emitted PTX module. |
| `probe` | Report the CUDA driver, then JIT-load and unload the PTX module through `libcuda.so.1`. |
| `ref-op` | Run the host CPU reference Q4_K dequant and matvec. |
| `gpu-check` | Run GPU kernel checks against the CPU reference and print `gpu-check PASS` or `gpu-check FAIL`. |
| `forward <file.gguf> --tokens <id,...>` | Run the full 40-layer forward pass and output head on comma-separated token ids and print logits summaries. |
| `generate <file.gguf>` | Tokenize a prompt or token ids, decode, and print generated text. |
| `chat <file.gguf>` | Run an interactive chat session with the GGUF chat template. |
| `serve <file.gguf>` | Serve `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` on loopback. Details: `docs/SERVING.md`. |

`forward` options:

- `--tokens <id,...>` is required.
- `--max-ctx <N>` defaults to 4096. It must be at least the token count and at most the model's context length.
- `--top-k <K>` defaults to 5. It must be between 1 and the vocab size.
- `--logit-rows <R>` defaults to 1 and selects how many of the last token rows to report. It must be between 1 and the token count.

For each reported row, `forward` prints the finite logit count, the greedy token, and the top-k token ids with logits, followed by the token count, `max_ctx`, and free VRAM before and after loading. If the weights or state do not fit in free VRAM, it refuses with a budget message and exits non-zero.

## Performance

MEASURED on an RTX 3060 12 GB with `Qwen4-35B-A3B` at `Q4_K_M`, greedy decoding. Values are approximate warm steady-state decode before and after the performance changes on 2027-01-01.

| Workload | Before, tok/s (MEASURED) | After, tok/s (MEASURED) |
| --- | --- | --- |
| Short request | 27 | 44 |
| Long run | 13.7 | 21.7 |

See [docs/PERF.md](docs/PERF.md) for the measurement method, per-change results, and known limitations.

## Roadmap

Phase 7 delivered tokenizer, chat template, decode, sampling, and serving work driven by GGUF metadata. Remaining follow-up is GPU performance work, including caching the CUDA driver API on the session, and broader model-family coverage.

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
