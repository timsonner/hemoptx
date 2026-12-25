# hemoptx

Blood in, PTX out.

hemoptx is a Blood-powered LLM inference engine for a single RTX 3060 (`sm_86`, Linux). It loads GGUF, emits PTX, and JIT-compiles through `libcuda.so.1`. The baseline target is `Qwen4-35B-A3B` at `Q4_K_M`.

## Status and progress

**15 PTX kernels on `main`:**

| Area | Kernels |
|------|---------|
| Quant / matvec (9) | `q4k_f32_matvec`, `q8_1_dequant`, `q8_1_quantize`, `q4k_q8_1_dp4a_matvec`, `q4k_q8_1_dp4a_vec4_matvec`, `bf16_f32_matvec`, `q6k_dequant_row_f32`, `q6k_f32_matvec`, `q6k_q8_1_dp4a_matvec` |
| Norms / activations / hyper-connections (5) | `rms_norm_f32`, `silu_f32`, `sigmoid_f32`, `hc_mix_f32`, `hc_combine_f32` |
| Gated DeltaNet (1) | `ssm_conv1d_f32` |

**Verified today:** CI host checks (`blood check`, `lint`, `test`, release build). Live RTX 3060 parity on synthetic inputs against CPU transcriptions of MIT `llama.cpp` (`24cb0499`), with emitted PTX/SASS review via `ptxas` and `cuobjdump` on bounded `< 256 KiB` slices.

**Still ahead:** agreement with a real `llama.cpp` binary build and byte-level parity on real GGUF weights end to end.

## What is next

- GDN L2 norm (`q` / `k`), delta-net recurrence, gated `ssm_norm`
- MoE routing and experts
- QSA attention and sparse indexer
- PLE layer and full-model logit parity

## Setup and CLI

Blood 0.0.19 and Clang 19 (host linker only): `bash scripts/dev-env/bootstrap.sh`, then `blood pkg fetch`, `blood check`, `blood lint`, `blood test`, `blood build hemoptx.main --release -o hemoptx`.

CLI: `inspect <file.gguf>`, `emit-ptx`, `probe`, `ref-op`, `gpu-check`.

First-party `pkg/gguf` is pinned from `anomalyco/blood` at `2d107f137191b2c89b36998034017627a48fbf34`. Blood opens `libcuda.so.1` at runtime with `dlopen`, `dlsym`, and `@indirect`. Tim's `QN4` note is recorded literally and is not mapped to a GGML type. MIT math sources: `docs/SOURCES.md`.

CI needs no CUDA toolkit, `nvcc`, `ptxas`, or `g++`.

## Build and review pipeline

1. Plan each kernel from MIT `llama.cpp` (`24cb0499`) and a standalone CPU reference model.
2. One concern per PR on an isolated branch; CI runs `blood pkg fetch`, `blood check`, `blood lint`, `blood test`, and release build (Clang 19 host linker only, no CUDA toolchain).
3. Green CI plus an independent risk-sized review before title-only squash merge.
4. Verify emitted PTX and SASS (`ptxas`, `cuobjdump`) and RTX 3060 driver parity on `< 256 KiB` slices via `libcuda.so.1`.