# hemoptx

Blood in, PTX out.

hemoptx is a Blood-powered LLM inference engine for one RTX 3060 (`sm_86`, Linux). Blood loads a GGUF file, emits NVIDIA PTX text directly, and the CUDA driver JIT-compiles that PTX through `libcuda.so` for `cuLaunchKernel`. Milestone 1 starts with a Q4_K by F32 matvec, including the dequant and dot that op needs.

Install Blood 0.0.19 and Clang 19 with `bash scripts/dev-env/bootstrap.sh`, then run `blood pkg fetch`, `blood check`, `blood lint`, `blood test`, and `blood build hemoptx.main --release -o hemoptx`. The CLI commands are `inspect <file.gguf>`, `emit-ptx`, `probe`, `ref-op`, and `gpu-check`. `inspect` reads GGUF headers and tensor metadata without loading full tensor payloads. `probe` reports `no CUDA driver` when `libcuda.so` is absent. `gpu-check` reports `no CUDA driver` or `no CUDA device (code 100)` when no GPU is available, and otherwise checks `Q4_K` GPU matvec parity against `matvec_q4_k_f32`. `Qwen4-35B-A3B` at `Q4_K_M` is the chosen baseline model for full-model parity. CI needs no CUDA toolkit, `nvcc`, `ptxas`, or `g++`. Clang is only the Blood host linker.

PR #1 pins first-party `pkg/gguf` from `anomalyco/blood` at `2d107f137191b2c89b36998034017627a48fbf34`. Blood 0.0.19 opens `libcuda.so.1` at runtime with `dlopen` and `dlsym`, then calls driver symbols through `@indirect`. Tim's `QN4` note is recorded literally and is not mapped to a GGML type. See `docs/SOURCES.md` for the MIT sources that guide the math.
