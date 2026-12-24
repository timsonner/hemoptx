# Sources

Milestone 1 uses genuine MIT sources only. Upstream kernels are CUDA C++ (`.cu`, `.cuh`), not PTX. hemoptx writes PTX guided by their math, block layouts, and tiling choices, and uses those engines as correctness and speed references.

| Repo | License | Role |
| --- | --- | --- |
| `ggml-org/llama.cpp` | MIT | primary |
| `Niko1221/Strata` | MIT | primary |
| `ikawrakow/ik_llama.cpp` | MIT | primary |
| `V3sr/chonk.cpp` | MIT | watch |
| `ollama/ollama` | MIT | watch |
| `RustingStudio/RustingStrata` | NOASSERTION | watch only, no code used in Milestone 1 |
| `turboderp-org/exllamav3` | MIT | deferred |
| `bitsandbytes-foundation/bitsandbytes` | MIT | narrow reference |
| `huggingface/candle` | MIT OR Apache-2.0 | secondary |
| `EricLBuehler/mistral.rs` | MIT root, vendored parts differ | secondary |
| Tier 2 (`vllm`, `sglang`, `flashinfer`, `ktransformers`, `flash-attention` FA2, `cutlass`) | Apache-2.0 / BSD-3 | parked, no code used in Milestone 1 |
