# Glimmer support handoff

Status: parked. Glimmer work stopped on 2027-01-02 by decision of the repo owner. This branch `glimmer-support` holds the unfinished PR 9 work as a WIP commit. Nothing from this branch is merged.

Base: main `cbf42cf` (after PR #98).

## Goal

Run Muse Glimmer 1.5 (`muse-glimmer` architecture, obliterated Q4_K_M file) alongside Qwen4-35B-A3B in hemoptx, with one model-agnostic forward pass. Success means:

- Qwen greedy output hashes stay identical to the baseline `bb7ddf7` on the parity prompts.
- Glimmer produces coherent text for a few prompts (a factual question, a short explanation, a small code task), greedy, compared qualitatively and by token agreement against llama.cpp where llama.cpp supports `muse-glimmer`.
- Glimmer tokenizer ids match llama.cpp for sample strings.

## Architecture diff: Qwen4 vs Glimmer

| Item | Qwen4-35B-A3B Q4_K_M | Muse Glimmer 1.5 obliterated Q4_K_M |
| --- | --- | --- |
| `general.architecture` | `qwen4exp` | `muse-glimmer` |
| File size | 37,449,203,072 bytes (MEASURED) | 17,282,030,400 bytes (MEASURED) |
| Layers | 40 (MEASURED) | 52 (MEASURED) |
| Layer mix | 30 gated delta net (recurrent) + 10 full attention, full attention every 4th layer (MEASURED) | 52 attention layers: 39 sliding window (2048) + 13 full, pattern T T T F repeated (MEASURED) |
| Linear attention / GDN | yes, `ssm.*`: conv kernel 4, state 128, groups 16, time_step_rank 32, inner 4096 (MEASURED) | none |
| Sparse attention indexer (QSA) | yes on full attention layers | none |
| PLE (per-layer n-gram embedding) | yes, layer 1, table kept on disk | none |
| Hyper-connections | yes, count 4, low rank 256, residual stream `hc_dim` 8192 (MEASURED) | none, plain residual |
| Residual layout | 4 streams x 2048 | 1 stream x 6656 |
| Embedding length | 2048 (MEASURED) | 6656 (MEASURED) |
| Heads / KV heads | 16 / 2 (MEASURED) | 32 / 2 (MEASURED) |
| Head dim (K and V) | 256 (MEASURED) | 128 (MEASURED) |
| Q projection | `attn_q` [2048, 8192], Q and gate packed per head (MEASURED) | `attn_q` [6656, 4096], separate `attn_gate` [6656, 4096] (MEASURED) |
| Attention gate | sigmoid of packed gate half, applied after attention | sigmoid(`attn_gate` @ pre-attention normed input) times attention output, before o_proj (llama.cpp reference) |
| QK norm | yes, 256 | yes, 128 |
| FFN | MoE: 256 experts, 8 used, expert ff 512, shared expert ff 512 (MEASURED) | dense SwiGLU, `feed_forward_length` 19968 (MEASURED) |
| Norms per layer | hyper-connection norms `hc_*_norm` [8192] | `attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, all [6656] (MEASURED); sandwich: post norms applied to block output before residual add |
| Post-norm epsilon | n/a | 1e-8, different from rms eps (llama.cpp reference) |
| Embedding norm | none | weightless RMS norm on embeddings (llama.cpp reference) |
| Final norm | hyper-connection head mix (`output_hc_*`) | `output_norm` [6656] (MEASURED) |
| RoPE | interleaved MRoPE, `rope.dimension_count` 64, sections [11, 11, 10, 0], base 1e7 (MEASURED) | NORM (adjacent-pair) RoPE, base 500000 (MEASURED); n_rot = head dim 128; RoPE only on sliding-window layers, full-attention layers are NoPE |
| RMS epsilon | 1e-6 (MEASURED) | 1e-5 (MEASURED) |
| Output | logits matvec only | logits times `logit_scale` 0.1961161345243454, then tanh softcap 20.0 (MEASURED keys) |
| Vocab | 248,320 (MEASURED) | 202,048 (MEASURED) |
| Tensor dims | 1D, 2D, 3D | every tensor stored 4D with trailing 1s, for example `attn_q` [6656, 4096, 1, 1] (MEASURED); the non-obliterated UD-Q4_K_XL file stores normal dims |
| Tokenizer | gpt2 BPE, pre `qwen4`, no BOS | gpt2 BPE, pre `llama4` (GPT-4o / o200k split), BOS 200000, `add_bos_token` true, EOS 200001, EOT 200008 (MEASURED) |
| Chat template | Qwen4 Jinja | Muse Jinja, emits `bos_token`, uses `namespace`, `is defined`, `strftime_now` |

Memory: the Glimmer obliterated file is about 4.40 GB over the 12 GB (12,884,901,888 bytes) of the RTX 3060. Glimmer is dense, so the expert cache and async expert staging do not help. Layers are 15,062,501,376 bytes, about 289.7 MB per layer on average; `token_embd` and `output` are 1,103,182,080 bytes each (MEASURED).

## Merged on main

- #91 `c34fec0`: add `ModelSpec` derived from the qwen4exp config.
- #92 `f2ab22a`: full-forward plan checks and validator read layer count, layer pattern and head-mix dims from `ModelSpec`; public `ModelConfig.model_spec`; missing layer kind is an error.
- #93 `a430a6d`: embedding, head mix and logits dims from `ModelSpec`; spec build errors wrapped as `ForwardError.Weights`.
- #94 `59077f4`: hyper-connection runtime dims from `ModelSpec`.
- #95 `78ec579`: gated delta net runtime dims from the `ssm.*` fields of `ModelSpec`.
- #96 `beed060`: MoE runtime and batched experts read expert count, used count, expert ff and shared ff from `ModelSpec`; batched path pinned to 8 used, n_embd 2048, expert ff 512.
- #97 `380b355`: attention scale is 1 / sqrt(`spec.key_length`), bit identical to 0.0625 for Qwen; the 8192 floor in state q8 sizing replaced by `cfg.hc_dim`.
- #98 `cbf42cf`: weight loader accepts trailing unit dims beyond the expected rank (`trailing_dims_unit` in `weights.blood`).

Each of these kept Qwen GPU output hashes identical to `bb7ddf7`.

## State of PR 9 on this branch

WIP commit `a67090d` "WIP llama4 pre-tokenizer for Glimmer". Not reviewed, no PR opened, no GPU parity run.

What is on this branch:

- `tokenizer.blood`: `PreTokenizerKind.Llama4`; `tok_resolve_pre` maps `llama4` and `gpt-4o` to it; `pretokenize` and `tok_encode_plain` dispatch to new `tok_split_llama4`. The splitter follows llama.cpp's llama4 regexes: tekken words with ASCII-only case (non-ASCII letters and marks count as both cases), optional case-insensitive contractions, digits in groups of 1 to 3, optional leading space plus punctuation with trailing CR, LF or `/`, and the llama.cpp whitespace rules. Helpers `tok_l4_upper`, `tok_l4_lower`, `tok_l4_word_end`.
- `tokenizer_tests.blood`: "llama4 pre tokenizer resolves and splits o200k style words" (piece checks), "llama4 tokenizer matches llama.cpp token ids for Glimmer" (10 samples), "llama4 split handles a 2000 letter word".

The 13.1 MB header fixture added by the first WIP commit was removed from the repo. The token-id test now reads the full Glimmer obliterated GGUF path from the environment variable `HEMOPTX_GLIMMER_GGUF` and loads only its tokenizer metadata with `load_tokenizer_meta`.

To run the token-id test, set the variable to the full Glimmer obliterated Q4_K_M GGUF:

```sh
HEMOPTX_GLIMMER_GGUF=/path/to/Muse-Glimmer-1.5-30B-OBLITERATED-Q4_K_M.gguf blood test -k "llama4"
```

When `HEMOPTX_GLIMMER_GGUF` is unset, the token-id test skips the GGUF checks and passes, asserting only that the variable is unset. If the variable is set to a missing or invalid file, the test fails. The piece checks and the splitting checks of the 2,000-letter-word test always run; only the encode and decode round trip inside the long-word test depends on the variable.

Measured before the stop:

- Host on the build host (MEASURED): `blood test` 418 passed, 0 failed. `blood check` and `blood lint` (0 findings) passed on the coding host. The release build was interrupted by the stop.
- Reference token ids: `llama-tokenize` from a local llama.cpp build, against the Glimmer obliterated GGUF, `--ids --no-bos --no-parse-special`. hemoptx ids equal the reference ids for all 10 samples (MEASURED, 10 of 10): English prose, "12345" and "3.14159", contractions, indented code, emoji with a skin tone modifier, CJK and Korean, mixed whitespace with tabs and CRLF, CamelCase, slash paths and URLs, accented capitals. Decode round trips matched the input for all 10.
- RustingStrata supports the llama4 pre-tokenizer and trailing-1 tensor shapes (upstream PR RustingStudio/RustingStrata#553, merged 2026-12-21) and can serve as a second reference tokenizer. Its command line has no tokenize subcommand, so this would need its server tokenize endpoint. It was not used: the work stopped before that, and large tokenize requests had stalled a server earlier.

Untested or open:

- GPU parity for Qwen vs `bb7ddf7` was not run for this branch.
- The long-word timing was not measured.
- Word split performance: the first version of `tok_l4_word_end` tried every end and every split point and scanned ranges, which is cubic in word length. The WIP commit replaces it with a linear greedy scan: optional uppercase run, then lowercase run, alternative a (`upper* lower+`) first, then alternative b (`upper+ lower*`). The 2,000-letter-word test (2,000 letters "a", and 1,000 repeats of "aB") checks the split covers the input and round trips through encode and decode, but it does not assert a time limit. Measure it before merge.
- Prefix handling treats a mark as not a prefix candidate (`!tok_is_letter_or_mark`), while the regex prefix is any char except CR, LF, letter or number. A lone combining mark before a letter could split differently. Not covered by the samples.
- Note on case splits: "ABCDef" is one piece under alternative a, and "abcDEF" splits as "abc", "DEF".

## Remaining PRs, in order

Line numbers drift, so find each function by name (`rg -n 'fn <name>'`).

**PR 9: `llama4` pre-tokenizer.** Finish the WIP above. Files: `tokenizer.blood` (`tok_resolve_pre`, `tok_encode_plain`, `pretokenize`, `tok_split_llama4`), `tokenizer_tests.blood`. Acceptance: common gate, tokenizer tests, reference id agreement, long-word timing.

**PR 10: parse `muse-glimmer` config.** Files: `config.blood` (`Architecture`, `ModelConfig`, `parse_model_config`, new `parse_muse_glimmer`), `config_tests.blood`, `main.blood` inspect path. Add `Architecture.MuseGlimmer` and `ModelConfig.MuseGlimmer { spec: ModelSpec }` from `muse-glimmer.*` keys: block_count, embedding_length, feed_forward_length, head counts, key/value length, rms eps, rope base, sliding window and pattern, final_logit_softcapping, logit_scale. Forward, generate and serve keep rejecting it with a clear "architecture not yet supported by forward" error until PR 17. Tests: synthetic Glimmer header with the MEASURED values. Acceptance: common gate; `hemoptx inspect` on the Glimmer file prints the spec (CPU only).

**PR 11: Glimmer weight loading.** Files: `weights.blood` (new `plan_muse_glimmer_weights`, dispatch from the loader), `weights_tests.blood`. Load `token_embd`, `output`, `output_norm`, and per layer `attn_norm`, `post_attention_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `post_ffw_norm`. Validate shapes from the spec: q and gate [6656, 4096], k and v [6656, 256], o [4096, 6656], ffn gate/up [6656, 19968], down [19968, 6656]. Depends on PR 8. No expert cache for dense. Acceptance: common gate; CPU plan test on synthetic headers.

**PR 12: NORM RoPE kernel.** Files: `ptx.blood`, `cuda.blood`, `ptx_tests.blood`, `cuda_tests.blood`. Add `rope_norm_f32`: adjacent-pair rotation, parameters tokens, heads, head_dim, n_rot, theta_scale, positions. No change to `imrope_f32`. Acceptance: kernel test against a host reference; common gate.

**PR 13: sliding-window GQA attention.** Files: `ptx.blood` (`gqa_attn_f32`), `cuda.blood`, tests. Prefer a new `gqa_attn_swa_f32` so the Qwen kernel PTX stays byte identical. Add a window parameter; keys older than `pos - window + 1` are masked. Head dim 128 fits the existing shared arrays. Acceptance: kernel test with window smaller than context; common gate.

**PR 14: softcap kernel.** Files: `ptx.blood`, `cuda.blood`, tests. Add `softcap_f32` computing `cap * tanh(x / cap)`, and reuse `scale_f32` for `logit_scale`. Acceptance: kernel test vs host reference; common gate.

**PR 15: Glimmer state plan.** Files: `state.blood` (`validate_state_params`, `plan_qwen4_state`), `state_tests.blood`. Plan f32 KV for 52 layers, sliding layers sized to window 2048 (or full max_ctx if simpler first), scratch for 6656 residual, 4096 attention out, 19968 FFN gate/up/act, 202048 logits, q8 activations for cols up to 19968. Acceptance: common gate; state plan test with Glimmer spec.

**PR 16: Glimmer dense forward.** Files: `forward.blood` (new functions at the end of the file to avoid touching Qwen functions), `forward_tests.blood`. Per layer: `attn_norm` RMS; Q, K, V matvecs; Q and K RMS norm; NORM RoPE on sliding layers only; GQA attention (window 2048 on sliding layers, full on others); gate = sigmoid(`attn_gate` @ attn_norm output), multiply; o_proj; RMS with eps 1e-8 times `post_attention_norm`; residual add; `ffn_norm`; dense SwiGLU; RMS with eps 1e-8 times `post_ffw_norm`; residual add. Embedding: weightless RMS norm (ones vector). Head: `output_norm`, logits, multiply by `logit_scale`, softcap 20. Host reference for one tiny Glimmer-shaped layer in tests. Acceptance: common gate for Qwen; unit tests for the new path.

**PR 17: dispatch Glimmer in CLI and stop tokens.** Files: `main.blood` (config matches, `stop_token_ids_of`), `serve.blood` (config match), `decode.blood`. Route `ModelConfig.MuseGlimmer` to the dense forward. Stop ids use only `eos_token_id` today; Glimmer chat turns end with `<|eot|>` 200008, and the tokenizer metadata does not expose `eot_token_id` yet (optional, separate concern). Acceptance: Qwen common gate; Glimmer produces coherent text. Without PR 18 Glimmer will fail allocation on the 12 GB card.

**PR 18: hybrid GPU plus CPU layer split.** Decision: keep as many layers resident on the GPU as fit in VRAM, and run the remaining layers on the CPU from system RAM. PCIe layer streaming stays only as a fallback. Files: `weights.blood` (placement of layers on GPU or host), `forward.blood` (Glimmer path runs CPU layers with host kernels and moves activations between GPU and host), `state.blood` and `cpu.blood` (CPU kernels, budget). Acceptance: Glimmer loads and runs within 12 GB; decode tok/s compared with the baseline below; Qwen path untouched and hash identical.

## Baseline to match

About 4.86 tok/s decode, measured with RustingStrata running Glimmer on the 12 GB RTX 3060 with about 11.9 GB VRAM in use.

## Working flow

- The local coding model authors code from scoped written plans that give exact function ranges. It never reads whole large files; it locates functions with `rg -n` and reads ranges with `sed -n`.
- An independent reviewer reviews each PR; nobody reviews their own work.
- GPU parity: greedy outputs for the fixed parity prompts, compared by sha256 hash sets against `bb7ddf7`, on the RTX 3060, only when no coding run is using the GPU. The bench harness stops and restores the Qwen service.
- One concern per PR. Sequential where files overlap.
- No code comments. No em or en dashes. Public text names hardware only as "RTX 3060" and never includes internal hostnames, tailnet IPs or home directory paths.
