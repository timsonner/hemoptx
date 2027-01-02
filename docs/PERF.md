# Performance

Decode performance measured on 2027-01-01 on an RTX 3060 12 GB, using `Qwen4-35B-A3B` at `Q4_K_M` with greedy decoding.

## Method

- Reported throughput is warm steady-state decode in tokens per second. Model load time is excluded.
- Each build runs a warmup, followed by three warm short streaming requests and one long stream. Each comparison is repeated three times, and the tables report the median of the three repetitions.
- Some comparisons also report the last 40 tokens of the long stream and a short request issued immediately after a long run.
- The output of each change is hashed and compared with the output of its base. Every change below produced hash-identical outputs.
- After the process stops, GPU memory is checked. It returns to 1 MiB in use (MEASURED), which is the normal idle value.

## Net change

Across [#84](https://github.com/timsonner/hemoptx/pull/84) through [#89](https://github.com/timsonner/hemoptx/pull/89), measured warm decode changed approximately as follows. Start and end values come from separate benchmark sessions, so these figures are approximate.

| Workload | Start, tok/s (MEASURED, approximate) | End, tok/s (MEASURED, approximate) |
| --- | --- | --- |
| Short request | 27 | 44 |
| Long run | 13.7 | 21.7 |

## Results by change

Each table compares one change with its own base. Baselines differ slightly between benchmark sessions, so compare values within a table rather than across tables.

### [#84](https://github.com/timsonner/hemoptx/pull/84): Reduced sampling host overhead

Reserves the logits buffer and selects top-k tokens in a single pass.

| Workload | Base, tok/s (MEASURED) | Change, tok/s (MEASURED) |
| --- | --- | --- |
| Short request | 27.40 | 37.97 |
| Long run | 13.71 | 16.08 |

### [#85](https://github.com/timsonner/hemoptx/pull/85): Fused SwiGLU into q8_1 quantization

Fuses SwiGLU into q8_1 quantization on the dp4a MoE down path. The measured gain was small and appeared mostly in long runs.

| Workload | Base, tok/s (MEASURED) | Change, tok/s (MEASURED) |
| --- | --- | --- |
| Short request | 26.68 | 26.93 |
| Long run | 13.36 | 14.36 |

### [#86](https://github.com/timsonner/hemoptx/pull/86): Removed device-to-device copies in attention and the indexer

Removes device-to-device copies from the attention and indexer paths. Performance was neutral.

| Workload | Base, tok/s (MEASURED) | Change, tok/s (MEASURED) |
| --- | --- | --- |
| Short request | 41.27 | 41.10 |
| Long run | 16.30 | 16.32 |

### [#87](https://github.com/timsonner/hemoptx/pull/87): Removed dead layer functions

Deletion only: removes unused layer helper functions from `forward.blood`.

### [#88](https://github.com/timsonner/hemoptx/pull/88): Batched routed MoE experts

Batches routed MoE experts across slots using 2D-grid kernels.

| Workload | Base, tok/s (MEASURED) | Change, tok/s (MEASURED) |
| --- | --- | --- |
| Short request | 41.18 | 44.79 |
| Long run | 15.85 | 16.69 |
| Long run, last 40 tokens | 19.64 | 21.12 |

### [#89](https://github.com/timsonner/hemoptx/pull/89): Async staging of expert cache misses

Copies expert cache misses through a pinned staging buffer on a separate copy stream. A fence makes the compute stream wait for the copies before the batched expert kernels launch for all slots.

| Workload | Base, tok/s (MEASURED) | Change, tok/s (MEASURED) |
| --- | --- | --- |
| Short request | 44.29 | 44.49 |
| Long run | 15.68 | 21.71 |
| Long run, last 40 tokens | 20.35 | 25.78 |
| Short request immediately after a long run | 5.46 | 8.51 |

## Comparisons with other engines

These results are not directly comparable with throughput from other inference engines. For example, some engines use multi-token prediction (MTP) speculative decoding, which hemoptx does not use, and engines may measure different windows, such as including model load or prompt processing. A comparison needs the same model, hardware, decoding settings, and measurement window.

## Known limitations

- A short request right after a long run is still slow, about 8.5 tok/s (MEASURED), because the long run evicts the expert cache.
- Overlapping computation of cached experts with copies of missing experts within a layer was tried and removed. Launching the batched kernels on only part of the expert slots produced wrong output. The current implementation loads every missing expert, then runs one pass over all slots.
- The forward pass is currently shaped for the dimensions of `Qwen4-35B-A3B`. A model-agnostic forward pass is future work.

## Future work

- Model-agnostic forward pass.
- Correct overlap of cached-expert computation with expert cache-miss copies.
- Evaluation of MTP speculative decoding.
- Exploration of KV cache techniques.
