# Cosmos3-Super on TPU v6e-4: warm XLA cache, up to concurrency 256

Re-measured on Dec 19, 2026, on one Spot `ct6e-standard-4t` node (v6e-4) in us-east1-d. The workload matches the published sweep: 64 Argoverse 2 frames, 1,457 prompt tokens, 150 output tokens, BF16 weights, Reasoner tower via the `vllm-cosmos3` plugin. The one change is `MAX_NUM_SEQS=256` (published: 128), so that levels above 128 can run.

**Acknowledgement:** Ivan Bogatyy, who works on the TPU inference stack at Cotidal, reproduced our Qwen3.8-27B benchmark (~700 tok/s cold) and pointed out that with every XLA graph compiled it reaches ~1,450 tok/s on vLLM TorchTPU v0.34.0: <https://cotidal-ai.github.io/tpu-v6e-inference/#warm-up>. Thank you, Ivan. This directory applies the same method to Cosmos3-Super.

## Method

`WARM_PASS=1`: one unscored pass over every level runs first. Then each scored level gets one more unscored round and 3 scored rounds. Compile-related counters are recorded before and after each scored level. Each image got a fresh server.

## Results (output tok/s)

| Concurrency | Published (v0.32.0) | v0.32.0 cold pass | v0.32.0 warm | v0.34.0 cold pass | v0.34.0 warm | v0.34.0 TTFT p50 | v0.34.0 per-token p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 63 | 59 | 65 | 59 | 65 | 0.14 s | 14.6 ms |
| 8 | 208 | 141 | 385 | 148 | 390 | 0.53 s | 17.3 ms |
| 16 | 538 | 495 | 643 | 513 | 647 | 0.65 s | 20.5 ms |
| 32 | 667 | 580 | 928 | 596 | 931 | 0.87 s | 28.4 ms |
| 64 | **828** | 778 | 825 | 727 | 1,205 | 0.88 s | 46.5 ms |
| 128 | 740 | 683 | 1,249 | 699 | 1,250 | 2.0 s | 83.5 ms |
| 192 | — | 789 | **1,280** | 784 | **1,283** | 8.3 s | 85.7 ms |
| 256 | — | 1,062 | 1,270 | 738 | 1,084 | 16.7 s | 86.6 ms |

- Warm peak: **~1,280 tok/s**, at concurrency 192 on either image. That is 1.55× the published 828. At concurrency 128 both images give about 1,250.
- **v0.32.0 has the same concurrency-64 dip as Qwen** (825 tok/s, 66 ms per token). v0.34.0 removes it (1,205 tok/s). At other levels the two images are within noise, except 256 (see below).
- **Above 128 the KV cache queues requests.** vLLM reports 200,192 KV tokens, which is about 124 requests of this workload's ~1,607 tokens. So from 192 on, TTFT p50 jumps from 2.0 s to 8.3 s and 16.7 s while throughput stays flat. Concurrency 256 is pure queueing. Its spread between images (1,270 vs 1,084) reflects scheduling and preemption, not speed.
- No scored level logged a compile-metric change in either run, so all compiles happened in the warm pass.
- Server ready: 508 s (v0.32.0) and 540 s (v0.34.0). The warm pass took 467 s and 514 s. The plugin installed cleanly on v0.34.0.

## Files

- `cosmos3-warm-v032/`, `cosmos3-warm-v034/`: `result_*.json` (scored levels, merged), `warm_pass.stdout` (the unscored first pass, i.e. cold numbers), `driver.log`, `compile_check.txt` and `vllm_highlights.log`.
- The image differences (same jax/libtpu/torch_tpu; different vLLM commit and model runner) are described in `../../qwen38/warm/README.md`.
