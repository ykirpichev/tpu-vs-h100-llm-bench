# Qwen3.8-27B on TPU v6e-4: warm XLA cache and DP=2 × TP=2

Re-measurement on Dec 19, 2026, on one Spot `ct6e-standard-4t` node (v6e-4) in us-east1-d. The workload is the same as the published sweep: 64 Argoverse 2 frames, 1,492 prompt tokens, 150 output tokens, thinking off, BF16 weights.

**Acknowledgement:** Ivan Bogatyy, who works on the TPU inference stack at Cotidal, reproduced our Qwen3.8-27B benchmark (~700 tok/s cold) and pointed out that with every XLA graph compiled it reaches ~1,450 tok/s on vLLM TorchTPU v0.34.0: <https://cotidal-ai.github.io/tpu-v6e-inference/#warm-up>. Thank you, Ivan.

## What changed in the method

The published sweep started scoring as soon as the server answered, while TorchTPU was still compiling programs for new batch shapes. Here `WARM_PASS=1` first runs one unscored pass over all concurrency levels (1, 8, 16, 32, 64, 128). Each scored level then has one more unscored warm-up round and 3 scored rounds. The driver records compile-related counters before and after each scored level.

## Results (output tok/s)

| Concurrency | Published (v0.32.0) | v0.32.0 cold pass | v0.32.0 warm | v0.34.0 cold pass | v0.34.0 warm | v0.34.0 TTFT p50 | v0.34.0 per-token p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 78 | 71 | 78 | 70 | 77 | 0.13 s | 12.2 ms |
| 8 | 238 | 169 | 461 | 172 | 455 | 0.53 s | 14.1 ms |
| 16 | 581 | 472 | 732 | 483 | 725 | 0.76 s | 17.4 ms |
| 32 | 591 | 513 | 1,035 | 519 | 1,028 | 0.80 s | 25.8 ms |
| 64 | 568 | 622 | 606 | 479 | 1,292 | 0.82 s | 42.7 ms |
| 128 | 644 | 559 | **1,079** | 580 | **1,474** | 1.05 s | 78.8 ms |

- With a warm cache, v0.34.0 peaks at **1,474 tok/s** at concurrency 128, which matches Ivan's ~1,450. On the same image the cold pass peaks at 580, close to the published 644 and to Ivan's ~700 cold number.
- v0.32.0 also roughly doubles once warm at concurrencies 8–32 and peaks at 1,079. Its concurrency 64 stayed slow at 606 tok/s with 95 ms per token, and its concurrency 128 has a long TTFT tail (p99 9.9 s). Neither showed new compile activity. v0.34.0 has no such dip. Cosmos3-Super shows the same concurrency-64 dip on v0.32.0 and not on v0.34.0 (see `../../cosmos3/warm/`). The likely cause is the model runner (see "v0.32.0 vs v0.34.0" below).
- No scored level in either run logged "compile metrics changed". The vLLM log's compile-line count stayed constant through every scored level, so all compiles happened in the warm pass.
- Server ready: 416 s (v0.32.0) and 445 s / 448 s (v0.34.0, before and after the restart below). The warm pass took 267 s and 276 s.
- Both images reported the same TPU KV cache: 565,703 tokens, FP8 (e5m2) picked automatically on v6e.
- The v0.34.0 run lost its pod during the first warm pass (at concurrency 128) because the TPU node restarted, which looked like Spot maintenance or preemption. The driver re-created the pod and repeated the full warm pass on the fresh server, so the scored numbers come from a server that was fully warmed.

## Concurrency above 128 (v0.34.0, TP=4, second session)

Fresh server with `MAX_NUM_SEQS=256`, warm pass over 128/192/256 first.

| Concurrency | Cold pass | Warm tok/s | TTFT p50 | TTFT p99 | Per-token p50 |
| --- | --- | --- | --- | --- | --- |
| 128 | 429 | 1,475 | 1.06 s | 9.8 s | 79.1 ms |
| 192 | 575 | **1,522** | 1.10 s | 14.6 s | 116.1 ms |
| 256 | 526 | 1,465 | 3.53 s | 20.1 s | 147.9 ms |

Throughput is flat beyond 128 (+3% at 192, −1% at 256), while per-token latency nearly doubles and the TTFT tail grows. The KV cache (565,703 tokens, about 138 requests of 4,096 tokens, or about 345 of this workload's ~1,640 tokens) is not the limit. The chips are compute-bound at this batch size. Concurrency 128 reproduced 1,475 tok/s on a new server and node.

## DP=2 × TP=2 (2 replicas × 2 chips)

Not achievable on this stack. Debugged by hand on a v0.34.0 pod in a second session (full logs in `qwen38-warm-dp2tp2/debug/`).

1. **First failure (all earlier attempts):** every worker raised `RuntimeError: No TPU topology found for count: 2` (`torch_tpu/_internal/utils/hardware.py`, `get_tpu_topology`). For v6e, torch_tpu 0.2.0 only knows sub-slices of 1, 4 and 8 chips (`_V6E_TOPOLOGY = {1: "1,1,1", 4: "2,2,1", 8: "2,4,1"}`), so a 2-chip replica is rejected before anything is loaded. It is not memory: no weights had been read yet. `dp1.log`
2. **Patched the table in the pod** to add `2: "1,2,1"` and then `2: "2,1,1"`. Topology lookup then passes. The DP workers pin one chip each (chips 0,1 for replica 0 and 2,3 for replica 1), but libtpu then fails to open the ICI session: `TPU initialization failed: GRPC_ERROR ... START_SESSION failed ... Max # of tries(=3) exhausted` (tpunetd session manager). `dp2.log`, `dp3.log`
3. **Same with explicit libtpu bounds** `TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=2,1,1`. libtpu reports `host_bounds=2,1,1`, 1 chip per process, and the session still fails. `dp4.log`, `libtpu_dp4_excerpt.log`
4. **A single TP=2 server** pinned to chips 0,1 (no DP) fails the same way. `tp2a.log`

So the blocker is below vLLM: on a GKE v6e-4 node, this torch_tpu/libtpu build cannot form a 2-chip slice. vLLM's `--data-parallel-size` does exist on TorchTPU, but on v6e it only works with replicas that are 1, 4 or 8 chips. Qwen3.8-27B in BF16 (~54 GB) cannot fit on one 32 GB chip, so DP=4 × TP=1 would need FP8/int8 weights, which is a different configuration that was not tried. The topology patch was made only inside the pod; nothing in this repo patches torch_tpu.

## v0.32.0 vs v0.34.0

- **Same low-level stack:** jax/jaxlib 0.11.2, libtpu 0.0.50, torch 2.13.0, torch_tpu 0.2.0.
- **Different:** upstream vLLM commit (`5df63a72` → `62d4bc3c`), transformers 5.19.0 → 5.22.2, tpu_sync_torch build, and the vllm-torchtpu plugin.
- **Model runner (the main behavioral change):** v0.32.0 runs upstream vLLM's GPU V1 model runner with TorchTPU patches ("Model Runner V2 requires Triton; using the V1 model runner instead", "force V1 model runner semantics on TPU"). v0.34.0 runs the plugin's own vendored runner (`vllm_torchtpu/runner/vllm_v1/worker/gpu_model_runner.py`, "validate the model runner on TPU").
- **Engine config:** identical for this workload (max_num_seqs, batched tokens, async scheduling, FP8 e5m2 KV cache, 565,703 KV tokens). v0.34.0 only adds new knobs that are off or unset. Diffs are in `image-diff/cfg_*.txt` and `image-diff/p_*.txt`, and package lists in `image-diff/freeze_*.txt`.
- **Effect:** the concurrency-64 dip on both models disappears, and Qwen at 128 goes from 1,079 to 1,474. Cosmos at 128–192 is unchanged (~1,250–1,280). The runner change is the likeliest cause, but no per-commit bisection was done.

## Cost

About 156 minutes of Spot v6e-4 in two sessions (59 min, then 97 min), roughly $7 at $2.68/h. The clusters were deleted at the end of each session.

## Files

- `qwen38-warm-v032/`, `qwen38-warm-v034/`, `qwen38-warm-v034-hiconc/`: `result_*.json` (scored levels, merged), `warm_pass.stdout` (the unscored first pass, i.e. cold numbers), `driver.log`, `compile_check.txt` (compile counters before and after each scored level) and `vllm_highlights.log` (key server startup lines).
- `qwen38-warm-dp2tp2/`: `driver.log` and `vllm_fail.log` from the first attempt; `debug/` has the hand-run serve scripts, the tail of each attempt's log and a libtpu excerpt.
- `image-diff/`: package lists and engine-config diffs between the v0.32.0 and v0.34.0 images.
- The orchestration script is `benchmark/tpu-gke/run_warm_sweeps.sh`.
