# TPU v6e vs H100 vs MI325X: serving Cosmos3-Super and Qwen3.8-27B

A TPU Builders study. We served two vision-language models on a 4-chip Cloud TPU v6e with vLLM TorchTPU and on a single NVIDIA H100 with vLLM: NVIDIA's Cosmos3-Super Reasoner, a dense 33B model, and Qwen3.8-27B, a hybrid Gated DeltaNet and full-attention model. Both sides run in BF16 with the same flags, images, prompt and load generator. On Dec 26 we added a single AMD Instinct MI325X for both models, the Qwen3.8-27B H100 baseline, and H100 tuning runs.

**Site (one page):** https://ykirpichev.github.io/tpu-vs-h100-llm-bench/ with the key findings and the best result of each accelerator first, then concurrency, batch size, prices, output quality and methodology.

## Summary

Highest throughput of each accelerator at any batch size and concurrency tested, at prices of Dec 31, 2026. On the TPU we tested only 4,096- and 8,192-token batches on Qwen3.8-27B and 4,096 on Cosmos3-Super, so its results may be conservative.

| | Price | Cosmos3-Super tok/s | $/1M | Qwen3.8-27B tok/s | $/1M |
| --- | --- | ---: | ---: | ---: | ---: |
| TPU v6e-4 BF16 | $2.53/h Spot | 1,283 | **$0.55** | 1,522 | **$0.46** |
| TPU v6e-4 BF16 | $10.80/h on-demand | 1,283 | $2.34 | 1,522 | $1.97 |
| TPU v6e-4 INT8 | $2.53/h Spot | – | – | 1,629 | **$0.43** |
| TPU v6e-4 INT8 | $10.80/h on-demand | – | – | 1,629 | $1.84 |
| 1x MI325X BF16 | $3.80/h | 748 | $1.41 | 942 | $1.12 |
| 1x H100 BF16 | $4.29/h (GPU only) | 471 | $2.53 | 916 | $1.30 |
| 1x MI325X FP8 | $3.80/h | 1,268 | $0.83 | 1,489 | $0.71 |
| 1x H100 FP8 | $4.29/h (GPU only) | 1,003 | $1.19 | 1,337 | $0.89 |

The Qwen3.8-27B peaks on both GPUs are at 512 concurrent requests, where the H100 queues most of them (median time to first token 31 to 64 s). At 256 the H100 reaches 913 tok/s in BF16 and 1,326 in FP8, and the MI325X 917 and 1,438. INT8 on the TPU was measured on Qwen3.8-27B only; see [8-bit on the TPU](#8-bit-on-the-tpu-jan-1-2027). Speculative decoding is off in this table; see [Speculative decoding](#speculative-decoding-dec-31-2026-and-jan-1-2027). The sections below use the prices of their own dates.

With the initial settings and at most 128 concurrent requests:

- **Cosmos3-Super:** TPU v6e-4 reaches **1,250 tok/s** (concurrency 128) vs **446 tok/s** on 1× H100 BF16, 2.8×, both measured warm. That is **$0.60 / 1M** output tokens on v6e Spot ($0.671/chip-h → $2.68/h) vs **$2.46 / 1M** on Modal H100 GPU-only ($3.949/h).
- **Qwen3.8-27B:** TPU v6e-4 reaches **1,474 tok/s** (concurrency 128) → **$0.51 / 1M** on Spot, vs **815 tok/s** and **$1.35 / 1M** on 1× H100 BF16 (Modal GPU-only), 1.8×.
- **H100 tuning (new, Dec 26):** small batches are fastest. The best BF16 results are 845 tok/s on Qwen and 471 on Cosmos; FP8 reaches **1,192** and **1,003**, with noticeably different outputs. See [Results: tuning the H100](#results-tuning-the-h100-dec-26-2026) and [Best batch size](#best-batch-size-h100-and-mi325x-dec-26-2026).
- **AMD MI325X (new, Dec 26):** one GPU reaches **644 tok/s** on Cosmos3-Super ($1.64 / 1M) and **737 tok/s** on Qwen3.8-27B ($1.43 / 1M) in BF16 at $3.80/h on-demand, with the same settings as the H100. With the best batch size that becomes 748 and 878 tok/s in BF16, and 1,093 and 1,216 tok/s in FP8. Later tuning raised FP8 to **1,268** ($0.83 / 1M) and **1,489 tok/s** ($0.71 / 1M). See [Results: AMD Instinct MI325X](#results-amd-instinct-mi325x-dec-26-2026).
- **Updated Dec 19, 2026:** the first published numbers (828 and 644 tok/s) were measured while TorchTPU was still compiling. All TPU numbers now come from a warmed-up server on vLLM TorchTPU 0.34. See [Update: warm XLA cache](#update-warm-xla-cache-dec-19-2026).
- **Overall study spend (estimate):** **≈ $102.50** — Cosmos TPU ≈ $3.40, Qwen TPU ≈ $1.31, Cosmos H100 Modal ≈ $2.03 (Nov 5), ≈ $7.00 of Spot v6e-4 for the Dec 19 TPU re-runs, ≈ $5.50 of Modal H100 for the Dec 20 H100 re-runs, ≈ $37.80 for the Dec 26 to 31 AMD runs, ≈ $16.50 of Modal H100 for the Dec 26 Qwen baseline, H100 tuning and batch size search, ≈ $23 for the speculative decoding and tuning runs of Dec 31 and Jan 1, and ≈ $6 for the 8-bit TPU runs of Jan 1. Estimates from logs and result JSON × list prices, not a billing export.

## Update: warm XLA cache (Dec 19, 2026)

**Credit: Ivan Bogatyy (Cotidal).** Ivan works on the TPU inference stack at Cotidal. He reproduced our Qwen3.8-27B benchmark (~700 tok/s, close to our 644) and pointed out that the first pass is slowed by XLA compilation. Once every graph was compiled, he measured ~1,450 tok/s on vLLM TorchTPU 0.34. His numbers: <https://cotidal-ai.github.io/tpu-v6e-inference/#warm-up>. Thank you, Ivan.

**What went wrong.** TorchTPU compiles a program the first time it sees each batch shape. The Nov 5 sweep started scoring as soon as the server answered, so its six levels (under 6 minutes) overlapped those compiles.

**What changed.** Every sweep now runs one unscored pass over all concurrency levels before scoring (`WARM_PASS=1` in `drive_gke_resumable.sh`). Compile counters are recorded before and after each scored level, and no scored level compiled anything. We re-ran both models on the same v0.32 image as Nov 5, which isolates the warm-up effect, and on v0.34, the current release. The H100 runs were repeated with the same warm pass.

Peak output tok/s at concurrency ≤ 128, TPU v6e-4, BF16:

| Model | Published Nov 5 (v0.32, compiling) | Warm, v0.32 | Warm, v0.34 | Spot $/1M, warm v0.34 |
| --- | ---: | ---: | ---: | ---: |
| Cosmos3-Super | 828 | 1,249 | **1,250** | $0.60 (was $0.90) |
| Qwen3.8-27B | 644 | 1,079 | **1,474** | $0.51 (was $1.16) |

- **Warm-up alone** (same v0.32 image) is worth +51% on Cosmos and +68% on Qwen. **Moving to v0.34** adds another +37% on Qwen and removes a dip at concurrency 64 on both models (Cosmos 825 → 1,205, Qwen 606 → 1,292). Our 1,474 matches Ivan's ~1,450 to within 2%.
- **Why v0.34 is faster:** both images ship the same jax 0.11.2, libtpu 0.0.50, torch 2.13 and torch_tpu 0.2.0. The main change is the model runner: v0.32 runs vLLM's GPU runner with TPU patches, and v0.34 runs TorchTPU's own. Engine settings and KV cache size are identical. This is the likely cause, not a bisected one.
- **Above 128 does not help.** Qwen gives 1,522 tok/s at 192 (+3%) and 1,465 at 256, while per-token latency goes from 79 ms to 116 and 148 ms; the chips are compute-bound. Cosmos fits about 124 requests in its KV cache, so 192 and 256 only queue (time to first token 8–17 s at ~1,280 tok/s).
- **"Two cores per chip" does not apply to v6e.** A v6e chip has one TensorCore (v4, v5p and v7x have two). The nearest idea on a v6e-4, two replicas of two chips each (DP=2 × TP=2), cannot start: torch_tpu 0.2.0 only knows 1-, 4- and 8-chip v6e slices, and libtpu refuses a 2-chip session even when that is patched.
- **The H100 does not have this problem.** We re-ran it with the same warm pass (Dec 20): vLLM on GPU runs torch.compile and captures CUDA graphs before it reports ready, so warm and cold agree within 1–3%. H100 BF16 peaks at 446 tok/s (431 published) and FP8 at 951 (953); vLLM 0.34 was no faster on H100. The TPU-to-H100 gap for Cosmos grows from 1.9× (published) to 2.8×. Details: [`benchmark/results/cosmos3/warm/H100.md`](benchmark/results/cosmos3/warm/H100.md).

Per-level tables, compile checks, image diffs and the 2-replica debug logs are in [`benchmark/results/qwen38/warm/`](benchmark/results/qwen38/warm/) and [`benchmark/results/cosmos3/warm/`](benchmark/results/cosmos3/warm/).

## Pricing tiers (list, Nov 5, 2026)

$/1M = hourly ÷ (peak tok/s × 3600) × 1e6 at this study's measured peaks (TPU: warm, vLLM TorchTPU 0.34, concurrency ≤ 128).

### TPU v6e-4 (4 chips)

| Tier | $/hr | Cosmos $/1M @ 1,250 tok/s | Qwen $/1M @ 1,474 tok/s | Region / source |
| --- | ---: | ---: | ---: | --- |
| Spot | $2.684 | $0.60 | $0.51 | us-east1 Americas Spot $0.671112/chip-h · [TPU pricing](https://cloud.google.com/tpu/pricing) / catalog SKU `9A7C-D787-1EFD` |
| Flex-start / DWS | $5.40 | $1.20 | $1.02 | $1.35/chip-h · [DWS pricing](https://cloud.google.com/products/dws/pricing); no Flex-start SKU in us-east1 |
| 3-year CUD | $4.88 | $1.08 | $0.92 | us-east1/us-east5 $1.22/chip-h · [TPU pricing](https://cloud.google.com/tpu/pricing) Commitment column |
| 1-year CUD | $7.56 | $1.68 | $1.42 | us-east1/us-east5 $1.89/chip-h · same page |
| On-demand | $10.80 | $2.40 | $2.04 | us-east1 $2.70/chip-h · SKU `446F-AA1E-245D` |

CUD rows need a Cloud Sales / reservation commitment; this study ran Spot. Flex-start prices were flagged by Google for a Nov 2026 update.

### H100 — Modal (as run in this study)

| Tier | $/hr | Cosmos BF16 $/1M @ 446 tok/s | Qwen BF16 $/1M @ 815 tok/s | Source |
| --- | ---: | ---: | --- | --- |
| GPU only | $3.949 | $2.46 | $1.35 | Modal H100 list used for the Cosmos sweeps |
| Container as run (16 vCPU, 128 GiB) | $5.73 | $3.57 | $1.95 | Same Modal app config |

### H100 — GCP A3 High (`a3-highgpu-8g`, per GPU = machine ÷ 8, us-central1)

| Tier | $/GPU-hr | Cosmos BF16 $/1M @ 446 tok/s | Qwen BF16 $/1M @ 815 tok/s | Source |
| --- | ---: | ---: | --- | --- |
| Spot | $6.59 | $4.10 | $2.24 | [Accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized) Spot $52.70/8 (Spot changes) |
| On-demand | $11.06 | $6.89 | $3.77 | same page, $88.49/8 |
| 1-year CUD | $7.67 | $4.78 | $2.61 | same page, $61.38/8 |
| 3-year CUD | $4.86 | $3.03 | $1.65 | same page, $38.86/8 |

Full A3 machine price includes vCPU, memory, and Local SSD. These GCP H100 tiers were **not** the H100 path used in the study (Modal was); they are listed for comparison only.

## Results: Cosmos3-Super

| | TPU v6e-4, BF16 (warm, TorchTPU 0.34) | 1x H100, BF16 (warm, vLLM 0.32) | 1x H100, FP8 (warm, reference) |
| --- | --- | --- | --- |
| Peak output throughput (concurrency ≤ 128) | **1,250 tok/s** at concurrency 128 | 446 tok/s at concurrency 32 | 951 tok/s at concurrency 128 |
| Time to first token, p50, concurrency 64 | 0.88 s | 12.0 s | 2.3 s |
| Price per hour | $2.68 Spot | $3.95 (GPU only) | $3.95 (GPU only) |
| Cost per 1M output tokens | **$0.60** | $2.46 | $1.15 |
| Structured fields matching H100 BF16 | **90.2%** (92.9% on TorchTPU 0.32) | reference | 73.8% |

The Nov 5 TPU sweep, measured while TorchTPU was still compiling, peaked at 828 tok/s ($0.90 / 1M). Greedy outputs changed slightly between TorchTPU 0.32 and 0.34, which moves field agreement from 92.9% to 90.2%.

The v6e-4 has 128 GB of HBM, so with 65 GB of weights its KV cache holds about 120 concurrent requests. One H100 holds about 24 in BF16 and queues the rest, so its throughput stops rising after concurrency 32.

Getting capacity was harder than getting the software to work. Three Spot TPU VMs were preempted within 16 minutes, and on-demand v6e-4 was unavailable in every zone we tried. A GKE Spot node pool in `us-east1-d` came up in about 8 minutes and ran the full sweep without being preempted. The TPU time for the whole exercise cost about $3.40.

## Results: Qwen3.8-27B

| Concurrency | TPU v6e-4 BF16, warm (TorchTPU 0.34), tok/s | TTFT p50 | Per-token p50 | Nov 5, compiling (0.32), tok/s | 1x H100, BF16 (vLLM 0.34), tok/s | H100 TTFT p50 | H100 per-token p50 |
| --- | --- | --- | --- | --- | --- |
| 1 | 77 | 0.13 s | 12.2 ms | 78 | 48 | 0.16 s | 19.9 ms |
| 8 | 455 | 0.53 s | 14.1 ms | 238 | 280 | 0.93 s | 22.5 ms |
| 16 | 725 | 0.76 s | 17.4 ms | 581 | 439 | 1.68 s | 25.5 ms |
| 32 | 1,028 | 0.80 s | 25.8 ms | 591 | 620 | 1.86 s | 37.9 ms |
| 64 | 1,292 | 0.82 s | 42.7 ms | 568 | 776 | 2.05 s | 67.6 ms |
| 128 | **1,474** | 1.05 s | 78.8 ms | 644 | **815** | 9.93 s | 90.3 ms |

The warm TPU peaks at 1,474 output tok/s at concurrency 128, which is $0.51 per 1M output tokens at the $2.68/h Spot price (the Nov 5 sweep gave 644 and $1.16). Prompts were 1,492 tokens. Only the 16 full-attention layers hold a KV cache, and vLLM reported 565,703 tokens of TPU KV cache, so memory never limited the sweep. The server was ready 431–448 s after start, of which about 4 minutes was TorchTPU compilation; the warm-up pass then compiles the remaining shapes in about 4.5 minutes. Requests disable thinking with `chat_template_kwargs: {enable_thinking: false}` so every response is 150 tokens of report.

One H100 in BF16 peaks at 815 tok/s ($1.35 per 1M on Modal, GPU only), so the TPU slice is 1.8× faster. On vLLM 0.32 the H100 peaked at 770. Against the H100 outputs, 80.5% of the TPU's fields and 77.2% of the MI325X's match. Two H100 runs on different vLLM versions agree on only 72.1%, so those gaps are within the noise for this model. Raw data is in `benchmark/results/qwen38/`.

## Results: AMD Instinct MI325X (Dec 26, 2026)

One MI325X (256 GB) on a DigitalOcean on-demand VM at $3.80/h, with the same client, images, prompt, serving flags and warm pass as the H100. BF16 is on vLLM 0.34 (ROCm image); FP8 is on 0.32. Every request in every scored level succeeded.

| Concurrency | Cosmos3-Super BF16, tok/s | TTFT p50 | Per-token p50 | Cosmos3-Super FP8, tok/s | Qwen3.8-27B BF16, tok/s | TTFT p50 | Per-token p50 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60 | 0.21 s | 15.4 ms | 87 | 61 | 0.18 s | 15.4 ms |
| 8 | 267 | 1.10 s | 22.7 ms | 387 | 273 | 1.06 s | 22.4 ms |
| 16 | 392 | 2.08 s | 27.4 ms | 557 | 413 | 1.76 s | 26.5 ms |
| 32 | 503 | 2.97 s | 43.5 ms | 709 | 563 | 2.41 s | 40.4 ms |
| 64 | 583 | 3.06 s | 88.4 ms | 819 | 676 | 2.54 s | 76.7 ms |
| 128 | 644 | 3.14 s | 176.7 ms | 904 | 737 | 2.56 s | 155.2 ms |

| Peak, concurrency ≤ 128 | Cosmos3-Super tok/s | $/1M | Qwen3.8-27B tok/s | $/1M |
| --- | ---: | ---: | ---: | ---: |
| 1x MI325X BF16, on-demand $3.80/h | 644 | $1.64 | 737 | $1.43 |
| 1x MI325X FP8, on-demand (reference) | 904 | $1.17 | see [batch size](#best-batch-size-on-the-mi325x-dec-26-2026) | – |
| 1x H100 BF16, Modal GPU only $3.95/h | 446 | $2.46 | 815 | $1.35 |
| TPU v6e-4 BF16, on-demand $10.80/h | 1,250 | $2.40 | 1,474 | $2.04 |
| TPU v6e-4 BF16, Spot $2.68/h | 1,250 | $0.60 | 1,474 | $0.51 |

- **On-demand prices, like for like:** the MI325X costs about 30% less per token than the v6e-4 ($1.64 vs $2.40, and $1.43 vs $2.04). TPU Spot is still much cheaper than either.
- **Against the H100:** 1.44× the BF16 throughput on Cosmos3-Super, because all 128 requests fit in memory (about 170 GiB of KV cache, against about 24 requests on the H100). In FP8 the H100 is slightly faster (951 vs 904). On Qwen3.8-27B the H100 is 1.11× faster in BF16 (815 vs 737; tuning closes the gap, 818 vs 831), and about 6% cheaper per token on Modal's GPU-only price.
- **What limits it:** prompt processing, which tops out near 8,000 tokens/s on Cosmos3-Super in the server log. Memory does not limit this sweep.
- **Output agreement with H100 BF16 (Cosmos3-Super), same speed in each case:** 91.0% of fields on vLLM 0.34, level with a second H100 run on 0.34 (92.3%). On 0.32 it was only 69.0%. Turning off AMD's AITER kernels there (`VLLM_ROCM_USE_AITER=0`, concurrency 1 only) gave 93.7%; restoring the tanh GELU that vLLM replaces on ROCm gave 72.6%, which points to the AITER kernels in the 0.32 image. The FP8 run (75.4%) used those same kernels.
- **Cost of these runs:** about $7.20 (1 h 54 min of VM time).

Raw data is in `benchmark/results/<model>/amd-mi325x/`; the driver is `benchmark/amd-instinct/run_amd.sh`, and `cloud-init.sh` runs it at first boot without SSH.

### Tuning the MI325X (Dec 26, 2026)

vLLM 0.34, 1x MI325X at $3.80/h, best level of each sweep up to concurrency 256 (512 for Qwen3.8-27B with the bigger batch). Output agreement is against H100 BF16.

| Setup | Cosmos3-Super tok/s | $/1M | Fields matching H100 | Qwen3.8-27B tok/s | $/1M | Fields matching H100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16, defaults (headline run, up to 128) | 644 | $1.64 | 91.0% | 737 | $1.43 | 77.2% |
| BF16 + `--attention-backend ROCM_AITER_FA` | 716 | $1.47 | 89.3% | 810 | $1.30 | 73.9% |
| BF16 + AITER attention, 32,768-token batch | 703 | $1.50 | 89.3% | 831 | $1.27 | 72.9% |
| FP8 + AITER attention, 32,768-token batch | 1,050 | $1.01 | 78.9% | 1,163 | $0.91 | 70.0% |

- **Prompt processing is the limit, not batch size.** At concurrency 128, AITER attention adds 6–7%. The bigger batch adds nothing there, and going from 128 to 256 requests adds about 5% while per-token latency roughly doubles or worse.
- **FP8 is the largest gain** (+58% on Qwen3.8-27B against the headline run), with more changed outputs on both models.
- `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1`, which AMD's guide suggests for high concurrency, crashes vLLM 0.34 at startup with both models.
- Two H100 runs of Qwen3.8-27B on different vLLM versions agree on only about 72% of fields, so its 73–77% figures here are within that noise.
- These runs cost about $8.30 (2 h 11 min of VM time). The run list is `benchmark/amd-instinct/tuning-runs.txt`.

### Best batch size on the MI325X (Dec 26, 2026)

vLLM 0.34 with AITER attention, room for 1,024 requests (`--max-num-seqs 1024`), prompt caching off, all on one VM. "Batch size" is `--max-num-batched-tokens`. Every request succeeded.

| Model | Precision | Batch size, tokens | Requests at once | tok/s | $/1M | TTFT p50 | Per-token p50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | BF16 | 8,192 | 256 | 860 | $1.23 | 3.1 s | 277 ms |
| Qwen3.8-27B | BF16 | 8,192 | 512 | 865 | $1.22 | 4.1 s | 556 ms |
| Qwen3.8-27B | BF16 | 16,384 | 256 | 866 | $1.22 | 4.6 s | 263 ms |
| Qwen3.8-27B | BF16 | 32,768 | 256 | 875 | $1.21 | 8.9 s | 232 ms |
| Qwen3.8-27B | BF16 | 65,536 | 256 | 874 | $1.21 | 17.7 s | 176 ms |
| Qwen3.8-27B | BF16 | 65,536 | 512 | 875 | $1.21 | 18.2 s | 466 ms |
| Qwen3.8-27B | BF16 | 65,536 | 1,024 | 878 | $1.20 | 80.0 s | 659 ms |
| Qwen3.8-27B | FP8 | 8,192 | 256 | 1,216 | $0.87 | 2.1 s | 196 ms |
| Qwen3.8-27B | FP8 | 32,768 | 256 | 1,203 | $0.88 | 6.2 s | 171 ms |
| Qwen3.8-27B | FP8 | 32,768 | 512 | 1,188 | $0.89 | 6.6 s | 386 ms |
| Cosmos3-Super | BF16 | 8,192 | 256 | 720 ¹ | $1.47 | 3.9 s | 331 ms |
| Cosmos3-Super | BF16 | 8,192 | 384 | 748 | $1.41 | 3.8 s | 483 ms |
| Cosmos3-Super | BF16 | 8,192 | 512 | 725 | $1.45 | 17.4 s | 580 ms |
| Cosmos3-Super | BF16 | 16,384 | 256 | 735 | $1.44 | 5.7 s | 309 ms |
| Cosmos3-Super | FP8 | 8,192 | 256 | 1,093 | $0.97 | 2.4 s | 217 ms |
| Cosmos3-Super | FP8 | 32,768 | 256 | 1,085 | $0.97 | 7.2 s | 187 ms |
| Cosmos3-Super | FP8 | 32,768 | 512 | 1,020 | $1.04 | 10.1 s | 439 ms |

¹ Run with `TORCH_BLAS_PREFER_HIPBLASLT=1`, which changed nothing on Qwen3.8-27B (878 with it, 875 without, same VM, batch and load).

- **Best setting: an 8,192-token batch with 256 requests at once** (384 for Cosmos3-Super in BF16). Batches of 8,192 to 65,536 tokens are within about 2% of each other on both models, but time to first token grows from about 3 s to 18 s.
- **More requests at once do not help either.** Qwen3.8-27B gives 874, 875 and 878 tok/s at 256, 512 and 1,024 requests, and at 1,024 the first token takes 80 s. Cosmos3-Super slows down at 512, because its KV cache holds about 435 full requests in BF16 and 509 in FP8.
- **The GPU itself is the limit.** During the scored runs it was 100% busy and drew about 920 to 1,000 W, at clocks of about 1.3 to 1.5 GHz out of 2.1. A plain BF16 matrix multiply on the same GPU reached 783 to 800 TFLOPS, about 60% of the 1,307 peak on the data sheet. The samples are in each run's `gpu_load.csv`, and the multiply is `benchmark/amd-instinct/matmul.py`.
- **Do not compare these numbers with the tables above to the last percent.** The same Qwen3.8-27B settings gave 820 tok/s on the earlier VM and 875 here, 7% more. The earlier run allowed 512 requests instead of 1,024; the VMs may also differ. We did not separate the two.
- AMD's guide also suggests per-channel FP8 (`--quantization ptpc_fp8`). vLLM 0.34 rejects that name, so it was not measured.
- This run cost about $8.60 (2 h 16 min of VM time). The run list is `benchmark/amd-instinct/batch-size-runs.txt`.

### FP8 and state tuning on the MI325X (Dec 31, 2026)

All with an 8,192-token batch, AITER attention and prompt caching off. Agreement is against H100 BF16.

| Model | Setup | Requests at once | tok/s | $/1M | TTFT p50 | Fields matching H100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | BF16 + `--mamba-ssm-cache-dtype bfloat16`, vLLM 0.34 | 256 | 917 | $1.15 | 3.0 s | 77.4% |
| Qwen3.8-27B | same | 512 | 942 | $1.12 | 3.8 s | 77.4% |
| Qwen3.8-27B | Per-channel FP8 + AMD's FP8 multiply + BF16 state, vLLM 0.36 | 64 | 1,216 | $0.87 | 1.3 s | 72.3% |
| Qwen3.8-27B | same | 128 | 1,344 | $0.79 | 1.4 s | 72.3% |
| Qwen3.8-27B | same | 256 | 1,438 | $0.73 | 1.8 s | 72.3% |
| Qwen3.8-27B | same | 512 | 1,489 | $0.71 | 2.4 s | 72.3% |
| Cosmos3-Super | Per-channel FP8 + AMD's FP8 multiply, vLLM 0.36 | 256 | 1,268 | $0.83 | 2.1 s | 77.9% |

- **Settings:** `--quantization fp8_per_channel` with `VLLM_ROCM_USE_AITER_LINEAR_HIPBMM=1`, which needs the small patch in `run_amd.sh`.
- **Gain on the same VM:** the older `--quantization fp8` setting gave 1,253 tok/s on Qwen3.8-27B and 1,145 on Cosmos3-Super at 256 requests.
- **Do not use per-channel FP8 on vLLM 0.34 with its default settings.** Qwen3.8-27B then repeats one word, so those speeds were dropped. For the runs above, the answers were read at every load level.
- An 8-bit KV cache gave 1,468 tok/s at 256 requests on Qwen3.8-27B. It is not in the tables above because it changes one more thing.
- The H100 has since been run with per-channel FP8 and the BF16 state setting, see [below](#h100-on-vllm-036-and-tpu-batch-size-dec-31-2026-and-jan-1-2027).

## Results: tuning the H100 (Dec 26, 2026)

One H100 on Modal, vLLM 0.34 unless noted, same client, images and prompt. Each row is the best level of its own sweep (up to concurrency 256 for the tuning rows). Dollar figures use the GPU-only price of $3.949/h.

| Setup | Memory / token batch / max requests | Cosmos3-Super tok/s | $/1M | Fields matching BF16 | Qwen3.8-27B tok/s | $/1M | Fields matching BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16, baseline (Cosmos on vLLM 0.32) | 0.95 / 8,192 / 128 | 446 | $2.46 | reference | 815 | $1.35 | reference |
| BF16, tuned for Cosmos | 0.97 / 8,192 / 256 | 471 | $2.33 | 93.5% | – | – | – |
| BF16, tuned for Qwen | 0.97 / 16,384 / 256 | – | – | – | 818 | $1.34 | 100% |
| BF16, AMD-sized | 0.95 / 32,768 / 512 | did not start | – | – | did not start | – | – |
| FP8 (Cosmos on vLLM 0.32) | 0.95 / 8,192 / 256 | 951 | $1.15 | 73.8% | – | – | – |
| FP8, tuned for Cosmos | 0.97 / 8,192 / 256 | 953 | $1.15 | 79.4% | – | – | – |
| FP8, tuned for Qwen | 0.97 / 16,384 / 256 | – | – | – | **1,138** | $0.96 | 66.5% |
| FP8, AMD-sized | 0.95 / 32,768 / 512 | 871 | $1.26 | 74.0% | 1,130 | $0.97 | 66.5% |

- **Cosmos3-Super:** BF16 is short of memory. Giving vLLM 97% of the GPU instead of 95% leaves room for about 27 requests and lifts the peak to 471 tok/s, 6% above the headline run and 10% above the same vLLM version.
- **Cosmos3-Super:** FP8 is the setting that matters: 951–953 tok/s, about twice BF16, and 1,003 with a 4,096-token batch, but only 74–79% of fields match BF16. A 32,768-token batch makes FP8 slower (871), because the bigger batch takes memory away from the KV cache.
- **Qwen3.8-27B:** In BF16 the H100 peaks between 772 and 845 tok/s, and the smallest batch is the fastest. With the headline settings it fits about 82 requests at once, so the rest queue: time to first token goes from 2 s at concurrency 64 to 10 s at 128.
- **Qwen3.8-27B:** FP8 with a 16,384-token batch reaches 1,138 tok/s, 40% more than BF16, and an 8,192-token batch reaches 1,192. Its reports are worded differently: 67% of fields match BF16, against 72% for the same GPU on vLLM 0.32.
- **What did not start:** BF16 with the AMD-sized settings. Cosmos3-Super had under 1 GiB left for its KV cache, and Qwen3.8-27B had room for the state of at most 371 requests, not 512. The error lines are in the `FAILED.txt` files.
- **Cost of these runs:** about $12.00 (125 container-minutes at $5.73/h).

Raw data is in `benchmark/results/<model>/h100-tuning/`. To repeat it: `modal run --detach modal_app.py --mode suite --suite-name h100-sized`.

## Best batch size: H100 and MI325X (Dec 26, 2026)

"Batch size" is `--max-num-batched-tokens`. Each cell is the best output tok/s over the request counts tried (up to 256 on the H100, 1,024 on the MI325X), with that request count in brackets. vLLM 0.34, prompt caching off.

| Qwen3.8-27B, batch size | H100 BF16 | MI325X BF16 | H100 FP8 | MI325X FP8 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | **845** (256) | not run | not run | not run |
| 8,192 | 815 (128) | 865 (512) | **1,192** (256) | **1,216** (256) |
| 16,384 | 818 (256) | 866 (256) | 1,138 (128) | not run |
| 32,768 | 772 (256) | 875 (256) | 1,130 (128) | 1,203 (256) |
| 65,536 | not run | **878** (1,024) | not run | not run |

| Cosmos3-Super, batch size | H100 BF16 | MI325X BF16 | H100 FP8 | MI325X FP8 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 469 (64) | not run | **1,003** (128) | not run |
| 8,192 | **471** (64) | **748** (384) | 953 (128) | **1,093** (256) |
| 16,384 | not run | 735 (256) | 907 (64) | not run |
| 32,768 | did not start | not run | 871 (64) | 1,085 (256) |

- H100: use 4,096 to 8,192 tokens. Bigger batches take memory away from the KV cache, so fewer requests fit and throughput drops. On Cosmos3-Super in FP8 it falls at every step, from 1,003 tok/s at 4,096 to 871 at 32,768.
- MI325X: 8,192 tokens is enough. With 256 GB, bigger batches cost no throughput, but the first token takes much longer (3 s at 8,192 tokens and 18 s at 65,536, Qwen3.8-27B in BF16 with 256 requests).
- Differences of 2–3% are within run-to-run noise. The fastest H100 sizes for Qwen3.8-27B in BF16 and Cosmos3-Super in FP8 are the smallest we tried, so 2,048 might be slightly faster still. Qwen3.8-27B in FP8 was not run below 8,192.
- At their best batch sizes, the two GPUs are close on Qwen3.8-27B. The MI325X leads by 2% in FP8 and 4% in BF16, and one VM ran 7% faster than another on the same Qwen3.8-27B batch size, so that is a tie. The later MI325X tuning is not in these tables. On Cosmos3-Super the MI325X leads by 59% in BF16, where the H100 runs out of memory, and by 9% in FP8.

The H100 runs cost about $4.50 (47 container-minutes). To repeat them: `modal run --detach modal_app.py --mode suite --suite-name h100-batch`.

## H100 on vLLM 0.36 and TPU batch size (Dec 31, 2026 and Jan 1, 2027)

**H100, 4,096-token batch, 97% of memory, up to 512 requests.** Per-channel FP8 (`--quantization fp8_per_channel`) with the BF16 recurrent state reaches 1,326 tok/s on Qwen3.8-27B at 256 requests and 1,337 at 512, against 1,198 for per-tensor FP8 on the same vLLM version. In BF16 the same state setting gives 913 and 916. On Cosmos3-Super per-channel FP8 brings no gain: 992 tok/s, against 993 per-tensor on vLLM 0.36 and 1,003 on 0.34. Its 512-request level hit the time limit and is missing.

**TPU v6e-4, BF16, vLLM TorchTPU 0.34, output tok/s:**

| Model | Batch size | 64 | 128 | 192 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 4,096 | – | 1,467 | 1,508 | 1,458 |
| Qwen3.8-27B | 8,192 | – | 1,460 | 1,481 | 796 ¹ |
| Cosmos3-Super | 4,096 | 1,192 | 1,234 | 1,271 | – |

¹ Not conclusive. Google reclaimed the Spot TPU before this level, so it ran on a restarted server right after the warm pass, while the other levels followed earlier scored levels.

An 8,192-token batch is no faster than 4,096 on Qwen3.8-27B. The 4,096-token runs repeat the Dec 19 results within about 1%. Google reclaimed the TPU several times and the time limit ended the run, so 2,048 and 16,384 tokens, and larger batches on Cosmos3-Super, were not measured.

## Speculative decoding (Dec 31, 2026 and Jan 1, 2027)

Qwen3.8-27B with its built-in draft layer: `--speculative-config '{"method":"mtp","num_speculative_tokens":N}'`. Output tok/s with 0, 1 and 3 draft tokens:

| Setup | 1 request | 16 | 128 | 256 |
| --- | ---: | ---: | ---: | ---: |
| TPU v6e-4 BF16 (0 / 1) | 76 / 125 | 722 / 900 | 1,467 / 963 | 1,458 / 1,055 |
| MI325X BF16 (0 / 1 / 3) | 73 / 106 / 144 | 476 / 599 / 666 | 845 / 871 / 876 | 894 / 898 / 892 |
| H100 BF16 (0 / 1 / 3) | 49 / 84 / 119 | 460 / 623 / 708 | 878 / 912 / 884 | 883 / 914 / 880 |
| MI325X FP8 (0 / 1 / 3) | 89 / 148 / 203 | 739 / 930 / 1,049 | 1,315 / 1,380 / 1,384 | 1,392 / 1,417 / 1,404 |
| H100 FP8 (0 / 1 / 3) | 76 / 126 / 170 | 674 / 861 / 958 | 1,270 / 1,338 / 1,257 | 1,315 / 1,275 / 1,260 |

- It helps at light load and does not raise peak throughput on any accelerator. At 128 or more requests the GPUs stay within about 5%.
- On the TPU it costs 34% at 128 requests and 28% at 256. Fewer requests fit in memory (about 135 against 223), which explains part of the loss at 256. The cause at 128 was not isolated. With 3 draft tokens the TPU server ran out of memory at startup.
- On the H100 in BF16, 3 draft tokens cut the requests that fit from 109 to 40, and the median time to first token at 128 requests rises from 4 s to 15 s.
- About 89% of draft tokens are accepted with 1 draft token and 73% with 3.

Raw data is in `benchmark/results/qwen38/spec-decoding/`. The runs are `benchmark/amd-instinct/spec-runs.txt`, the Modal suite `h100-spec`, and `SWEEP=spec` in `benchmark/tpu-gke/run_warm_sweeps.sh`, which `controller.sh` runs from a small VM with `guard.sh` as a second cleanup.

## 8-bit on the TPU (Jan 1, 2027)

Qwen3.8-27B on one Spot v6e-4, vLLM TorchTPU 0.34, 4,096-token batch. INT8 loads `Qwen/Qwen3.8-27B-FP8` with `REQUANTIZE_WEIGHT_DTYPE=int8`. Output tok/s, both runs on the same machine:

| Concurrency | BF16 | INT8 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 76 | 134 | +76% |
| 16 | 728 | 1,018 | +40% |
| 32 | 1,031 | 1,293 | +25% |
| 64 | 1,287 | 1,502 | +17% |
| 128 | 1,472 | 1,629 | +11% |
| 192 ¹ | 934 | 957 | +2% |
| 256 ¹ | 882 | 1,095 | +24% |

¹ Not conclusive. Both runs slowed sharply, while the earlier BF16 runs reached 1,508 to 1,522 at 192. The INT8 server was lost at 192 and both INT8 levels ran after a restart. The cause is not known.

- INT8 output matches H100 BF16 on 64.9% of fields, against 69 to 72% for FP8 on the GPUs and 80.5% for the TPU in BF16. The reports read normally at every load.
- Converting BF16 weights to FP8 at load (`QUANTIZE_ON_LOAD_PREFIXES=layers`) ran out of TPU memory at startup on both models, at 90% of memory. Cosmos3-Super therefore has no 8-bit TPU result.
- The Cosmos3-Super BF16 control repeats the earlier results: 1,244 at 128 requests and 1,271 at 192.

Raw data is in `benchmark/results/<model>/tpu-8bit/`. The runs are `SWEEP=fp8` in `benchmark/tpu-gke/run_warm_sweeps.sh`, started by `controller_fp8.sh`.

## Throughput at a fixed answer time

Highest output tok/s with a mean time for a complete 150-token answer of at most 5, 10 or 20 s, best settings measured, without speculative decoding:

| Setup | Cosmos3-Super, 5 s | 10 s | 20 s | Qwen3.8-27B, 5 s | 10 s | 20 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TPU v6e-4 BF16 | 913 | 1,233 | 1,279 | 1,083 | 1,405 | 1,522 |
| MI325X BF16 | 314 | 512 | 655 | 343 | 712 | 850 |
| H100 BF16 | 233 | 445 | 472 | 386 | 739 | 873 |
| TPU v6e-4 INT8 | – | – | – | 1,424 | 1,604 | 1,629 |
| MI325X FP8 | 615 | 794 | 1,015 | 1,001 | 1,277 | 1,403 |
| H100 FP8 | 666 | 970 | 1,003 | 900 | 1,178 | 1,299 |

Values between two measured loads are interpolated; leaving out a measured load and predicting it is typically off by 1 to 4% and by up to 15% (up to 21% below 16 requests). Gaps of more than 8x between loads are left out. That excludes some tuned GPU settings, such as the fastest MI325X FP8 settings on Cosmos3-Super (measured only at 1 and 256 requests), so those GPU values are conservative. Recompute with `python3 benchmark/tools/fixed_response_time.py benchmark/results`.

## Repository layout

```
benchmark/
  stage.sh                 assembles the flat kit the drivers expect at /tmp/bench
  client/                  bench_client.py, prompt.txt, the image list and fetch_images.sh
  pkgs/                    NVIDIA's transformers-cosmos3 and vllm-cosmos3 plugins (OpenMDW-1.1),
                           vendored from cosmos-framework at commit 98c35ed
  tpu-gke/                 GKE pod spec, a resumable Spot driver (WARM_PASS, TP/DP options), a Spot vs
                           Flex-start race script, and run_warm_sweeps.sh for the Dec 19 re-runs
  tpu-vm/                  tpu_remote.sh and a driver for Cloud TPU API VMs
  h100-modal/              modal_app.py for the H100 side, with an unattended tuning suite; results_app.py serves its results
  amd-instinct/            run_amd.sh for a one-GPU ROCm VM, and cloud-init.sh to run it at first boot
  tools/compare_quality.py compares greedy outputs between backends
  tools/fixed_response_time.py computes throughput at a fixed answer time
  results/                 raw sweep JSON for every backend (outputs are in the `samples` field);
                           <model>/warm/ holds the Dec 19 warm re-runs
site/                      the study website (Vite, React, Tailwind, shadcn/ui, Recharts)
```

## Reproduce

You need a GCP project with Spot TPU v6e quota in a zone that has stock, `gcloud`, `kubectl`, the `aws` CLI (to fetch the public test images), and a Modal account for the H100 side.

```bash
bash benchmark/stage.sh                      # builds /tmp/bench and downloads 64 Argoverse 2 frames

export PROJECT=your-project ZONE=us-east1-d
gcloud container clusters create cosmos-spot --project=$PROJECT --location=$ZONE \
  --node-locations=$ZONE --machine-type=e2-medium --num-nodes=1
gcloud container node-pools create tpu --project=$PROJECT --location=$ZONE --cluster=cosmos-spot \
  --node-locations=$ZONE --machine-type=ct6e-standard-4t --num-nodes=1 --spot
gcloud container clusters get-credentials cosmos-spot --project=$PROJECT --location=$ZONE

WARM_PASS=1 TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0 \
  bash /tmp/bench/k8s/drive_gke_resumable.sh gke_${PROJECT}_${ZONE}_cosmos-spot v6e-4-bf16
gcloud container clusters delete cosmos-spot --project=$PROJECT --location=$ZONE --quiet

cd /tmp/bench && modal run modal_app.py --mode download && modal run modal_app.py --variant bf16

python benchmark/tools/compare_quality.py benchmark/results/result_h100_bf16.json \
  benchmark/results/result_v6e-4-bf16.json
```

A Spot v6e-4 costs about $2.68 an hour, and one TPU sweep fits in under an hour, including startup. Delete the cluster when you are done.

## Running the site locally

```bash
cd site
npm install
npm run dev        # http://localhost:5717
```

The site reads its results from `site/src/data.ts`. After adding runs, regenerate it with `python3 site/scripts/gen-data.py`, then check that the wording in `site/src/sections/` still matches.

The `Deploy site` workflow builds `site/` and publishes it to the `gh-pages` branch (legacy GitHub Pages source) on every push to `main`.

## Caveats

- There was one run per backend, with one workload shape: a single image, 1,457 prompt tokens for Cosmos3-Super or 1,492 for Qwen3.8-27B, and 150 output tokens.
- Qwen3.8-27B formats its report less consistently than Cosmos3-Super, so its field agreement is lower between any two runs, including two H100 runs.
- `compare_quality.py` now also reads bold field names, which Qwen3.8-27B uses in about half of its reports. Cosmos3-Super figures did not change.
- Prompt (prefix) caching is off in every result here, on the TPU and both GPUs, so each request does its full prefill. "Warm" always means compiled programs. A few exploratory GPU runs with prompt caching on are kept in the `*cache*` result folders but are not reported, because the client repeats the same 64 images.
- Quality is measured as agreement with H100 BF16, not accuracy against ground truth, and only covers the first 150 tokens of each report.
- The comparison is a four-chip TPU slice against one GPU, so cost per token is the fairer headline than raw speed.
- Prices in the summary are list prices on Dec 31, 2026, and those in the sections below it are from Nov 5, 2026 (AMD: Dec 26, 2026); Spot and Flex-start change often.
- Cosmos3-Super warm runs used `max-num-seqs 256` (Nov 5: 128) so that levels above 128 could run.
- Two replicas of two chips each could not run on v6e-4 with torch_tpu 0.2.0 and libtpu 0.0.50.

Test images come from Argoverse 2 (CC BY-NC-SA 4.0). The models are [nvidia/Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super) (OpenMDW-1.1) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
