# TPU v6e vs H100 vs MI325X: serving Cosmos3-Super and Qwen3.8-27B

A TPU Builders study. We served two vision-language models on a 4-chip Cloud TPU v6e with vLLM TorchTPU and on a single NVIDIA H100 with vLLM: NVIDIA's Cosmos3-Super Reasoner, a dense 33B model, and Qwen3.8-27B, a hybrid Gated DeltaNet and full-attention model. Both sides run in BF16 with the same flags, images, prompt and load generator. The Qwen3.8-27B H100 run is still pending, so that model has TPU and AMD results only. On Dec 26 we added a single AMD Instinct MI325X for both models.

**Site (one page):** https://ykirpichev.github.io/tpu-vs-h100-llm-bench/ — TLDR, the Dec 19 update, pricing tiers, results, setup, method and lessons, with a switch between the two models.

## TLDR

- **Cosmos3-Super:** TPU v6e-4 reaches **1,250 tok/s** (concurrency 128) vs **446 tok/s** on 1× H100 BF16, 2.8×, both measured warm. That is **$0.60 / 1M** output tokens on v6e Spot ($0.671/chip-h → $2.68/h) vs **$2.46 / 1M** on Modal H100 GPU-only ($3.949/h).
- **Qwen3.8-27B:** TPU v6e-4 reaches **1,474 tok/s** (concurrency 128) → **$0.51 / 1M** on Spot. The H100 run is still pending.
- **AMD MI325X (new, Dec 26):** one GPU reaches **644 tok/s** on Cosmos3-Super ($1.64 / 1M) and **737 tok/s** on Qwen3.8-27B ($1.43 / 1M) in BF16 at $3.80/h on-demand. See [Results: AMD Instinct MI325X](#results-amd-instinct-mi325x-dec-26-2026).
- **Updated Dec 19, 2026:** the first published numbers (828 and 644 tok/s) were measured while TorchTPU was still compiling. All TPU numbers now come from a warmed-up server on vLLM TorchTPU 0.34. See [Update: warm XLA cache](#update-warm-xla-cache-dec-19-2026).
- **Overall study spend (estimate):** **≈ $34.70** — Cosmos TPU ≈ $3.40, Qwen TPU ≈ $1.31, Cosmos H100 Modal ≈ $2.03 (Nov 5), ≈ $7.00 of Spot v6e-4 for the Dec 19 TPU re-runs and ≈ $5.50 of Modal H100 for the Dec 20 H100 re-runs and ≈ $15.50 for the Dec 26 AMD runs. Estimates from logs and result JSON × list prices, not a billing export.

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

| Tier | $/hr | Cosmos BF16 $/1M @ 446 tok/s | Qwen $/1M | Source |
| --- | ---: | ---: | --- | --- |
| GPU only | $3.949 | $2.46 | pending | Modal H100 list used for the Cosmos sweeps |
| Container as run (16 vCPU, 128 GiB) | $5.73 | $3.57 | pending | Same Modal app config |

### H100 — GCP A3 High (`a3-highgpu-8g`, per GPU = machine ÷ 8, us-central1)

| Tier | $/GPU-hr | Cosmos BF16 $/1M @ 446 tok/s | Qwen $/1M | Source |
| --- | ---: | ---: | --- | --- |
| Spot | $6.59 | $4.10 | pending | [Accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized) Spot $52.70/8 (Spot changes) |
| On-demand | $11.06 | $6.89 | pending | same page, $88.49/8 |
| 1-year CUD | $7.67 | $4.78 | pending | same page, $61.38/8 |
| 3-year CUD | $4.86 | $3.03 | pending | same page, $38.86/8 |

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

## Results: Qwen3.8-27B (TPU v6e only, H100 pending)

| Concurrency | TPU v6e-4 BF16, warm (TorchTPU 0.34), tok/s | TTFT p50 | Per-token p50 | Nov 5, compiling (0.32), tok/s | 1x H100, BF16 |
| --- | --- | --- | --- | --- | --- |
| 1 | 77 | 0.13 s | 12.2 ms | 78 | pending |
| 8 | 455 | 0.53 s | 14.1 ms | 238 | pending |
| 16 | 725 | 0.76 s | 17.4 ms | 581 | pending |
| 32 | 1,028 | 0.80 s | 25.8 ms | 591 | pending |
| 64 | 1,292 | 0.82 s | 42.7 ms | 568 | pending |
| 128 | **1,474** | 1.05 s | 78.8 ms | 644 | pending |

The warm TPU peaks at 1,474 output tok/s at concurrency 128, which is $0.51 per 1M output tokens at the $2.68/h Spot price (the Nov 5 sweep gave 644 and $1.16). Prompts were 1,492 tokens. Only the 16 full-attention layers hold a KV cache, and vLLM reported 565,703 tokens of TPU KV cache, so memory never limited the sweep. The server was ready 431–448 s after start, of which about 4 minutes was TorchTPU compilation; the warm-up pass then compiles the remaining shapes in about 4.5 minutes. Requests disable thinking with `chat_template_kwargs: {enable_thinking: false}` so every response is 150 tokens of report.

The H100 BF16 sweep for this model has not been run yet. There are no H100 throughput, cost or output-agreement numbers for Qwen3.8-27B until it is. Raw data is in `benchmark/results/qwen38/`.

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
| 1x MI325X FP8, on-demand (reference) | 904 | $1.17 | not run | – |
| 1x H100 BF16, Modal GPU only $3.95/h | 446 | $2.46 | pending | – |
| TPU v6e-4 BF16, on-demand $10.80/h | 1,250 | $2.40 | 1,474 | $2.04 |
| TPU v6e-4 BF16, Spot $2.68/h | 1,250 | $0.60 | 1,474 | $0.51 |

- **On-demand prices, like for like:** the MI325X costs about 30% less per token than the v6e-4 ($1.64 vs $2.40, and $1.43 vs $2.04). TPU Spot is still much cheaper than either.
- **Against the H100:** 1.44× the BF16 throughput on Cosmos3-Super, because all 128 requests fit in memory (about 170 GiB of KV cache, against about 24 requests on the H100). In FP8 the H100 is slightly faster (951 vs 904).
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
| BF16 + AITER attention, warm prompt cache (best case) | 3,181 | $0.33 | 87.4% | 1,489 | $0.71 | 75.1% |

- **Prompt processing is the limit, not batch size.** At concurrency 128, AITER attention adds 6–7%. The bigger batch adds nothing there, and going from 128 to 256 requests adds about 5% while per-token latency roughly doubles or worse.
- **FP8 is the largest gain on uncached prompts** (+58% on Qwen3.8-27B against the headline run), with more changed outputs on both models.
- **The warm-cache runs are a best case.** The client repeats the same 64 images, so whole prompts can come from the cache: up to 97% of prompt tokens on Cosmos3-Super and 56% on Qwen3.8-27B. Traffic with new images will gain much less.
- `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1`, which AMD's guide suggests for high concurrency, crashes vLLM 0.34 at startup with both models.
- Two H100 runs of Qwen3.8-27B on different vLLM versions agree on only about 72% of fields, so its 73–77% figures here are within that noise.
- These runs cost about $8.30 (2 h 11 min of VM time). The run list is `benchmark/amd-instinct/tuning-runs.txt`.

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
  h100-modal/              modal_app.py for the H100 side
  amd-instinct/            run_amd.sh for a one-GPU ROCm VM, and cloud-init.sh to run it at first boot
  tools/compare_quality.py compares greedy outputs between backends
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

The `Deploy site` workflow builds `site/` and publishes it to the `gh-pages` branch (legacy GitHub Pages source) on every push to `main`.

## Caveats

- There was one run per backend, with one workload shape: a single image, 1,457 prompt tokens for Cosmos3-Super or 1,492 for Qwen3.8-27B, and 150 output tokens.
- Qwen3.8-27B has TPU v6e and MI325X results; its H100 comparison is pending.
- Quality is measured as agreement with H100 BF16, not accuracy against ground truth, and only covers the first 150 tokens of each report.
- The comparison is a four-chip TPU slice against one GPU, so cost per token is the fairer headline than raw speed.
- Prices are list prices on Nov 5, 2026 (AMD: Dec 26, 2026); Spot and Flex-start change often.
- Cosmos3-Super warm runs used `max-num-seqs 256` (Nov 5: 128) so that levels above 128 could run.
- Two replicas of two chips each could not run on v6e-4 with torch_tpu 0.2.0 and libtpu 0.0.50.

Test images come from Argoverse 2 (CC BY-NC-SA 4.0). The models are [nvidia/Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super) (OpenMDW-1.1) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
