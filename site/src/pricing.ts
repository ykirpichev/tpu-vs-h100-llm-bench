/** List prices per hour used in the summary. The full list, with sources, is TIERS below. */
export const HOURLY = {
  tpuSpot: 2.684448,
  tpuOnDemand: 10.8,
  h100: 3.949,
  mi325x: 3.8,
}

export type PriceTier = {
  id: string
  group: "tpu" | "h100-modal" | "h100-gcp" | "amd"
  label: string
  hourly: number
  unit: string
  region: string
  source: string
  note?: string
}

/** Per v6e-4 (4 chips) or per 1x H100 where noted. */
export const TIERS: PriceTier[] = [
  {
    id: "tpu-spot",
    group: "tpu",
    label: "Spot",
    hourly: HOURLY.tpuSpot,
    unit: "v6e-4 / h ($0.671112 / chip-h)",
    region: "us-east1 (Americas Spot SKU)",
    source: "https://cloud.google.com/tpu/pricing · Cloud Billing catalog SKU 9A7C-D787-1EFD",
  },
  {
    id: "tpu-od",
    group: "tpu",
    label: "On-demand",
    hourly: HOURLY.tpuOnDemand,
    unit: "v6e-4 / h ($2.70 / chip-h)",
    region: "us-east1",
    source: "https://cloud.google.com/tpu/pricing · SKU 446F-AA1E-245D",
  },
  {
    id: "tpu-flex",
    group: "tpu",
    label: "Flex-start (DWS)",
    hourly: 5.4,
    unit: "v6e-4 / h ($1.35 / chip-h)",
    region: "SKU regions (e.g. us-central1, us-east5); no Flex-start SKU in us-east1",
    source: "https://cloud.google.com/products/dws/pricing · DWS Defined Duration V6e",
    note: "List = account price on 2026-11-05. Google flagged Flex-start prices for a Nov 2026 update.",
  },
  {
    id: "tpu-cud1y",
    group: "tpu",
    label: "1-year CUD",
    hourly: 7.56,
    unit: "v6e-4 / h ($1.89 / chip-h)",
    region: "us-east1 / us-east5",
    source: "https://cloud.google.com/tpu/pricing (1-year Commitment column, Trillium)",
    note: "Requires a commitment via Cloud Sales / reservations; not used in this study.",
  },
  {
    id: "tpu-cud3y",
    group: "tpu",
    label: "3-year CUD",
    hourly: 4.88,
    unit: "v6e-4 / h ($1.22 / chip-h)",
    region: "us-east1 / us-east5",
    source: "https://cloud.google.com/tpu/pricing (3-year Commitment column, Trillium)",
    note: "Requires a commitment via Cloud Sales / reservations; not used in this study.",
  },
  {
    id: "modal-gpu",
    group: "h100-modal",
    label: "GPU only",
    hourly: HOURLY.h100,
    unit: "1x H100 / h",
    region: "Modal",
    source: "Modal H100 list price used in this study's H100 runs",
  },
  {
    id: "modal-full",
    group: "h100-modal",
    label: "Container as run",
    hourly: 5.73,
    unit: "1x H100 + 16 vCPU + 128 GiB / h",
    region: "Modal",
    source: "Modal container as configured for the Cosmos3-Super H100 sweeps",
  },
  {
    id: "gcp-a3-od",
    group: "h100-gcp",
    label: "On-demand",
    hourly: 11.06125,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $88.49)",
    note: "Full machine price includes vCPU, memory, and Local SSD, allocated per GPU.",
  },
  {
    id: "gcp-a3-spot",
    group: "h100-gcp",
    label: "Spot",
    hourly: 6.587557589,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $52.70 Spot)",
    note: "Spot prices change; figure is the public list on 2026-11-05.",
  },
  {
    id: "gcp-a3-1y",
    group: "h100-gcp",
    label: "1-year CUD",
    hourly: 7.672959279,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $61.38)",
  },
  {
    id: "gcp-a3-3y",
    group: "h100-gcp",
    label: "3-year CUD",
    hourly: 4.858047899,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $38.86)",
  },
  {
    id: "do-mi325x",
    group: "amd",
    label: "On-demand",
    hourly: HOURLY.mi325x,
    unit: "1x MI325X VM / h (20 vCPU, 160 GB RAM)",
    region: "nyc2, tor1",
    source: "DigitalOcean API size gpu-mi325x1-256gb, read Dec 26, 2026",
    note: "Whole VM price, including CPU, memory and local disk.",
  },
]

export function perMillion(hourly: number, tokPerSec: number): number {
  return Math.round((hourly / (tokPerSec * 3600)) * 1e6 * 100) / 100
}

/** Study spend estimates from driver logs / result wall times × list prices. */
export const STUDY_SPEND = {
  cosmosTpu: { usd: 3.4, label: "≈ $3.40", detail: "Cosmos3-Super Spot v6e-4, all attempts (site estimate)" },
  qwenTpu: {
    usd: 1.31,
    label: "≈ $1.31",
    detail: "Qwen3.8-27B GKE Spot pod ≈29 min × $2.684/h (driver log 18:20–18:49)",
  },
  h100Modal: {
    usd: 2.03,
    label: "≈ $2.03",
    detail:
      "Cosmos3 H100 BF16+FP8 active time (server_ready + sweep walls) × Modal $5.73/h container; excludes weight download",
  },
  warmReruns: {
    usd: 7.0,
    label: "≈ $7.00",
    detail: "Dec 19 warm re-runs of both models, the 2-replica debugging and the concurrency 192/256 runs: ≈156 min of Spot v6e-4",
  },
  h100Warm: {
    usd: 5.5,
    label: "≈ $5.50",
    detail: "Dec 20 H100 warm re-runs on Modal (BF16 v0.32, BF16 v0.34, FP8): ≈57 container-minutes × $5.73/h",
  },
  amd: {
    usd: 37.8,
    label: "≈ $37.80",
    detail: "Dec 26 to 31 MI325X VMs on DigitalOcean, five in all: main runs, checks, batch size search and FP8 tuning, × $3.80/h",
  },
  h100Tuning: {
    usd: 16.47,
    label: "≈ $16.50",
    detail: "Dec 26 Qwen3.8-27B baseline, H100 tuning and batch size search on Modal: ≈172 container-minutes × $5.73/h",
  },
  total: { usd: 73.51, label: "≈ $73.50", detail: "Sum of the estimates above; labeled estimate, not a billing export" },
} as const
