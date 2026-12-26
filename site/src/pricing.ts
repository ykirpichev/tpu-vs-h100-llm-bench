/** List prices as of Nov 5, 2026. $/1M uses each model's measured peak output tok/s. */

export type PeakKey = "cosmosTpu" | "cosmosTpuNov5" | "cosmosH100" | "cosmosFp8" | "qwenTpu" | "qwenTpuNov5" | "cosmosAmd" | "cosmosAmdFp8" | "qwenAmd" | "qwenH100" | "qwenFp8"

/** Warm sweeps, concurrency 1–128: TPU on vLLM TorchTPU 0.34.0 (Dec 19, 2026), H100 on vLLM 0.32.0 (Dec 20; Qwen on 0.34.0, Dec 26), MI325X on vLLM 0.34.0 (Dec 26; FP8 on 0.32.0). *Nov5 = first published TPU sweep. */
export const PEAKS: Record<PeakKey, number> = {
  cosmosTpu: 1250.208,
  cosmosTpuNov5: 828.434,
  cosmosH100: 446.01,
  cosmosFp8: 951.025,
  qwenTpu: 1474.122,
  qwenTpuNov5: 644.426,
  cosmosAmd: 643.608,
  cosmosAmdFp8: 903.571,
  qwenAmd: 736.819,
  qwenH100: 815.476,
  qwenFp8: 1138.257,
}

export type PriceTier = {
  id: string
  group: "tpu" | "h100-modal" | "h100-gcp" | "amd"
  label: string
  hourly: number
  unit: string
  region: string
  source: string
  verified: boolean
  note?: string
}

/** Per v6e-4 (4 chips) or per 1x H100 where noted. */
export const TIERS: PriceTier[] = [
  {
    id: "tpu-spot",
    group: "tpu",
    label: "TPU v6e Spot",
    hourly: 2.684448,
    unit: "v6e-4 / h ($0.671112 / chip-h)",
    region: "us-east1 (Americas Spot SKU)",
    source: "https://cloud.google.com/tpu/pricing · Cloud Billing catalog SKU 9A7C-D787-1EFD",
    verified: true,
  },
  {
    id: "tpu-od",
    group: "tpu",
    label: "TPU v6e on-demand",
    hourly: 10.8,
    unit: "v6e-4 / h ($2.70 / chip-h)",
    region: "us-east1",
    source: "https://cloud.google.com/tpu/pricing · SKU 446F-AA1E-245D",
    verified: true,
  },
  {
    id: "tpu-flex",
    group: "tpu",
    label: "TPU v6e Flex-start (DWS)",
    hourly: 5.4,
    unit: "v6e-4 / h ($1.35 / chip-h)",
    region: "SKU regions (e.g. us-central1, us-east5); no Flex-start SKU in us-east1",
    source: "https://cloud.google.com/products/dws/pricing · DWS Defined Duration V6e",
    verified: true,
    note: "List = account price on 2026-11-05. Google flagged Flex-start prices for a Nov 2026 update.",
  },
  {
    id: "tpu-cud1y",
    group: "tpu",
    label: "TPU v6e 1-year CUD",
    hourly: 7.56,
    unit: "v6e-4 / h ($1.89 / chip-h)",
    region: "us-east1 / us-east5",
    source: "https://cloud.google.com/tpu/pricing (1-year Commitment column, Trillium)",
    verified: true,
    note: "Requires a commitment via Cloud Sales / reservations; not used in this study.",
  },
  {
    id: "tpu-cud3y",
    group: "tpu",
    label: "TPU v6e 3-year CUD",
    hourly: 4.88,
    unit: "v6e-4 / h ($1.22 / chip-h)",
    region: "us-east1 / us-east5",
    source: "https://cloud.google.com/tpu/pricing (3-year Commitment column, Trillium)",
    verified: true,
    note: "Requires a commitment via Cloud Sales / reservations; not used in this study.",
  },
  {
    id: "modal-gpu",
    group: "h100-modal",
    label: "H100 Modal (GPU only)",
    hourly: 3.949,
    unit: "1x H100 / h",
    region: "Modal",
    source: "Modal H100 list price used in this study's H100 runs",
    verified: true,
  },
  {
    id: "modal-full",
    group: "h100-modal",
    label: "H100 Modal (as run)",
    hourly: 5.73,
    unit: "1x H100 + 16 vCPU + 128 GiB / h",
    region: "Modal",
    source: "Modal container as configured for the Cosmos3-Super H100 sweeps",
    verified: true,
  },
  {
    id: "gcp-a3-od",
    group: "h100-gcp",
    label: "GCP A3 High H100 on-demand",
    hourly: 11.06125,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized ($88.490000119 / 8)",
    verified: true,
    note: "Full machine price includes vCPU, memory, and Local SSD, allocated per GPU.",
  },
  {
    id: "gcp-a3-spot",
    group: "h100-gcp",
    label: "GCP A3 High H100 Spot",
    hourly: 6.587557589,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Spot $52.700460712 / 8)",
    verified: true,
    note: "Spot prices change; figure is the public list on 2026-11-05.",
  },
  {
    id: "gcp-a3-1y",
    group: "h100-gcp",
    label: "GCP A3 High H100 1-year CUD",
    hourly: 7.672959279,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized ($61.383674231 / 8)",
    verified: true,
  },
  {
    id: "gcp-a3-3y",
    group: "h100-gcp",
    label: "GCP A3 High H100 3-year CUD",
    hourly: 4.858047899,
    unit: "per GPU-h (a3-highgpu-8g / 8)",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized ($38.864383195 / 8)",
    verified: true,
  },
  {
    id: "do-mi325x",
    group: "amd",
    label: "MI325X DigitalOcean on-demand (as run)",
    hourly: 3.8,
    unit: "1x MI325X VM / h (20 vCPU, 160 GB RAM)",
    region: "nyc2, tor1",
    source: "DigitalOcean API size gpu-mi325x1-256gb, read Dec 26, 2026",
    verified: true,
    note: "Whole VM price, including CPU, memory and local disk.",
  },
]

export function perMillion(hourly: number, tokPerSec: number): number {
  return Math.round((hourly / (tokPerSec * 3600)) * 1e6 * 100) / 100
}

export function fmtMoney(n: number, digits = 2): string {
  return `$${n.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })}`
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
    usd: 24.1,
    label: "≈ $24.10",
    detail: "Dec 26 MI325X VMs on DigitalOcean, main runs, checks, tuning and batch size search: 6 h 21 min × $3.80/h",
  },
  h100Tuning: {
    usd: 16.47,
    label: "≈ $16.50",
    detail: "Dec 26 Qwen3.8-27B baseline, H100 tuning and batch size search on Modal: ≈172 container-minutes × $5.73/h",
  },
  total: { usd: 59.81, label: "≈ $59.80", detail: "Sum of the estimates above; labeled estimate, not a billing export" },
} as const
