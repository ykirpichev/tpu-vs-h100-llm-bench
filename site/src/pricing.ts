/** List prices per hour used in the summary. The full list, with sources, is TIERS below. */
export const HOURLY = {
  tpuSpot: 2.525412,
  tpuOnDemand: 10.8,
  h100: 4.29,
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
    unit: "$0.63 per chip-hour",
    region: "us-east1",
    source: "https://cloud.google.com/spot-vms/pricing",
  },
  {
    id: "tpu-od",
    group: "tpu",
    label: "On-demand",
    hourly: HOURLY.tpuOnDemand,
    unit: "$2.70 per chip-hour",
    region: "us-east1",
    source: "https://cloud.google.com/tpu/pricing · SKU 446F-AA1E-245D",
  },
  {
    id: "tpu-flex",
    group: "tpu",
    label: "Flex-start (DWS)",
    hourly: 5.4,
    unit: "v6e-4 / h ($1.35 / chip-h)",
    region: "us-central1, us-east5 and others; not us-east1",
    source: "https://cloud.google.com/products/dws/pricing · Dynamic Workload Scheduler pricing",
    note: "$1.35 per chip-hour. Google announced a price update for Nov 2026.",
  },
  {
    id: "tpu-cud1y",
    group: "tpu",
    label: "1-year commitment",
    hourly: 7.56,
    unit: "v6e-4 / h ($1.89 / chip-h)",
    region: "us-east1, us-east5",
    source: "https://cloud.google.com/tpu/pricing (TPU pricing, Trillium, 1 year)",
    note: "Requires a commitment through Google Cloud sales.",
  },
  {
    id: "tpu-cud3y",
    group: "tpu",
    label: "3-year commitment",
    hourly: 4.88,
    unit: "v6e-4 / h ($1.22 / chip-h)",
    region: "us-east1, us-east5",
    source: "https://cloud.google.com/tpu/pricing (TPU pricing, Trillium, 3 years)",
    note: "Requires a commitment through Google Cloud sales.",
  },
  {
    id: "modal-gpu",
    group: "h100-modal",
    label: "GPU only",
    hourly: HOURLY.h100,
    unit: "One H100, without CPU or memory",
    region: "Modal",
    source: "https://modal.com/pricing",
  },
  {
    id: "modal-full",
    group: "h100-modal",
    label: "Full container",
    hourly: 6.07,
    unit: "One H100, 16 vCPU and 128 GiB of memory",
    region: "Modal",
    source: "Modal list prices for the container used in this study",
  },
  {
    id: "gcp-a3-od",
    group: "h100-gcp",
    label: "On-demand",
    hourly: 11.06125,
    unit: "Includes CPU, memory and local SSD.",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $88.49)",
    note: "Includes CPU, memory and local SSD.",
  },
  {
    id: "gcp-a3-spot",
    group: "h100-gcp",
    label: "Spot",
    hourly: 6.587557589,
    unit: "Includes CPU, memory and local SSD.",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $52.70 Spot)",
    note: "Spot prices change often.",
  },
  {
    id: "gcp-a3-1y",
    group: "h100-gcp",
    label: "1-year commitment",
    hourly: 7.672959279,
    unit: "Includes CPU, memory and local SSD.",
    region: "us-central1",
    source: "https://cloud.google.com/products/compute/pricing/accelerator-optimized (Machine at $61.38)",
  },
  {
    id: "gcp-a3-3y",
    group: "h100-gcp",
    label: "3-year commitment",
    hourly: 4.858047899,
    unit: "Includes CPU, memory and local SSD.",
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
    source: "DigitalOcean API, size gpu-mi325x1-256gb",
    note: "Includes CPU, memory and local disk.",
  },
]

export function perMillion(hourly: number, tokPerSec: number): number {
  return Math.round((hourly / (tokPerSec * 3600)) * 1e6 * 100) / 100
}

/** Study spend estimates from driver logs / result wall times × list prices. */
export const STUDY_SPEND = {
  cosmosTpu: { usd: 3.4, label: "≈ $3.40", detail: "TPU Spot: Cosmos3-Super, all attempts (Nov 5)" },
  qwenTpu: {
    usd: 1.31,
    label: "≈ $1.31",
    detail: "TPU Spot: Qwen3.8-27B, 29 minutes (Nov 5)",
  },
  h100Modal: {
    usd: 2.03,
    label: "≈ $2.03",
    detail:
      "H100 on Modal: Cosmos3-Super in BF16 and FP8, excluding the weight download (Nov 5)",
  },
  warmReruns: {
    usd: 7.0,
    label: "≈ $7.00",
    detail: "TPU Spot: repeat runs of both models on a warm server, 156 minutes (Dec 19)",
  },
  h100Warm: {
    usd: 5.5,
    label: "≈ $5.50",
    detail: "H100 on Modal: repeat runs of Cosmos3-Super, 57 minutes (Dec 20)",
  },
  amd: {
    usd: 37.8,
    label: "≈ $37.80",
    detail: "MI325X on DigitalOcean: five virtual machines for all runs and tuning (Dec 26 to 31)",
  },
  h100Tuning: {
    usd: 16.47,
    label: "≈ $16.50",
    detail: "H100 on Modal: Qwen3.8-27B, tuning and batch size search, 172 minutes (Dec 26)",
  },
  followUp: {
    usd: 23.0,
    label: "≈ $23.00",
    detail: "Speculative decoding and per-channel FP8: H100 on Modal, 111 minutes, MI325X, 60 minutes, and TPU Spot, about 165 minutes (Dec 31 and Jan 1)",
  },
  tpuInt8: {
    usd: 6.04,
    label: "≈ $6.00",
    detail: "INT8 and BF16 comparison on TPU Spot, 143 minutes (Jan 1)",
  },
  total: { usd: 102.55, label: "≈ $102.50", detail: "Sum of the estimates above; labeled estimate, not a billing export" },
} as const
