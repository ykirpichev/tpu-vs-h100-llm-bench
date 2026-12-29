import { results, type Setup } from "@/data"
import { HOURLY, perMillion } from "@/pricing"

export type ModelId = keyof typeof results

export const MODEL_IDS: ModelId[] = ["cosmos3", "qwen38"]

/** One color per accelerator, used everywhere on the page. FP8 keeps the color of its GPU. Checked for color blindness. */
export const COLORS = { tpu: "#257de0", amd: "#f47230", h100: "#00b894" }

export type Row = { key: string; setup: Setup; name: string; detail: string; color: string; hourly: number }

/** The TPU appears twice because its Spot and on-demand prices are four times apart. */
export const BF16_ROWS: Row[] = [
  { key: "tpu-spot", setup: "tpu", name: "TPU v6e-4", detail: "Spot", color: COLORS.tpu, hourly: HOURLY.tpuSpot },
  { key: "tpu-od", setup: "tpu", name: "TPU v6e-4", detail: "on-demand", color: COLORS.tpu, hourly: HOURLY.tpuOnDemand },
  { key: "amd", setup: "amd", name: "MI325X", detail: "on-demand", color: COLORS.amd, hourly: HOURLY.mi325x },
  { key: "h100", setup: "h100", name: "H100", detail: "on-demand", color: COLORS.h100, hourly: HOURLY.h100 },
]

export const FP8_ROWS: Row[] = [
  { key: "amdFp8", setup: "amdFp8", name: "MI325X", detail: "on-demand", color: COLORS.amd, hourly: HOURLY.mi325x },
  { key: "h100Fp8", setup: "h100Fp8", name: "H100", detail: "on-demand", color: COLORS.h100, hourly: HOURLY.h100 },
]

export function bestOf(model: ModelId, setup: Setup) {
  return results[model].best[setup]
}

export function bestCost(model: ModelId, row: Row): number {
  return perMillion(row.hourly, bestOf(model, row.setup).tps)
}
