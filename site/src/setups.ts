import { results, type Best, type BestSetup, type Setup } from "@/data"
import { HOURLY, perMillion } from "@/pricing"

export type ModelId = keyof typeof results

export const MODEL_IDS: ModelId[] = ["cosmos3", "qwen38"]

/** One color per accelerator, used everywhere on the page. 8-bit keeps the color of its accelerator. Checked for color blindness. */
export const COLORS = { tpu: "#257de0", amd: "#f47230", h100: "#00b894" }

export type Row = { key: string; setup: BestSetup; name: string; detail: string; color: string; hourly: number }

/** The TPU appears twice because its Spot and on-demand prices are four times apart. */
export const BF16_ROWS: Row[] = [
  { key: "tpu-spot", setup: "tpu", name: "TPU v6e-4", detail: "Spot", color: COLORS.tpu, hourly: HOURLY.tpuSpot },
  { key: "tpu-od", setup: "tpu", name: "TPU v6e-4", detail: "on-demand", color: COLORS.tpu, hourly: HOURLY.tpuOnDemand },
  { key: "amd", setup: "amd", name: "MI325X", detail: "on-demand", color: COLORS.amd, hourly: HOURLY.mi325x },
  { key: "h100", setup: "h100", name: "H100", detail: "on-demand", color: COLORS.h100, hourly: HOURLY.h100 },
]

/** 8-bit: INT8 on the TPU, FP8 on the GPUs. */
export const EIGHT_BIT_ROWS: Row[] = [
  { key: "tpuInt8-spot", setup: "tpuInt8", name: "TPU v6e-4", detail: "Spot", color: COLORS.tpu, hourly: HOURLY.tpuSpot },
  { key: "tpuInt8-od", setup: "tpuInt8", name: "TPU v6e-4", detail: "on-demand", color: COLORS.tpu, hourly: HOURLY.tpuOnDemand },
  { key: "amdFp8", setup: "amdFp8", name: "MI325X", detail: "on-demand", color: COLORS.amd, hourly: HOURLY.mi325x },
  { key: "h100Fp8", setup: "h100Fp8", name: "H100", detail: "on-demand", color: COLORS.h100, hourly: HOURLY.h100 },
]

/** Undefined only for INT8 on the TPU, which has no Cosmos3-Super result. */
export function bestOf(model: ModelId, setup: Setup): Best
export function bestOf(model: ModelId, setup: BestSetup): Best | undefined
export function bestOf(model: ModelId, setup: BestSetup): Best | undefined {
  return results[model].best[setup]
}

export function bestCost(model: ModelId, row: Row): number | undefined {
  const best = bestOf(model, row.setup)
  return best && perMillion(row.hourly, best.tps)
}
