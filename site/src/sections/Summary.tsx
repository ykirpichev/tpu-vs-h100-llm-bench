import { Bars } from "@/components/charts"
import { DataTable, Notes, Stacked, Swatch } from "@/components/page"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { fmt, fmtMoney, fmtSeconds } from "@/format"
import { MODELS } from "@/models"
import { BF16_ROWS, FP8_ROWS, MODEL_IDS, bestCost, bestOf, type ModelId, type Row } from "@/setups"

const GROUPS = [
  { label: "BF16, the same precision on all three", rows: BF16_ROWS },
  { label: "FP8, faster but changes more of the output (GPUs only)", rows: FP8_ROWS },
]
const ALL = GROUPS.flatMap((g) => g.rows)

type Metric = "cost" | "speed"

function valueOf(metric: Metric, model: ModelId, row: Row) {
  return metric === "cost" ? bestCost(model, row) : bestOf(model, row.setup).tps
}

function Panels({ metric }: { metric: Metric }) {
  const max = Math.max(...MODEL_IDS.flatMap((m) => ALL.map((r) => valueOf(metric, m, r))))
  const format = metric === "cost" ? fmtMoney : (v: number) => fmt(v)
  return (
    <div className="grid gap-x-12 gap-y-10 lg:grid-cols-2">
      {MODEL_IDS.map((m) => (
        <div key={m}>
          <h3 className="mb-4 border-b pb-2 text-lg font-semibold">{MODELS[m].short}</h3>
          <Bars
            max={max}
            format={format}
            groups={GROUPS.map((g) => ({
              label: g.label,
              // Speed does not depend on the price, so the TPU gets one bar there.
              bars: g.rows
                .filter((r) => metric === "cost" || r.key !== "tpu-od")
                .map((r) => {
                  const b = bestOf(m, r.setup)
                  return {
                    row: metric === "cost" ? r : { ...r, detail: r.setup === "tpu" ? "4 chips" : "1 GPU" },
                    value: valueOf(metric, m, r),
                    title: `${fmt(b.tps)} tok/s at ${b.at} requests, ${fmt(b.tokens)}-token batch, $${r.hourly.toFixed(2)}/h`,
                  }
                }),
            }))}
          />
        </div>
      ))}
    </div>
  )
}

export function Summary() {
  const [tpu, amd, h100] = [BF16_ROWS[0], BF16_ROWS[2], BF16_ROWS[3]]
  const cost = (m: ModelId, r: Row) => fmtMoney(bestCost(m, r))
  return (
    <section id="results" className="scroll-mt-16 pt-12 pb-12 sm:pt-16 sm:pb-16">
      <span id="tldr" />
      <h1 className="max-w-4xl text-3xl font-semibold tracking-tight text-balance sm:text-[2.75rem] sm:leading-[1.1]">
        TPU v6e-4 vs NVIDIA H100 vs AMD MI325X for serving vision-language models
      </h1>
      <div className="mt-5 max-w-3xl space-y-3 text-lg leading-relaxed text-pretty">
        <p>
          The TPU at Spot prices is the cheapest way to serve both models: {cost("cosmos3", tpu)} per million output tokens on Cosmos3-Super and{" "}
          {cost("qwen38", tpu)} on Qwen3.8-27B. Spot capacity can be reclaimed at any time, and at on-demand prices that advantage is gone.
        </p>
        <p>
          Between the GPUs, the MI325X is cheaper on both models in BF16: {cost("cosmos3", amd)} against {cost("cosmos3", h100)} on Cosmos3-Super, and{" "}
          {cost("qwen38", amd)} against {cost("qwen38", h100)} on Qwen3.8-27B, where the speed gap is small. It is also cheaper on both in FP8, where it had more tuning.
        </p>
      </div>

      <Tabs defaultValue="cost" className="mt-10 gap-6">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
          <h2 className="text-base font-medium">Best result of each accelerator, any batch size and load</h2>
          <TabsList>
            <TabsTrigger value="cost" className="px-3">
              Cost per 1M tokens
            </TabsTrigger>
            <TabsTrigger value="speed" className="px-3">
              Tokens per second
            </TabsTrigger>
          </TabsList>
        </div>
        <TabsContent value="cost">
          <Panels metric="cost" />
        </TabsContent>
        <TabsContent value="speed">
          <Panels metric="speed" />
        </TabsContent>
      </Tabs>

      <div className="mt-12 space-y-6">
        <DataTable
          minWidth={760}
          spans={[["", 1], ...MODEL_IDS.map((m): [string, number] => [MODELS[m].short, 3])]}
          columns={[
            { label: "Setup and price per hour", className: "w-52" },
            ...MODEL_IDS.flatMap(() => [
              { label: "Tokens/s", numeric: true },
              { label: "Cost per 1M", numeric: true },
              { label: "First token", numeric: true },
            ]),
          ]}
          groups={GROUPS.map((g) => ({
            label: g.label.split(",")[0],
            rows: g.rows.map((r) => ({
              key: r.key,
              cells: [
                <Stacked
                  main={
                    <span className="font-medium">
                      <Swatch color={r.color} />
                      {r.name}
                    </span>
                  }
                  sub={`$${r.hourly.toFixed(2)}/h ${r.detail}`}
                />,
                ...MODEL_IDS.flatMap((m) => {
                  const b = bestOf(m, r.setup)
                  return [
                    <Stacked main={fmt(b.tps)} sub={`${fmt(b.at)} requests`} />,
                    <span className="font-semibold">{cost(m, r)}</span>,
                    fmtSeconds(b.ttft),
                  ]
                }),
              ],
            })),
          }))}
        />
        <Notes
          items={[
            <>
              <strong>The TPU had no batch size search.</strong> We tried several batch sizes and up to 1,024 requests at once on the MI325X, and up to
              256 on the H100. The TPU ran one batch size with up to 256 requests, so it may have some speed left.
            </>,
            <>
              <strong>The H100 had less tuning in FP8.</strong> Its FP8 rows use per-tensor FP8 on vLLM 0.34. The MI325X rows use per-channel FP8 on
              vLLM 0.36, which we did not try on the H100.
            </>,
            <>
              <strong>The H100 ran at most 256 requests at once,</strong> and the MI325X peaks on Qwen3.8-27B are at 512. At 256 requests the MI325X gives
              917 tok/s in BF16 and 1,438 in FP8, against 845 and 1,192 on the H100.
            </>,
            <>
              <strong>"First token"</strong> is the median wait before the answer starts. The fastest setting is not always the one to use.
            </>,
            <>
              <strong>Prices are not quite like for like.</strong> The H100 price is Modal's GPU-only rate. The MI325X price covers the whole VM, and the
              TPU price covers four chips.
            </>,
          ]}
        />
      </div>
    </section>
  )
}
