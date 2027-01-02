import { Bars } from "@/components/charts"
import { DataTable, Notes, Stacked, Swatch } from "@/components/page"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { fmt, fmtMoney, fmtSeconds } from "@/format"
import { MODELS } from "@/models"
import { BF16_ROWS, EIGHT_BIT_ROWS, MODEL_IDS, bestCost, bestOf, type ModelId, type Row } from "@/setups"

const GROUPS = [
  { label: "BF16 (16-bit), all three accelerators", rows: BF16_ROWS },
  { label: "8-bit: INT8 on the TPU, FP8 on the GPUs", rows: EIGHT_BIT_ROWS },
]
const ALL = GROUPS.flatMap((g) => g.rows)

type Metric = "cost" | "speed"

function valueOf(metric: Metric, model: ModelId, row: Row) {
  return metric === "cost" ? bestCost(model, row) : bestOf(model, row.setup)?.tps
}

function Panels({ metric }: { metric: Metric }) {
  const max = Math.max(...MODEL_IDS.flatMap((m) => ALL.map((r) => valueOf(metric, m, r) ?? 0)))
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
                .filter((r) => metric === "cost" || !r.key.endsWith("-od"))
                .flatMap((r) => {
                  const b = bestOf(m, r.setup)
                  const value = valueOf(metric, m, r)
                  if (!b || value === undefined) return []
                  return {
                    row: metric === "cost" ? r : { ...r, detail: r.name.startsWith("TPU") ? "4 chips" : "1 GPU" },
                    value,
                    title: `${fmt(b.tps)} tok/s at ${b.at} concurrent requests, ${fmt(b.tokens)}-token batch, $${r.hourly.toFixed(2)}/h`,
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
  const [tpu, tpuOnDemand, amd, h100] = BF16_ROWS
  const [tpuInt8, , amdFp8, h100Fp8] = EIGHT_BIT_ROWS
  const cost = (m: ModelId, r: Row) => fmtMoney(bestCost(m, r))
  return (
    <section id="results" className="scroll-mt-16 pt-12 pb-12 sm:pt-16 sm:pb-16">
      <span id="tldr" />
      <h1 className="max-w-4xl text-3xl font-semibold tracking-tight text-balance sm:text-[2.75rem] sm:leading-[1.1]">
        Serving vision-language models on TPU v6e-4, NVIDIA H100 and AMD MI325X
      </h1>
      <p className="mt-5 max-w-3xl text-lg leading-relaxed text-pretty">
        This study measures the throughput, latency and cost of two vision-language models, Cosmos3-Super (33B) and Qwen3.8-27B, on a four-chip Google
        Cloud TPU v6e-4, one NVIDIA H100 and one AMD Instinct MI325X. All three run vLLM. Each request combines one image with a fixed text prompt and
        generates 150 tokens.
      </p>
      <p className="mt-3 text-sm text-muted-foreground">Results last updated Jan 1, 2027</p>

      <h2 className="mt-10 text-xl font-semibold">Key findings</h2>
      <ul className="mt-3 max-w-3xl list-disc space-y-2.5 pl-5 text-base leading-relaxed text-pretty marker:text-neutral-400 [&_strong]:font-semibold">
        <li>
          <strong>The TPU at Spot prices has the lowest cost:</strong> {cost("cosmos3", tpu)} per million output tokens on Cosmos3-Super and{" "}
          {cost("qwen38", tpu)} on Qwen3.8-27B. Google can reclaim Spot capacity at any time. At on-demand prices the TPU costs{" "}
          {cost("cosmos3", tpuOnDemand)} and {cost("qwen38", tpuOnDemand)}, more than the MI325X on both models.
        </li>
        <li>
          <strong>The MI325X costs less per token than the H100 on both models.</strong> In BF16 it costs {cost("cosmos3", amd)} against{" "}
          {cost("cosmos3", h100)} on Cosmos3-Super and {cost("qwen38", amd)} against {cost("qwen38", h100)} on Qwen3.8-27B.
        </li>
        <li>
          <strong>FP8 lowers GPU cost further, with a change in output.</strong> The MI325X reaches {cost("cosmos3", amdFp8)} and{" "}
          {cost("qwen38", amdFp8)}, and the H100 {cost("cosmos3", h100Fp8)} and {cost("qwen38", h100Fp8)}. FP8 outputs match the H100 BF16 reference
          less often, and both GPUs use the same FP8 method on Qwen3.8-27B.
        </li>
        <li>
          <strong>INT8 speeds up the TPU on Qwen3.8-27B, mostly at light load.</strong> Throughput rises by 76% for a single request and by 11% at 128
          concurrent requests, which lowers the Spot cost to {cost("qwen38", tpuInt8)}. As with FP8 on the GPUs, outputs change. Cosmos3-Super has no
          8-bit TPU result.
        </li>
        <li>
          <strong>Speculative decoding speeds up light loads, not peak throughput.</strong> On Qwen3.8-27B it is 2 to 2.4 times faster for a single
          request on the GPUs and 1.6 times faster on the TPU. At 256 concurrent requests the GPUs stay within 5%, and the TPU is 28% slower. The results
          above have it off. See the{" "}
          <a href={`${import.meta.env.BASE_URL}speculative-decoding/`} className="underline decoration-neutral-300 underline-offset-4 hover:decoration-current">
            follow-up study
          </a>
          .
        </li>
      </ul>

      <Tabs defaultValue="cost" className="mt-10 gap-6">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
          <h2 className="text-xl font-semibold">Best measured result per accelerator</h2>
          <TabsList>
            <TabsTrigger value="cost" className="px-3">
              Cost per 1M output tokens
            </TabsTrigger>
            <TabsTrigger value="speed" className="px-3">
              Output tokens/s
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
            { label: "Accelerator and hourly price", className: "w-52" },
            ...MODEL_IDS.flatMap(() => [
              { label: "Output tokens/s", numeric: true },
              { label: "Cost per 1M", numeric: true },
              { label: "Median TTFT", numeric: true },
            ]),
          ]}
          groups={GROUPS.map((g) => ({
            label: g.label,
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
                    <Stacked main={fmt(b?.tps)} sub={b && `${fmt(b.at)} concurrent`} />,
                    <span className="font-semibold">{cost(m, r)}</span>,
                    fmtSeconds(b?.ttft),
                  ]
                }),
              ],
            })),
          }))}
        />
        <p className="max-w-3xl text-sm leading-relaxed text-muted-foreground">
          Each row shows the highest throughput measured at any batch size and concurrency (the number of requests in progress at once). TTFT is the
          time to first token. A dash means that there is no result. A lower concurrency gives a shorter TTFT in most setups, at lower throughput.
        </p>
        <div>
          <h3 className="mb-3 text-lg font-semibold">Limits of the comparison</h3>
          <Notes
            items={[
              <>
                <strong>Tuning effort differs.</strong> We searched for the best batch size on both GPUs. On the TPU we tested only 4,096 and 8,192 tokens on
                Qwen3.8-27B and 4,096 on Cosmos3-Super, so its results may be conservative. On Qwen3.8-27B, the best FP8 result on each GPU uses per-channel quantization on vLLM 0.36. On Cosmos3-Super, per-channel FP8 did not
                make the H100 faster, so its best result uses per-tensor FP8 on vLLM 0.34. The MI325X also uses AMD's optimized FP8 matrix multiply, which
                needs a small patch.
              </>,
              <>
                <strong>8-bit on the TPU was tested less.</strong> INT8 on Qwen3.8-27B comes from one server configuration. Converting the BF16 weights to FP8 at
                load ran out of TPU memory at startup on both models. The INT8 run started from the published FP8 checkpoint of Qwen3.8-27B, and we had no
                equivalent for Cosmos3-Super.
              </>,
              <>
                <strong>Maximum concurrency differs.</strong> The TPU was tested up to 256 concurrent requests, the H100 up to 512 on Qwen3.8-27B, and the
                MI325X up to 1,024. The H100 gains less than 1% from 256 to 512 because the extra requests queue, so its median TTFT there is 31 to 64 s. At
                256 on Qwen3.8-27B, the MI325X reaches 917 tokens/s in BF16 and 1,438 in FP8, against 913 and 1,326 on the H100.
              </>,
              <>
                <strong>Prices cover different things.</strong> The H100 price is Modal's rate for the GPU alone. The MI325X price includes the whole
                virtual machine, and the TPU price covers four chips.
              </>,
            ]}
          />
        </div>
      </div>
    </section>
  )
}
