import { Legend, LoadChart, ticksFor, type Series } from "@/components/charts"
import { DataTable, Disclosure, Notes, Section, Swatch } from "@/components/page"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ANSWER_TIMES, results, type BestSetup, type Level } from "@/data"
import { fmt } from "@/format"
import { MODELS } from "@/models"
import { COLORS, MODEL_IDS } from "@/setups"

const series = (tpu: keyof Level, amd: keyof Level, h100: keyof Level): Series<keyof Level>[] => [
  { key: tpu, name: "TPU v6e-4", color: COLORS.tpu },
  { key: amd, name: "MI325X", color: COLORS.amd },
  { key: h100, name: "H100", color: COLORS.h100 },
]

const METRICS = [
  { id: "tps", label: "Output tokens/s", unit: "tok/s", digits: 0, series: series("tpu", "amd", "h100") },
  { id: "ttft", label: "Median TTFT (s)", unit: "s", digits: 2, series: series("tpuTtft", "amdTtft", "h100Ttft") },
  { id: "tpot", label: "Time per token (ms)", unit: "ms", digits: 1, series: series("tpuTpot", "amdTpot", "h100Tpot") },
]

const ANSWER_GROUPS: { label: string; rows: { setup: BestSetup; name: string; color: string }[] }[] = [
  {
    label: "BF16",
    rows: [
      { setup: "tpu", name: "TPU v6e-4", color: COLORS.tpu },
      { setup: "amd", name: "MI325X", color: COLORS.amd },
      { setup: "h100", name: "H100", color: COLORS.h100 },
    ],
  },
  {
    label: "8-bit",
    rows: [
      { setup: "tpuInt8", name: "TPU v6e-4, INT8", color: COLORS.tpu },
      { setup: "amdFp8", name: "MI325X, FP8", color: COLORS.amd },
      { setup: "h100Fp8", name: "H100, FP8", color: COLORS.h100 },
    ],
  },
]

/** All three accelerators were measured up to 128 requests. */
const SHARED_MAX = 128

export function Load() {
  return (
    <Section
      id="load"
      title="The TPU scales best with concurrency; memory limits the H100"
      intro="BF16 results at 1 to 128 concurrent requests, using the initial settings of each accelerator. Peaks are lower than in the summary, which includes later tuning."
    >
      <Tabs defaultValue="tps" className="gap-6">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
          <Legend series={METRICS[0].series} />
          <TabsList className="max-w-full overflow-x-auto">
            {METRICS.map((m) => (
              <TabsTrigger key={m.id} value={m.id} className="px-2 text-[13px] sm:px-3 sm:text-sm">
                {m.label}
              </TabsTrigger>
            ))}
          </TabsList>
        </div>
        {METRICS.map((m) => {
          const shown = MODEL_IDS.map((id) => results[id].levels.filter((l) => l.concurrency <= SHARED_MAX))
          const top = Math.max(...shown.flat().flatMap((l) => m.series.map((s) => l[s.key] ?? 0)))
          return (
            <TabsContent key={m.id} value={m.id} className="grid gap-x-10 gap-y-8 lg:grid-cols-2">
              {MODEL_IDS.map((id, i) => (
                <figure key={id}>
                  <figcaption className="mb-2 font-medium">{MODELS[id].short}</figcaption>
                  <LoadChart levels={shown[i]} series={m.series} unit={m.unit} digits={m.digits} ticks={ticksFor(top)} />
                </figure>
              ))}
            </TabsContent>
          )
        })}
      </Tabs>

      <Notes
        items={[
          <>
            <strong>H100 (80 GB):</strong> about 24 Cosmos3-Super requests fit in memory at once. Beyond 32 concurrent requests, throughput is flat and
            requests queue, so median TTFT reaches 35 s at 128. For the smaller Qwen3.8-27B, about 82 requests fit.
          </>,
          <>
            <strong>MI325X (256 GB):</strong> memory is not a limit in this range. Prompt processing is, at about 8,000 tokens/s on Cosmos3-Super, so
            time per token rises with concurrency.
          </>,
          <>
            <strong>TPU v6e-4 (128 GB across four chips):</strong> about 124 Cosmos3-Super requests fit in memory. Throughput rises by a further 3% at 192
            concurrent requests on both models and falls at 256. In a repeat run on Jan 1, Qwen3.8-27B slowed to 934 tokens/s at 192 in BF16 and 957 in
            INT8. The cause is not known.
          </>,
        ]}
      />

      <div>
        <h3 className="mb-1 text-lg font-semibold">Throughput at a fixed answer time</h3>
        <p className="mb-4 max-w-3xl text-[15px] leading-relaxed text-muted-foreground">
          The highest output tokens/s at which the mean time for a complete 150-token answer stays within 5, 10 or 20 seconds. It uses the best settings
          measured for each accelerator, without speculative decoding.
        </p>
        <DataTable
          minWidth={620}
          spans={[["", 1], ...MODEL_IDS.map((m): [string, number] => [MODELS[m].short, ANSWER_TIMES.length])]}
          columns={[
            { label: "Mean answer time within" },
            ...MODEL_IDS.flatMap(() => ANSWER_TIMES.map((t) => ({ label: `${t} s`, numeric: true }))),
          ]}
          groups={ANSWER_GROUPS.map((g) => ({
            label: g.label,
            rows: g.rows.map((r) => ({
              key: r.setup,
              cells: [
                <span className="font-medium">
                  <Swatch color={r.color} />
                  {r.name}
                </span>,
                ...MODEL_IDS.flatMap((m) => ANSWER_TIMES.map((_, i) => fmt(results[m].fixedTime[r.setup]?.[i]))),
              ],
            })),
          }))}
        />
        <p className="mt-4 max-w-3xl text-sm leading-relaxed text-muted-foreground">
          Values between two measured loads are interpolated. Leaving out a measured load and predicting it this way is typically off by 1 to 4% and by up to
          15%, or up to 21% below 16 concurrent requests. Some tuned GPU settings were measured at too few loads to interpolate, such as the fastest MI325X FP8
          settings on Cosmos3-Super (1 and 256 requests only). Slower settings stand in for them, so those GPU values are conservative.
        </p>
      </div>

      <div>
        {MODEL_IDS.map((id) => (
          <Disclosure key={id} title={`${MODELS[id].short}: full results by concurrency`} hint="Throughput, TTFT and time per token">
            <DataTable
              minWidth={860}
              spans={[
                ["", 1],
                ["Output tokens/s", 5],
                ["Median TTFT, s (BF16)", 3],
                ["Median time per token, ms (BF16)", 3],
              ]}
              columns={[
                { label: "Concurrency" },
                ...["TPU", "MI325X", "H100", "MI325X FP8", "H100 FP8", "TPU", "MI325X", "H100", "TPU", "MI325X", "H100"].map((label) => ({
                  label,
                  numeric: true,
                })),
              ]}
              groups={[
                {
                  rows: results[id].levels.map((l) => ({
                    key: String(l.concurrency),
                    cells: [
                      l.concurrency,
                      ...[l.tpu, l.amd, l.h100, l.amdFp8, l.h100fp8].map((v) => fmt(v)),
                      ...[l.tpuTtft, l.amdTtft, l.h100Ttft].map((v) => fmt(v, 2)),
                      ...[l.tpuTpot, l.amdTpot, l.h100Tpot].map((v) => fmt(v, 1)),
                    ],
                  })),
                },
              ]}
            />
            <p className="text-sm text-muted-foreground">
              A dash means the setup was not tested. MI325X results use vLLM 0.34, except Cosmos3-Super in FP8, which uses 0.32.
            </p>
          </Disclosure>
        ))}
      </div>
    </Section>
  )
}
