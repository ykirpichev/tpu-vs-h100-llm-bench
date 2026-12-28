import { Legend, LoadChart, ticksFor, type Series } from "@/components/charts"
import { DataTable, Disclosure, Notes, Section } from "@/components/page"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { results, type Level } from "@/data"
import { fmt } from "@/format"
import { MODELS } from "@/models"
import { COLORS, MODEL_IDS } from "@/setups"

const series = (tpu: keyof Level, amd: keyof Level, h100: keyof Level): Series[] => [
  { key: tpu, name: "TPU v6e-4", color: COLORS.tpu },
  { key: amd, name: "MI325X", color: COLORS.amd },
  { key: h100, name: "H100", color: COLORS.h100 },
]

const METRICS = [
  { id: "tps", label: "Tokens per second", unit: "tok/s", digits: 0, series: series("tpu", "amd", "h100") },
  { id: "ttft", label: "First token (s)", unit: "s", digits: 2, series: series("tpuTtft", "amdTtft", "h100Ttft") },
  { id: "tpot", label: "Time per token (ms)", unit: "ms", digits: 1, series: series("tpuTpot", "amdTpot", "h100Tpot") },
]

/** All three accelerators were measured up to 128 requests. */
const SHARED_MAX = 128

export function Load() {
  return (
    <Section
      id="load"
      title="The TPU keeps speeding up under load; the H100 runs out of memory first"
      intro="All three in BF16 with their starting settings, before the batch size search, so the peaks here are lower than in the summary. The load is the number of requests kept running at once."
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
            <strong>H100, 80 GB:</strong> on Cosmos3-Super only about 24 requests fit in memory, so speed is flat after 32 and the wait for the first
            token reaches 35 s at 128. Qwen3.8-27B is smaller and about 82 fit.
          </>,
          <>
            <strong>MI325X, 256 GB:</strong> every request fits. The limit is how fast it processes prompts, about 8,000 tokens per second on
            Cosmos3-Super, so each running request slows down as more are added.
          </>,
          <>
            <strong>TPU v6e-4, 128 GB over four chips:</strong> about 124 Cosmos3-Super requests fit. Past 128, both models gain about 3% at 192
            requests and nothing at 256.
          </>,
        ]}
      />

      <div>
        {MODEL_IDS.map((id) => (
          <Disclosure key={id} title={`${MODELS[id].short}: all numbers by load`} hint="Speed, first token and time per token">
            <DataTable
              minWidth={860}
              spans={[
                ["", 1],
                ["Tokens per second", 5],
                ["First token, s (BF16)", 3],
                ["Time per token, ms (BF16)", 3],
              ]}
              columns={[
                { label: "Requests" },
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
              A dash means not run. Latencies are medians. MI325X FP8 on Cosmos3-Super ran on vLLM 0.32, the other MI325X runs on 0.34.
            </p>
          </Disclosure>
        ))}
      </div>
    </Section>
  )
}
