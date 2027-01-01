import { ArrowLeft } from "lucide-react"

import { Legend, LoadChart, ticksFor, type Series } from "@/components/charts"
import { Code, DataTable, Ext, Notes, Section, Swatch } from "@/components/page"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { REPO_URL } from "@/config"
import { specRuns, type SpecRun } from "@/data"
import { fmt, fmtSeconds, fmtShare } from "@/format"
import { COLORS } from "@/setups"

const LEVELS = [1, 16, 128, 256]
const DRAFTS = [0, 1, 3]
const NAMES: Record<SpecRun["gpu"], string> = { tpu: "TPU v6e-4", amd: "MI325X", h100: "H100" }
const PRECISIONS = [
  { id: "bf16", label: "BF16" },
  { id: "fp8", label: "FP8" },
] as const
const GPUS = (["tpu", "amd", "h100"] as const).filter((g) => specRuns.some((r) => r.gpu === g))

const SERIES: Series[] = [
  { key: "d0", name: "Off", color: "#a3a3a3" },
  { key: "d1", name: "1 draft token", color: "#9b8afb" },
  { key: "d3", name: "3 draft tokens", color: "#5b3fd6" },
]

function runOf(gpu: SpecRun["gpu"], precision: SpecRun["precision"], draft: number) {
  return specRuns.find((r) => r.gpu === gpu && r.precision === precision && r.draft === draft)
}

function at(run: SpecRun | undefined, level: number) {
  return run?.levels.find((l) => l.at === level)
}

function Charts({ precision }: { precision: SpecRun["precision"] }) {
  const gpus = GPUS.filter((g) => runOf(g, precision, 0))
  const top = Math.max(...specRuns.filter((r) => r.precision === precision).flatMap((r) => r.levels.map((l) => l.tps)))
  return (
    <div className="grid gap-x-10 gap-y-8 lg:grid-cols-2">
      {gpus.map((g) => (
        <figure key={g}>
          <figcaption className="mb-2 font-medium">{NAMES[g]}, output tokens/s</figcaption>
          <LoadChart
            levels={LEVELS.map((concurrency) => ({
              concurrency,
              ...Object.fromEntries(DRAFTS.map((d) => [`d${d}`, at(runOf(g, precision, d), concurrency)?.tps ?? null])),
            }))}
            series={SERIES}
            unit="tok/s"
            ticks={ticksFor(top)}
          />
        </figure>
      ))}
    </div>
  )
}

function Results({ gpu, precision }: { gpu: SpecRun["gpu"]; precision: SpecRun["precision"] }) {
  const off = runOf(gpu, precision, 0)
  const cells = (level: number) => DRAFTS.map((d) => at(runOf(gpu, precision, d), level))
  return (
    <DataTable
      minWidth={820}
      spans={[
        ["", 1],
        ["Output tokens/s", 3],
        ["Median time per token, ms", 3],
        ["Median TTFT", 3],
      ]}
      columns={[
        { label: "Concurrency" },
        ...[0, 1, 2].flatMap(() => [
          { label: "Off", numeric: true },
          { label: "1 draft", numeric: true },
          { label: "3 drafts", numeric: true },
        ]),
      ]}
      groups={[
        {
          label: `${NAMES[gpu]}, ${precision === "bf16" ? "BF16" : "FP8"}`,
          rows: LEVELS.map((level) => ({
            key: String(level),
            cells: [
              level,
              ...cells(level).map((c, i) => {
                const base = at(off, level)
                return (
                  <>
                    {fmt(c?.tps)}
                    {i > 0 && c && base && <span className="block text-xs text-muted-foreground">{fmt(c.tps / base.tps, 2)}x</span>}
                  </>
                )
              }),
              ...cells(level).map((c) => fmt(c?.tpot, 1)),
              ...cells(level).map((c) => fmtSeconds(c?.ttft)),
            ],
          })),
        },
      ]}
    />
  )
}

export function SpecPage() {
  const drafting = specRuns.filter((r) => r.draft > 0)
  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b">
        <div className="mx-auto flex h-12 max-w-5xl items-center justify-between gap-6 px-4 text-sm sm:px-6">
          <a href={import.meta.env.BASE_URL} className="flex items-center gap-1.5 font-medium hover:underline">
            <ArrowLeft className="size-4" /> Main study
          </a>
          <Ext href={REPO_URL}>Source</Ext>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 sm:px-6">
        <section className="pt-12 pb-12 sm:pt-16 sm:pb-16">
          <h1 className="max-w-4xl text-3xl font-semibold tracking-tight text-balance sm:text-[2.75rem] sm:leading-[1.1]">
            Speculative decoding speeds up light loads but not peak throughput
          </h1>
          <p className="mt-5 max-w-3xl text-lg leading-relaxed text-pretty">
            With speculative decoding, a small draft layer proposes the next tokens and the full model checks them in one step. This follow-up to the{" "}
            <a href={import.meta.env.BASE_URL} className="underline decoration-neutral-300 underline-offset-4 hover:decoration-current">
              main study
            </a>{" "}
            measures Qwen3.8-27B with the draft layer that ships with the model, off and with 1 or 3 draft tokens, on a TPU v6e-4, an H100 and an MI325X.
          </p>
          <p className="mt-3 text-sm text-muted-foreground">Measured Dec 31, 2026 and Jan 1, 2027</p>

          <h2 className="mt-10 text-xl font-semibold">Key findings</h2>
          <ul className="mt-3 max-w-3xl list-disc space-y-2.5 pl-5 text-base leading-relaxed text-pretty marker:text-neutral-400 [&_strong]:font-semibold">
            <li>
              <strong>One request at a time: 2.0 to 2.4 times faster on the GPUs</strong> with 3 draft tokens. The MI325X in FP8 rises from 89 to 203 tokens/s and the
              H100 in FP8 from 76 to 170. The TPU, with 1 draft token, rises from 76 to 125.
            </li>
            <li>
              <strong>16 concurrent requests: 1.4 to 1.5 times faster on the GPUs</strong> with 3 draft tokens, and 1.25 times on the TPU with 1.
            </li>
            <li>
              <strong>128 or more concurrent requests: no gain on the GPUs.</strong> They stay within about 5% in both directions. The GPU is already fully used, so
              checking draft tokens takes time away from other requests.
            </li>
            <li>
              <strong>On the TPU it lowers throughput under heavy load:</strong> by 34% at 128 concurrent requests and by 28% at 256. Fewer requests fit in
              memory, which explains part of the loss at 256. We did not isolate the cause at 128.
            </li>
            <li>
              <strong>On the H100 it lengthens the wait under heavy load.</strong> Draft tokens take up cache memory, so fewer requests run at once and the
              rest queue. In BF16 at 128 concurrent requests, median time to first token rises from 4 s to 15 s.
            </li>
          </ul>

          <Tabs defaultValue="bf16" className="mt-10 gap-6">
            <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
              <Legend series={SERIES} />
              <TabsList>
                {PRECISIONS.map((p) => (
                  <TabsTrigger key={p.id} value={p.id} className="px-3">
                    {p.label}
                  </TabsTrigger>
                ))}
              </TabsList>
            </div>
            {PRECISIONS.map((p) => (
              <TabsContent key={p.id} value={p.id}>
                <Charts precision={p.id} />
              </TabsContent>
            ))}
          </Tabs>
        </section>

        <Section
          id="results"
          title="Results by concurrency"
          intro="Small figures show the speed relative to the same server without speculative decoding. TTFT is the time to first token."
        >
          {PRECISIONS.flatMap((p) => GPUS.filter((g) => runOf(g, p.id, 0)).map((g) => <Results key={g + p.id} gpu={g} precision={p.id} />))}
        </Section>

        <Section
          id="drafts"
          title="About 9 in 10 first guesses are accepted"
          intro="Each step produces one token from the full model plus the accepted draft tokens. Field agreement compares the 24 reports with those of the same setup without speculative decoding."
        >
          <DataTable
            minWidth={620}
            columns={[
              { label: "Setup" },
              { label: "Draft tokens", numeric: true },
              { label: "Draft tokens accepted", numeric: true },
              { label: "Tokens per step", numeric: true },
              { label: "Field agreement with off", numeric: true },
            ]}
            groups={[
              {
                rows: drafting.map((r) => {
                  const l = at(r, 16)
                  return {
                    key: r.gpu + r.precision + r.draft,
                    cells: [
                      <>
                        <Swatch color={COLORS[r.gpu]} />
                        {NAMES[r.gpu]}, {r.precision === "bf16" ? "BF16" : "FP8"}
                      </>,
                      r.draft,
                      l?.acceptance == null ? "–" : `${fmt(l.acceptance * 100)}%`,
                      fmt(l?.tokensPerStep, 1),
                      fmtShare(r.agreement),
                    ],
                  }
                }),
              },
            ]}
          />
          <Notes
            items={[
              <>
                <strong>Output quality:</strong> reports differ slightly in wording from those without speculative decoding, as they do between any two runs of
                this model. Two H100 runs in BF16 on different vLLM versions agree on 72% of fields.
              </>,
              <>Acceptance is shown at 16 concurrent requests and varies by at most 2 percentage points across loads.</>,
            ]}
          />
        </Section>

        <Section
          id="method"
          title="Methodology"
          intro="The images, prompt, load generator and 150-token responses are the same as in the main study, and prompt caching is off."
        >
          <Notes
            items={[
              <>
                <strong>Comparison:</strong> each setup ran off, with 1 and with 3 draft tokens, with all other flags unchanged. Every level starts with an
                unscored round.
              </>,
              <>
                <strong>GPUs:</strong> vLLM 0.36, 8,192-token batch, BF16 recurrent state, per-channel FP8. All MI325X runs used one virtual machine. The H100
                runs used Modal containers, which can be different machines.
              </>,
              <>
                <strong>TPU:</strong> vLLM TorchTPU 0.34, BF16, 4,096-token batch. With 3 draft tokens the server ran out of memory at startup, so that result
                is missing. vLLM did not compile new programs during the scored levels.
              </>,
              <>
                <strong>Limits:</strong> each setup ran once, and repeat runs differ by 2 to 3%. The short, structured reports are easy to predict, so less
                predictable text would gain less. Cosmos3-Super has no built-in draft layer and was not tested.
              </>,
              <>
                <strong>Raw data:</strong>{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/spec-decoding`}>results folder</Ext>.
              </>,
            ]}
          />
          <Code title="Flag added to vllm serve">{`--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`}</Code>
        </Section>
      </main>
    </div>
  )
}
