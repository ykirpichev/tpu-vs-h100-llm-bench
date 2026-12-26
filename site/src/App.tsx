import { useState, type ReactNode } from "react"
import { ArrowUpRight, Check, Copy, Cpu, DollarSign, Flame, Gauge, ShieldCheck } from "lucide-react"

import { CostChart, SweepChart, WarmChart, costRowsFor, peakOf } from "@/components/charts"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Separator } from "@/components/ui/separator"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { REPO_URL } from "@/config"
import { results, type BatchCell, type Example } from "@/data"
import { MODELS, type ModelInfo } from "@/models"
import { PEAKS, STUDY_SPEND, TIERS, fmtMoney, perMillion } from "@/pricing"

const NAV = [
  ["tldr", "TLDR"],
  ["amd", "AMD"],
  ["h100", "H100"],
  ["batch", "Batch size"],
  ["update", "Warm-up"],
  ["pricing", "Pricing"],
  ["results", "Results"],
  ["setup", "Setup"],
  ["method", "Method"],
  ["capacity", "Getting a TPU"],
  ["reproduce", "Reproduce"],
  ["lessons", "Lessons"],
] as const

function GithubMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true" className={className}>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  )
}

function Section({ id, eyebrow, title, children }: { id: string; eyebrow: string; title: string; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-20 py-12 sm:py-16">
      <p className="text-sm font-medium tracking-wide text-blue-700 uppercase">{eyebrow}</p>
      <h2 className="mt-1 text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h2>
      <div className="mt-6 space-y-6">{children}</div>
    </section>
  )
}

function Code({ children, title }: { children: string; title?: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="overflow-hidden rounded-lg border bg-neutral-950 text-neutral-100">
      <div className="flex items-center justify-between border-b border-neutral-800 px-4 py-2 text-xs text-neutral-400">
        <span>{title ?? "shell"}</span>
        <button
          type="button"
          className="flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-neutral-800 hover:text-neutral-100"
          onClick={() => {
            navigator.clipboard?.writeText(children).then(() => {
              setCopied(true)
              setTimeout(() => setCopied(false), 1500)
            })
          }}
        >
          {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-4 text-[13px] leading-relaxed">
        <code>{children}</code>
      </pre>
    </div>
  )
}

function Stat({ icon, value, label, detail }: { icon: ReactNode; value: string; label: string; detail: string }) {
  return (
    <Card>
      <CardContent className="space-y-1">
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          {icon}
          {label}
        </div>
        <p className="text-3xl font-semibold tracking-tight">{value}</p>
        <p className="text-sm text-muted-foreground">{detail}</p>
      </CardContent>
    </Card>
  )
}

function fmt(v: number | null, digits = 0) {
  return v == null ? "–" : v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
}

function ExampleViewer({ examples }: { examples: Example[] }) {
  const [i, setI] = useState(0)
  const ex = examples[Math.min(i, examples.length - 1)]
  if (!ex) return null
  const refLines = new Set((ex.h100 ?? "").split("\n"))
  const panes: { title: string; text: string | null; color: string }[] = [
    {
      title: ex.h100 != null ? "H100, BF16 (reference)" : "H100, BF16 (run pending)",
      text: ex.h100,
      color: "border-t-[#5b8f00]",
    },
    { title: "TPU v6e-4, BF16", text: ex.tpu, color: "border-t-[#1a73e8]" },
    ...(ex.amd ? [{ title: "MI325X, BF16", text: ex.amd, color: "border-t-[#c5221f]" }] : []),
    ...(ex.fp8 ? [{ title: "H100, FP8", text: ex.fp8, color: "border-t-neutral-400" }] : []),
  ]
  const label = (e: Example) =>
    e.h100 == null
      ? `Frame ${e.file.slice(0, 3)}`
      : e.tpu === e.h100
        ? `Frame ${e.file.slice(0, 3)}: TPU identical to H100`
        : `Frame ${e.file.slice(0, 3)}: TPU differs`
  return (
    <Card>
      <CardHeader>
        <CardTitle>Same image, same prompt, greedy decoding</CardTitle>
        <CardDescription>
          {ex.h100 != null
            ? "Lines that differ from the H100 BF16 output are highlighted. Outputs stop at 150 tokens by design."
            : "The H100 BF16 reference for this model has not been run yet, so nothing is highlighted. Outputs stop at 150 tokens by design."}
        </CardDescription>
        <div className="flex flex-wrap gap-2 pt-2">
          {examples.map((e, idx) => (
            <Button key={e.file} size="sm" variant={idx === i ? "default" : "outline"} onClick={() => setI(idx)}>
              {label(e)}
            </Button>
          ))}
        </div>
      </CardHeader>
      <CardContent className="grid gap-4 lg:grid-cols-[220px_1fr]">
        <figure className="space-y-2">
          <img
            src={`${import.meta.env.BASE_URL}examples/${ex.file}`}
            alt={`Argoverse 2 front-camera frame ${ex.source}`}
            className="w-full rounded-md border"
            loading="lazy"
          />
          <figcaption className="text-xs break-all text-muted-foreground">
            Argoverse 2 sensor val, ring_front_center, {ex.source}
          </figcaption>
        </figure>
        <div className={`grid gap-3 ${panes.length === 3 ? "md:grid-cols-3" : panes.length === 4 ? "md:grid-cols-2 xl:grid-cols-4" : "md:grid-cols-2"}`}>
          {panes.map((p) => (
            <div key={p.title} className={`rounded-md border border-t-4 ${p.color} bg-neutral-50`}>
              <p className="border-b px-3 py-2 text-xs font-medium">{p.title}</p>
              <div className="max-h-96 overflow-y-auto px-3 py-2 font-mono text-[11.5px] leading-snug whitespace-pre-wrap">
                {p.text == null ? (
                  <p className="font-sans text-muted-foreground">Pending: the H100 BF16 sweep for this model has not been run.</p>
                ) : (
                  p.text.split("\n").map((line, n) => (
                    <div
                      key={n}
                      className={
                        ex.h100 != null && line && !refLines.has(line) && p.text !== ex.h100
                          ? "bg-amber-100 text-amber-950"
                          : ""
                      }
                    >
                      {line || "\u00a0"}
                    </div>
                  ))
                )}
              </div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}

const timeline = [
  {
    when: "12:13 – 1:01 AM",
    what: "Three Spot TPU VMs through the Cloud TPU API (us-east1-d twice, us-central1-b)",
    outcome: "Each was preempted after 4 to 16 minutes. One reached a ready server first.",
    tone: "bad",
  },
  {
    when: "1:02 – 2:15 AM",
    what: "On-demand v6e-4: Cloud TPU API in 13 zones, then GKE in 5 zones",
    outcome: "No capacity, quota 0, or a permission error everywhere.",
    tone: "bad",
  },
  {
    when: "2:28 – 3:12 AM",
    what: "GKE Flex-start node pool in us-central1",
    outcome: "Queued with no node. Deleted once Spot won.",
    tone: "warn",
  },
  {
    when: "2:58 – 3:50 AM",
    what: "GKE Spot node pool, ct6e-standard-4t in us-east1-d",
    outcome: "Node Ready in about 8 minutes, never preempted. Full sweep ran, 774/774 requests OK.",
    tone: "good",
  },
] as const

function parsePct(s: string | undefined) {
  const m = s?.match(/\(([\d.]+)%\)/)
  return m ? Number(m[1]) : null
}

function ModelSwitch({ value, onChange }: { value: ModelInfo["id"]; onChange: (v: ModelInfo["id"]) => void }) {
  const ids = (Object.keys(MODELS) as ModelInfo["id"][]).filter((id) => results[id])
  return (
    <div className="inline-flex rounded-lg border bg-neutral-50 p-1" role="tablist" aria-label="Model">
      {ids.map((id) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={value === id}
          onClick={() => onChange(id)}
          className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
            value === id ? "bg-white text-neutral-900 shadow-sm" : "text-muted-foreground hover:text-neutral-900"
          }`}
        >
          {MODELS[id].short}
          {results[id].h100Pending && <span className="ml-1.5 text-xs font-normal text-muted-foreground">no H100 yet</span>}
        </button>
      ))}
    </div>
  )
}

const COTIDAL_URL = "https://cotidal-ai.github.io/tpu-v6e-inference/#warm-up"

/** Peak output tok/s of the Dec 26 MI325X tuning runs: name, Cosmos3-Super, Qwen3.8-27B. */
const AMD_TUNING: [string, number, number][] = [
  ["BF16, vLLM defaults (headline run)", PEAKS.cosmosAmd, PEAKS.qwenAmd],
  ["BF16, AITER attention", 716, 810],
  ["BF16, AITER attention, 32,768-token batch", 703, 831],
  ["FP8, AITER attention, 32,768-token batch", 1050, 1163],
]

/** Batch size search on one MI325X, Dec 26: model, precision, batch tokens, requests at once, tok/s, TTFT p50 (s), per-token p50 (ms). */
const AMD_BATCH: [string, string, number, number, number, number, number][] = [
  ["Qwen3.8-27B", "BF16", 8192, 256, 859.6, 3.14, 277],
  ["Qwen3.8-27B", "BF16", 8192, 512, 865.4, 4.12, 556],
  ["Qwen3.8-27B", "BF16", 16384, 256, 865.8, 4.59, 263],
  ["Qwen3.8-27B", "BF16", 32768, 256, 875.4, 8.93, 232],
  ["Qwen3.8-27B", "BF16", 65536, 256, 873.5, 17.66, 176],
  ["Qwen3.8-27B", "BF16", 65536, 512, 874.5, 18.17, 466],
  ["Qwen3.8-27B", "BF16", 65536, 1024, 878.1, 80.02, 659],
  ["Qwen3.8-27B", "FP8", 8192, 256, 1216.1, 2.14, 196],
  ["Qwen3.8-27B", "FP8", 32768, 256, 1203.2, 6.21, 171],
  ["Qwen3.8-27B", "FP8", 32768, 512, 1188.2, 6.64, 386],
  ["Cosmos3-Super", "BF16", 8192, 256, 720.46, 3.88, 331],
  ["Cosmos3-Super", "BF16", 8192, 384, 747.6, 3.84, 483],
  ["Cosmos3-Super", "BF16", 8192, 512, 725.49, 17.45, 580],
  ["Cosmos3-Super", "BF16", 16384, 256, 735.1, 5.68, 309],
  ["Cosmos3-Super", "FP8", 8192, 256, 1093.4, 2.44, 217],
  ["Cosmos3-Super", "FP8", 32768, 256, 1085.1, 7.15, 187],
  ["Cosmos3-Super", "FP8", 32768, 512, 1019.8, 10.13, 439],
]

/** Per-model notes for the Dec 19 warm-cache update. */
const UPDATE_NOTES: Record<ModelInfo["id"], string[]> = {
  cosmos3: [
    "Warm-up alone (same v0.32 image) takes the peak from 828 to 1,249 tok/s. v0.34 matches that at concurrency 128 and removes a dip at 64 (825 → 1,205 tok/s).",
    "About 124 of these requests fit in the KV cache, so concurrency 192 and 256 only queue: throughput stays near 1,280 tok/s while time to first token rises from 2 s to 8–17 s.",
  ],
  qwen38: [
    "Warm-up alone (same v0.32 image) takes the peak from 644 to 1,079 tok/s. Moving to v0.34 adds another 37%, to 1,474 tok/s. Cotidal measured ~1,450 on v0.34, within 2% of ours.",
    "Above 128 the chips are compute-bound, not memory-bound: 1,522 tok/s at 192 (+3%) and 1,465 at 256, while per-token latency goes from 79 ms to 116 and 148 ms.",
  ],
}

const BATCH_COLS = [
  ["h100", "H100 BF16"],
  ["amd", "MI325X BF16"],
  ["h100Fp8", "H100 FP8"],
  ["amdFp8", "MI325X FP8"],
] as const

function BatchTd({ cell, best }: { cell: BatchCell; best: number }) {
  if (cell == null || typeof cell === "string") {
    return <TableCell className="text-right text-muted-foreground">{cell ?? "not run"}</TableCell>
  }
  return (
    <TableCell className="text-right">
      <span className={cell.tps === best ? "font-semibold text-blue-700" : ""}>{fmt(cell.tps)}</span>
      <div className="text-xs text-muted-foreground">
        {cell.at} requests, first token {fmt(cell.ttft, 1)} s
      </div>
    </TableCell>
  )
}

/** Per-model notes for the Dec 26 H100 tuning table. */
const H100_TUNING_NOTES: Record<ModelInfo["id"], string[]> = {
  cosmos3: [
    "BF16 is short of memory. Giving vLLM 97% of the GPU instead of 95% leaves room for about 27 requests and lifts the peak to 471 tok/s, 6% above the headline run and 10% above the same vLLM version.",
    "FP8 is the setting that matters: 951–953 tok/s, about twice BF16, and 1,003 with a 4,096-token batch, but only 74–79% of fields match BF16. A 32,768-token batch makes FP8 slower (871), because the bigger batch takes memory away from the KV cache.",
  ],
  qwen38: [
    "In BF16 the H100 peaks between 772 and 845 tok/s, and the smallest batch is the fastest. With the headline settings it fits about 82 requests at once, so the rest queue: time to first token goes from 2 s at concurrency 64 to 10 s at 128.",
    "FP8 with a 16,384-token batch reaches 1,138 tok/s, 40% more than BF16, and an 8,192-token batch reaches 1,192. Its reports are worded differently: 67% of fields match BF16, against 72% for the same GPU on vLLM 0.32.",
    "Settings sized for the MI325X (512 parallel requests) did not start in BF16: the H100 has room for the state of at most 371.",
  ],
}

export default function App() {
  const available = (Object.keys(MODELS) as ModelInfo["id"][]).filter((id) => results[id])
  const [modelId, setModelId] = useState<ModelInfo["id"]>("cosmos3")
  const model = MODELS[modelId]
  const data = results[modelId]
  const pending = data.h100Pending
  const levels = data.levels
  const costRows = costRowsFor(levels)
  const { value: peakTpu, at: peakTpuAt } = peakOf(levels, "tpu")
  const { value: peakH100, at: peakH100At } = peakOf(levels, "h100")
  const { value: peakFp8, at: peakFp8At } = peakOf(levels, "h100fp8")
  const { value: peakAmd, at: peakAmdAt } = peakOf(levels, "amd")
  const { value: peakAmdFp8, at: peakAmdFp8At } = peakOf(levels, "amdFp8")
  const { value: peakCold, at: peakColdAt } = peakOf(levels, "tpuCold")
  const { value: peak032, at: peak032At } = peakOf(levels, "tpuWarm032")
  const tpuSpot = costRows.find((r) => r.short === "v6e-4 Spot")
  const h100Gpu = costRows.find((r) => r.short === "H100 BF16")
  const agreeTpu = parsePct(data.quality.tpu?.field_agreement)
  const agreeFp8 = parsePct(data.quality.fp8?.field_agreement)

  return (
    <div className="min-h-screen bg-white text-neutral-900">
      <header className="sticky top-0 z-20 border-b bg-white/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <a href="#top" className="flex items-center gap-2 font-semibold">
            <Cpu className="size-5 text-blue-700" />
            <span className="hidden sm:inline">TPU Builders</span>
            <span className="text-muted-foreground">/ TPU vs GPUs</span>
          </a>
          <nav className="hidden items-center gap-5 text-sm text-muted-foreground lg:flex">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`} className="hover:text-neutral-900">
                {label}
              </a>
            ))}
          </nav>
          <a href={REPO_URL} target="_blank" rel="noreferrer">
            <Button variant="outline" size="sm">
              <GithubMark className="size-4" />
              Source
            </Button>
          </a>
        </div>
      </header>

      <main id="top" className="mx-auto max-w-6xl px-4 sm:px-6">
                <section id="tldr" className="scroll-mt-20 pt-12 pb-8 sm:pt-16">
          <div className="flex flex-wrap gap-2">
            <Badge variant="secondary">Benchmark study</Badge>
            <Badge variant="secondary">Nov 4 – 5, 2026 · updated Dec 26, 2026</Badge>
            <Badge variant="secondary">vLLM TorchTPU 0.34</Badge>
            <Badge variant="secondary">{available.length} models</Badge>
          </div>
          <p className="mt-4 text-sm font-medium tracking-wide text-blue-700 uppercase">TLDR</p>
          <h1 className="mt-1 max-w-4xl text-4xl font-semibold tracking-tight text-balance sm:text-5xl">
            Serving vision-language models on a TPU v6e-4, and how it compares with an NVIDIA H100 and an AMD MI325X
          </h1>
          <div className="mt-6 max-w-3xl space-y-3 rounded-lg border border-blue-100 bg-blue-50/50 p-5 text-base leading-relaxed">
            <p>
              <strong>Cosmos3-Super:</strong> TPU v6e-4 reaches <strong>{fmt(PEAKS.cosmosTpu)} tok/s</strong> at
              concurrency 128 vs <strong>{fmt(PEAKS.cosmosH100)} tok/s</strong> on 1× H100 BF16 (
              {(PEAKS.cosmosTpu / PEAKS.cosmosH100).toFixed(1)}×). That is{" "}
              <strong>{fmtMoney(perMillion(2.684448, PEAKS.cosmosTpu))}/1M</strong> output tokens on v6e Spot vs{" "}
              <strong>{fmtMoney(perMillion(3.949, PEAKS.cosmosH100))}/1M</strong> on Modal H100 GPU-only.
            </p>
            <p>
              <strong>Qwen3.8-27B:</strong> TPU v6e-4 reaches <strong>{fmt(PEAKS.qwenTpu)} tok/s</strong> at concurrency
              128, <strong>{fmtMoney(perMillion(2.684448, PEAKS.qwenTpu))}/1M</strong> on Spot, vs{" "}
              <strong>{fmt(PEAKS.qwenH100)} tok/s</strong> and{" "}
              <strong>{fmtMoney(perMillion(3.949, PEAKS.qwenH100))}/1M</strong> on 1× H100 BF16 (
              {(PEAKS.qwenTpu / PEAKS.qwenH100).toFixed(1)}×).{" "}
              <a href="#h100" className="font-medium text-blue-700 underline">
                H100 tuning
              </a>
            </p>
            <p>
              <strong>New on Dec 26, AMD Instinct MI325X:</strong> one GPU reaches <strong>{fmt(PEAKS.cosmosAmd)} tok/s</strong>{" "}
              on Cosmos3-Super and <strong>{fmt(PEAKS.qwenAmd)} tok/s</strong> on Qwen3.8-27B in BF16, or{" "}
              <strong>{fmtMoney(perMillion(3.8, PEAKS.cosmosAmd))}</strong> and{" "}
              <strong>{fmtMoney(perMillion(3.8, PEAKS.qwenAmd))}/1M</strong> at $3.80/h on-demand.{" "}
              <a href="#amd" className="font-medium text-blue-700 underline">
                AMD results
              </a>
            </p>
            <p>
              <strong>Updated Dec 19:</strong> the Nov 5 numbers ({fmt(PEAKS.cosmosTpuNov5)} and{" "}
              {fmt(PEAKS.qwenTpuNov5)} tok/s) were measured while TorchTPU was still compiling. Every TPU number on this page
              now comes from a warmed-up server. Thanks to Ivan Bogatyy (Cotidal) for spotting it.{" "}
              <a href="#update" className="font-medium text-blue-700 underline">
                What changed
              </a>
            </p>
          </div>
          <p className="mt-5 max-w-3xl text-lg text-pretty text-muted-foreground">
            Same vLLM server, images, prompt, and load generator on a 4-chip Cloud TPU v6e, a single NVIDIA H100 and a single AMD Instinct MI325X, for
            two architectures: dense Cosmos3-Super and hybrid Gated DeltaNet Qwen3.8-27B. One page covers the
            TLDR, every pricing tier we can cite, and the full method and results.
          </p>

          <div className="mt-10 flex flex-wrap items-center gap-3">
            <span className="text-sm text-muted-foreground">Showing results for</span>
            <ModelSwitch value={modelId} onChange={setModelId} />
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {pending ? (
              <Stat
                icon={<Gauge className="size-4" />}
                label="Peak TPU throughput"
                value={`${fmt(peakTpu)} tok/s`}
                detail={`v6e-4 BF16, warm, at concurrency ${peakTpuAt}; H100 run pending`}
              />
            ) : (
              <Stat
                icon={<Gauge className="size-4" />}
                label="Peak throughput, TPU vs H100"
                value={`${(peakTpu / peakH100).toFixed(1)}x`}
                detail={`${fmt(peakTpu)} vs ${fmt(peakH100)} output tok/s, both BF16, concurrency ≤ 128`}
              />
            )}
            <Stat
              icon={<DollarSign className="size-4" />}
              label="Cost per 1M output tokens"
              value={tpuSpot ? `$${tpuSpot.perM.toFixed(2)}` : "–"}
              detail={h100Gpu ? `v6e-4 Spot, vs $${h100Gpu.perM.toFixed(2)} on H100 (GPU only)` : "v6e-4 Spot; H100 run pending"}
            />
            <Stat
              icon={<ShieldCheck className="size-4" />}
              label="Output agreement"
              value={agreeTpu != null ? `${Math.round(agreeTpu)}%` : "Pending"}
              detail={
                agreeTpu == null
                  ? "Needs the H100 BF16 reference run"
                  : agreeFp8 != null
                    ? `of structured fields match H100 BF16; H100 FP8 manages ${Math.round(agreeFp8)}%`
                    : "of structured fields match H100 BF16"
              }
            />
            <Stat
              icon={<Flame className="size-4" />}
              label="Warm vs first published"
              value={`${(peakTpu / peakCold).toFixed(1)}x`}
              detail={`${fmt(peakTpu)} tok/s warm vs ${fmt(peakCold)} published Nov 5`}
            />
          </div>
        </section>

        <Separator />

        <Section id="amd" eyebrow="Update · Dec 26, 2026" title="AMD Instinct MI325X: 1.4x one H100 in BF16, and cheaper per token than on-demand TPU">
          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Peak, concurrency ≤ 128</TableHead>
                  <TableHead className="text-right">Cosmos3-Super tok/s</TableHead>
                  <TableHead className="text-right">Cosmos3-Super $/1M</TableHead>
                  <TableHead className="text-right">Qwen3.8-27B tok/s</TableHead>
                  <TableHead className="text-right">Qwen3.8-27B $/1M</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {(
                  [
                    ["1x MI325X, BF16, on-demand ($3.80/h)", 3.8, PEAKS.cosmosAmd, PEAKS.qwenAmd],
                    ["1x MI325X, FP8, on-demand (reference)", 3.8, PEAKS.cosmosAmdFp8, null],
                    ["1x H100, BF16, Modal GPU only ($3.95/h)", 3.949, PEAKS.cosmosH100, PEAKS.qwenH100],
                    ["TPU v6e-4, BF16, on-demand ($10.80/h)", 10.8, PEAKS.cosmosTpu, PEAKS.qwenTpu],
                    ["TPU v6e-4, BF16, Spot ($2.68/h)", 2.684448, PEAKS.cosmosTpu, PEAKS.qwenTpu],
                  ] as [string, number, number, number | null][]
                ).map(([name, hourly, cosmos, qwen]) => (
                  <TableRow key={name}>
                    <TableCell className="font-medium">{name}</TableCell>
                    <TableCell className="text-right">{fmt(cosmos)}</TableCell>
                    <TableCell className="text-right">{fmtMoney(perMillion(hourly, cosmos))}</TableCell>
                    <TableCell className="text-right">{qwen == null ? "not run" : fmt(qwen)}</TableCell>
                    <TableCell className="text-right">{qwen == null ? "–" : fmtMoney(perMillion(hourly, qwen))}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <div className="grid gap-4 md:grid-cols-3">
            {[
              [
                "Memory is not the limit",
                "256 GB of HBM leaves about 170 GiB for the KV cache with Cosmos3-Super in BF16, so all 128 requests fit. The H100 fits about 24, which is why its throughput stops rising at 32 and the MI325X keeps climbing.",
              ],
              [
                "Prompt processing is",
                "Each request brings about 1,450 prompt tokens for 150 output tokens. The server log shows prompt processing topping out near 8,000 tokens/s on Cosmos3-Super, and time to first token at concurrency 8 to 32 is no better than on the H100 (1.1 to 3.0 s).",
              ],
              [
                "Use vLLM 0.34 on AMD",
                "Speed is the same on 0.32 and 0.34, but on 0.32 only 69% of Cosmos3-Super fields matched the H100. Turning off AMD's AITER kernels raised that to 94%. On 0.34 it is 91% with them on, level with a second H100 run (92%).",
              ],
            ].map(([t, d]) => (
              <Card key={t}>
                <CardHeader>
                  <CardTitle className="text-base">{t}</CardTitle>
                </CardHeader>
                <CardContent className="text-sm text-muted-foreground">{d}</CardContent>
              </Card>
            ))}
          </div>
          <h3 className="text-xl font-semibold">Tuning the MI325X</h3>
          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Best level of each sweep, vLLM 0.34</TableHead>
                  <TableHead className="text-right">Cosmos3-Super tok/s</TableHead>
                  <TableHead className="text-right">Cosmos3-Super $/1M</TableHead>
                  <TableHead className="text-right">Qwen3.8-27B tok/s</TableHead>
                  <TableHead className="text-right">Qwen3.8-27B $/1M</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {AMD_TUNING.map(([name, cosmos, qwen]) => (
                  <TableRow key={name}>
                    <TableCell className="whitespace-normal font-medium">{name}</TableCell>
                    <TableCell className="text-right">{fmt(cosmos)}</TableCell>
                    <TableCell className="text-right">{fmtMoney(perMillion(3.8, cosmos))}</TableCell>
                    <TableCell className="text-right">{fmt(qwen)}</TableCell>
                    <TableCell className="text-right">{fmtMoney(perMillion(3.8, qwen))}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <p className="max-w-3xl text-sm text-muted-foreground">
            FP8 is the largest gain, but it changes more of the output. Prompt caching is off in every run on this page. These sweeps went to
            256 concurrent requests, or 512 for Qwen3.8-27B with the bigger batch.
          </p>
          <h3 className="text-xl font-semibold">Best batch size on the MI325X: 8,192 tokens</h3>
          <p className="max-w-3xl text-sm text-muted-foreground">
            Bigger batches and more requests at once barely change throughput, but they make people wait much longer for the first token. All of
            these ran on one VM, with vLLM 0.34 and AITER attention.
          </p>
          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Model</TableHead>
                  <TableHead className="text-right">Batch size, tokens</TableHead>
                  <TableHead className="text-right">Requests at once</TableHead>
                  <TableHead className="text-right">tok/s</TableHead>
                  <TableHead className="text-right">$/1M</TableHead>
                  <TableHead className="text-right">First token, p50</TableHead>
                  <TableHead className="text-right">Per token, p50</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {AMD_BATCH.map(([name, precision, batch, requests, tps, ttft, tpot]) => (
                  <TableRow key={`${name}-${precision}-${batch}-${requests}`}>
                    <TableCell className="font-medium">
                      {name} {precision}
                    </TableCell>
                    <TableCell className="text-right">{fmt(batch)}</TableCell>
                    <TableCell className="text-right">{fmt(requests)}</TableCell>
                    <TableCell className="text-right">{fmt(tps)}</TableCell>
                    <TableCell className="text-right">{fmtMoney(perMillion(3.8, tps))}</TableCell>
                    <TableCell className="text-right">{ttft.toFixed(1)} s</TableCell>
                    <TableCell className="text-right">{tpot} ms</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <p className="max-w-3xl text-sm text-muted-foreground">
            The GPU is the limit: it was 100% busy at about 920 to 1,000 W, with clocks of about 1.3 to 1.5 GHz out of 2.1. A plain BF16 matrix
            multiply reached about 60% of the data-sheet peak. This VM ran the same Qwen3.8-27B settings 7% faster than the earlier one (875 against
            820 tok/s, with more request slots), so compare rows within a table.
          </p>
          <p className="text-sm text-muted-foreground">
            At on-demand prices the MI325X costs about 30% less per token than the v6e-4. TPU Spot is far cheaper than both, but Spot capacity can be reclaimed. Raw data:{" "}
            <a className="underline" href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/amd-mi325x`} target="_blank" rel="noreferrer">
              cosmos3/amd-mi325x
            </a>{" "}
            and{" "}
            <a className="underline" href={`${REPO_URL}/tree/main/benchmark/results/qwen38/amd-mi325x`} target="_blank" rel="noreferrer">
              qwen38/amd-mi325x
            </a>
            .
          </p>
        </Section>

        <Separator />

        <Section id="h100" eyebrow="Update · Dec 26, 2026" title="Tuning the H100: FP8 helps, bigger batches do not">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="max-w-3xl text-muted-foreground">
              Qwen3.8-27B now has an H100 baseline, and both models went through the same kind of tuning as the MI325X.
              Settings sized for the 256 GB MI325X do not fit BF16 on an 80 GB H100, so a second set was sized for it.
            </p>
            <ModelSwitch value={modelId} onChange={setModelId} />
          </div>
          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>1x H100, {model.short}</TableHead>
                  <TableHead className="text-right">Peak tok/s</TableHead>
                  <TableHead className="text-right">At concurrency</TableHead>
                  <TableHead className="text-right">TTFT p50</TableHead>
                  <TableHead className="text-right">$/1M, GPU only</TableHead>
                  <TableHead className="text-right">Fields matching BF16</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.h100Tuning.map((r) => (
                  <TableRow key={r.name}>
                    <TableCell className="whitespace-normal">
                      <span className="font-medium">{r.name}</span>
                      <div className="text-xs text-muted-foreground">{r.settings}</div>
                    </TableCell>
                    <TableCell className="text-right font-medium">{r.peak == null ? "did not start" : fmt(r.peak)}</TableCell>
                    <TableCell className="text-right">{r.at ?? "–"}</TableCell>
                    <TableCell className="text-right">{r.ttft == null ? "–" : `${fmt(r.ttft, 1)} s`}</TableCell>
                    <TableCell className="text-right">{r.peak == null ? "–" : fmtMoney(perMillion(3.949, r.peak))}</TableCell>
                    <TableCell className="text-right">
                      {r.agreement ? `${parsePct(r.agreement)}%` : r.peak == null ? "–" : "reference"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
            {H100_TUNING_NOTES[modelId].map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
          <p className="text-sm text-muted-foreground">
            Raw data:{" "}
            <a className="underline" href={`${REPO_URL}/tree/main/benchmark/results/${modelId}/h100-tuning`} target="_blank" rel="noreferrer">
              {modelId}/h100-tuning
            </a>
            .
          </p>
        </Section>

        <Separator />

        <Section id="batch" eyebrow="Update · Dec 26, 2026" title="Best batch size: 4,096 to 8,192 tokens on the H100, 8,192 on the MI325X">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="max-w-3xl text-muted-foreground">
              Batch size here is vLLM's <code className="rounded bg-neutral-100 px-1">--max-num-batched-tokens</code>, the most tokens
              processed in one step. Each cell is the best output tok/s over the request counts we tried, on vLLM 0.34 with prompt caching
              off. The fastest size in each column is highlighted.
            </p>
            <ModelSwitch value={modelId} onChange={setModelId} />
          </div>
          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Batch size, tokens</TableHead>
                  {BATCH_COLS.map(([k, name]) => (
                    <TableHead key={k} className="text-right">
                      {name}
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.batch.map((row) => (
                  <TableRow key={row.tokens}>
                    <TableCell className="font-medium">{fmt(row.tokens)}</TableCell>
                    {BATCH_COLS.map(([k]) => (
                      <BatchTd
                        key={k}
                        cell={row[k]}
                        best={Math.max(...data.batch.map((r) => { const c = r[k]; return c != null && typeof c === "object" ? c.tps : 0 }))}
                      />
                    ))}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
            <li>H100: use 4,096 to 8,192 tokens. Bigger batches take memory away from the KV cache, so fewer requests fit and throughput drops. On Cosmos3-Super in FP8 it falls at every step, from 1,003 tok/s at 4,096 to 871 at 32,768.</li>
            <li>MI325X: 8,192 tokens is enough. With 256 GB, bigger batches cost no throughput, but the first token takes much longer (3 s at 8,192 tokens and 18 s at 65,536, Qwen3.8-27B in BF16 with 256 requests).</li>
            <li>Differences of 2–3% are within run-to-run noise. The fastest H100 sizes for Qwen3.8-27B in BF16 and Cosmos3-Super in FP8 are the smallest we tried, so 2,048 might be slightly faster still. Qwen3.8-27B in FP8 was not run below 8,192.</li>
            <li>At their best batch sizes, the two GPUs are close on Qwen3.8-27B. The MI325X leads by 2% in FP8 and 4% in BF16, and one VM ran 7% faster than another on the same Qwen3.8-27B batch size, so that is a tie. On Cosmos3-Super the MI325X leads by 59% in BF16, where the H100 runs out of memory, and by 9% in FP8.</li>
          </ul>
        </Section>

        <Separator />

        <Section id="update" eyebrow="Update · Dec 19, 2026" title="With a warm compile cache, the TPU is faster than we first reported">
          <Card className="border-blue-200 bg-blue-50/40">
            <CardContent className="space-y-2 text-sm leading-relaxed">
              <p>
                <strong>Credit: Ivan Bogatyy (Cotidal).</strong> Ivan works on the TPU inference stack at Cotidal. He
                reproduced our Qwen3.8-27B benchmark (~700 tok/s, close to our 644) and pointed out that the first pass is
                slowed by XLA compilation. Once every graph was compiled, he measured ~1,450 tok/s on vLLM TorchTPU 0.34.
                His numbers:{" "}
                <a className="font-medium text-blue-700 underline" href={COTIDAL_URL} target="_blank" rel="noreferrer">
                  cotidal-ai.github.io/tpu-v6e-inference
                </a>
                . Thank you, Ivan.
              </p>
            </CardContent>
          </Card>
          <div className="grid gap-4 md:grid-cols-3">
            {[
              [
                "What went wrong",
                "TorchTPU compiles a program the first time it sees each batch shape. Our Nov 5 sweep started scoring as soon as the server answered, so its six levels (under 6 minutes) overlapped those compiles.",
              ],
              [
                "What we changed",
                "Every sweep now runs one unscored pass over all concurrency levels, then scores. Compile counters are recorded before and after each level; no scored level compiled anything.",
              ],
              [
                "What we re-ran",
                "Both models on the same v0.32 image as Nov 5, which isolates the warm-up effect, and on v0.34, the current release, plus concurrency 192 and 256. The H100 runs were repeated with the same warm pass.",
              ],
            ].map(([t, d]) => (
              <Card key={t}>
                <CardHeader>
                  <CardTitle className="text-base">{t}</CardTitle>
                </CardHeader>
                <CardContent className="text-sm text-muted-foreground">{d}</CardContent>
              </Card>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-xl font-semibold">Published vs warm, TPU v6e-4 · {model.short}</h3>
            <ModelSwitch value={modelId} onChange={setModelId} />
          </div>
          <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
            <Card>
              <CardContent>
                <WarmChart levels={levels} />
              </CardContent>
            </Card>
            <div className="space-y-4">
              <div className="overflow-x-auto rounded-lg border">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Peak, concurrency ≤ 128</TableHead>
                      <TableHead className="text-right">tok/s</TableHead>
                      <TableHead className="text-right">Spot $/1M</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {(
                      [
                        ["Published Nov 5 (v0.32, compiling)", peakCold, peakColdAt, ""],
                        ["Warm, v0.32 (warm-up effect)", peak032, peak032At, ""],
                        ["Warm, v0.34 (current)", peakTpu, peakTpuAt, "font-semibold text-blue-700"],
                      ] as const
                    ).map(([name, v, at, cls]) => (
                      <TableRow key={name}>
                        <TableCell className="whitespace-normal">
                          {name}
                          <div className="text-xs text-muted-foreground">at concurrency {at}</div>
                        </TableCell>
                        <TableCell className={`text-right ${cls}`}>{fmt(v)}</TableCell>
                        <TableCell className={`text-right ${cls}`}>{fmtMoney(perMillion(2.684448, v))}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
              <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
                {UPDATE_NOTES[modelId].map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
            </div>
          </div>

          <Card className="bg-neutral-50">
            <CardHeader>
              <CardTitle className="text-base">Other findings from the re-run</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <ul className="list-disc space-y-2 pl-5">
                <li>
                  <strong className="text-neutral-900">Why v0.34 is faster.</strong> Both images ship the same jax, libtpu,
                  torch and torch_tpu. The main change is the model runner: v0.32 runs vLLM's GPU runner with TPU patches,
                  and v0.34 runs TorchTPU's own. Engine settings and KV cache size are identical. This is the likely cause,
                  not a bisected one.
                </li>
                <li>
                  <strong className="text-neutral-900">"Two cores per chip" does not apply to v6e.</strong> A v6e chip has
                  one TensorCore (v4, v5p and v7x have two). The nearest idea on a v6e-4, two replicas of two chips each,
                  cannot start: torch_tpu 0.2.0 only knows 1-, 4- and 8-chip v6e slices, and libtpu refuses a 2-chip
                  session even when that is patched.
                </li>
                <li>
                  <strong className="text-neutral-900">The H100 does not have this problem.</strong> We re-ran it with the
                  same warm pass: vLLM on GPU runs torch.compile and captures CUDA graphs before it reports ready, so warm
                  and cold agree within 1–3%. H100 BF16 peaks at 446 tok/s (431 published) and FP8 at 951 (953). vLLM
                  0.34 was no faster on H100. The gap to the TPU grows from 1.9× to 2.8×.
                </li>
              </ul>
            </CardContent>
          </Card>
          <p className="text-sm text-muted-foreground">
            Raw data, compile checks and debug logs:{" "}
            <a className="underline" href={`${REPO_URL}/tree/main/benchmark/results/qwen38/warm`} target="_blank" rel="noreferrer">
              qwen38/warm
            </a>{" "}
            and{" "}
            <a className="underline" href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/warm`} target="_blank" rel="noreferrer">
              cosmos3/warm
            </a>
            .
          </p>
        </Section>

        <Separator />

        <Section id="pricing" eyebrow="Pricing tiers" title="Hourly rate and $/1M at measured peak tok/s">
          <p className="max-w-3xl text-muted-foreground">
            Every tier below uses the same peak throughput from this study (Cosmos3 TPU {fmt(PEAKS.cosmosTpu)} tok/s warm,
            Cosmos3 H100 BF16 {fmt(PEAKS.cosmosH100)} tok/s, Qwen3.8 TPU {fmt(PEAKS.qwenTpu)} tok/s warm). Prices are list
            prices read on Nov 5, 2026 (AMD: Dec 26, 2026). Unverified or commitment-only rows are marked. H100 commitment and
            Spot tiers reuse the throughput measured on Modal.
          </p>
          <Tabs defaultValue="tpu">
            <TabsList>
              <TabsTrigger value="tpu">TPU v6e-4</TabsTrigger>
              <TabsTrigger value="h100-modal">H100 Modal</TabsTrigger>
              <TabsTrigger value="h100-gcp">GCP A3 H100</TabsTrigger>
              <TabsTrigger value="amd">AMD MI325X</TabsTrigger>
            </TabsList>
            {(
              [
                ["tpu", "tpu", PEAKS.cosmosTpu, PEAKS.qwenTpu] as const,
                ["h100-modal", "h100-modal", PEAKS.cosmosH100, PEAKS.qwenH100] as const,
                ["h100-gcp", "h100-gcp", PEAKS.cosmosH100, PEAKS.qwenH100] as const,
                ["amd", "amd", PEAKS.cosmosAmd, PEAKS.qwenAmd] as const,
              ] as const
            ).map(([tab, group, cosmosPeak, qwenPeak]) => (
              <TabsContent key={tab} value={tab} className="pt-4">
                <div className="overflow-x-auto rounded-lg border">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Tier</TableHead>
                        <TableHead className="text-right">$/hr</TableHead>
                        <TableHead className="text-right">Cosmos $/1M</TableHead>
                        <TableHead className="text-right">Qwen $/1M</TableHead>
                        <TableHead>Region / source</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {TIERS.filter((t) => t.group === group).map((t) => (
                        <TableRow key={t.id}>
                          <TableCell className="whitespace-normal font-medium">
                            {t.label}
                            {!t.verified && (
                              <Badge variant="secondary" className="ml-2">
                                unverified
                              </Badge>
                            )}
                            <div className="text-xs font-normal text-muted-foreground">{t.unit}</div>
                            {t.note && <div className="text-xs font-normal text-muted-foreground">{t.note}</div>}
                          </TableCell>
                          <TableCell className="text-right">{fmtMoney(t.hourly, t.hourly >= 10 ? 2 : 3)}</TableCell>
                          <TableCell className="text-right font-medium">
                            {fmtMoney(perMillion(t.hourly, cosmosPeak))}
                          </TableCell>
                          <TableCell className="text-right">
                            {qwenPeak != null ? (
                              <span className="font-medium">{fmtMoney(perMillion(t.hourly, qwenPeak))}</span>
                            ) : (
                              <span className="text-muted-foreground">pending</span>
                            )}
                          </TableCell>
                          <TableCell className="max-w-xs whitespace-normal text-xs text-muted-foreground">
                            <div>{t.region}</div>
                            <div>{t.source}</div>
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </TabsContent>
            ))}
          </Tabs>
          <Card className="bg-neutral-50">
            <CardHeader>
              <CardTitle className="text-base">Study spend estimate</CardTitle>
              <CardDescription>From result JSON / driver logs × list prices. Not a GCP, Modal or DigitalOcean invoice.</CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
                <li>
                  {STUDY_SPEND.cosmosTpu.label} — {STUDY_SPEND.cosmosTpu.detail}
                </li>
                <li>
                  {STUDY_SPEND.qwenTpu.label} — {STUDY_SPEND.qwenTpu.detail}
                </li>
                <li>
                  {STUDY_SPEND.h100Modal.label} — {STUDY_SPEND.h100Modal.detail}
                </li>
                <li>
                  {STUDY_SPEND.warmReruns.label} — {STUDY_SPEND.warmReruns.detail}
                </li>
                <li>
                  {STUDY_SPEND.h100Warm.label} — {STUDY_SPEND.h100Warm.detail}
                </li>
                <li>
                  {STUDY_SPEND.amd.label} — {STUDY_SPEND.amd.detail}
                </li>
                <li>
                  {STUDY_SPEND.h100Tuning.label} — {STUDY_SPEND.h100Tuning.detail}
                </li>
                <li>
                  <strong className="text-neutral-900">Total {STUDY_SPEND.total.label}</strong> — {STUDY_SPEND.total.detail}
                </li>
              </ul>
            </CardContent>
          </Card>
        </Section>

        <Separator />

        <Section id="results" eyebrow={`Results · ${model.short}`} title="Throughput and latency across a concurrency sweep">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="max-w-3xl text-muted-foreground">
              Each point is a closed-loop run: <em>c</em> requests in flight at all times, each generating exactly 150
              tokens from a {data.promptTokens ? fmt(data.promptTokens) : "≈1,450"}-token image + text prompt. Throughput is
              total output tokens divided by wall-clock time. All were measured after a warm pass: the TPU on vLLM
              TorchTPU 0.34, the H100 on vLLM 0.32 for Cosmos3-Super (0.34 was no faster) and 0.34 for Qwen3.8-27B, the MI325X on vLLM 0.34 (its FP8 run on
              0.32). GPU runs above 128 are in the H100 tuning table only.
            </p>
            <ModelSwitch value={modelId} onChange={setModelId} />
          </div>
          <Card>
            <CardContent>
              <Tabs defaultValue="throughput">
                <TabsList>
                  <TabsTrigger value="throughput">Throughput</TabsTrigger>
                  <TabsTrigger value="ttft">Time to first token</TabsTrigger>
                  <TabsTrigger value="tpot">Per-token latency</TabsTrigger>
                </TabsList>
                <TabsContent value="throughput" className="pt-4">
                  <SweepChart metric="throughput" levels={levels} />
                </TabsContent>
                <TabsContent value="ttft" className="pt-4">
                  <SweepChart metric="ttft" levels={levels} />
                </TabsContent>
                <TabsContent value="tpot" className="pt-4">
                  <SweepChart metric="tpot" levels={levels} />
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>

          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Concurrency</TableHead>
                  <TableHead className="text-right">v6e-4 tok/s (warm)</TableHead>
                  <TableHead className="text-right">H100 BF16 tok/s</TableHead>
                  <TableHead className="text-right">H100 FP8 tok/s</TableHead>
                  <TableHead className="text-right">MI325X BF16 tok/s</TableHead>
                  {peakAmdFp8 > 0 && <TableHead className="text-right">MI325X FP8 tok/s</TableHead>}
                  <TableHead className="text-right whitespace-normal">TTFT p50 in s, v6e-4 / H100 / MI325X (BF16)</TableHead>
                  <TableHead className="text-right whitespace-normal">Per-token p50 in ms, v6e-4 / H100 / MI325X (BF16)</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {levels
                  .filter((l) => l.tpu != null || l.h100 != null)
                  .map((l) => (
                    <TableRow key={l.concurrency}>
                      <TableCell className="font-medium">{l.concurrency}</TableCell>
                      <TableCell className={`text-right ${l.tpu === peakTpu ? "font-semibold text-blue-700" : ""}`}>
                        {fmt(l.tpu)}
                      </TableCell>
                      <TableCell className={`text-right ${l.h100 === peakH100 ? "font-semibold text-[#5b8f00]" : ""}`}>
                        {pending ? (
                          <span className="text-muted-foreground">pending</span>
                        ) : l.concurrency > 128 ? (
                          <span className="text-muted-foreground">not run</span>
                        ) : (
                          fmt(l.h100)
                        )}
                      </TableCell>
                      <TableCell className="text-right text-muted-foreground">
                        {pending ? "pending" : l.concurrency > 128 ? "not run" : fmt(l.h100fp8)}
                      </TableCell>
                      <TableCell className={`text-right ${l.amd != null && l.amd === peakAmd ? "font-semibold text-[#c5221f]" : ""}`}>
                        {l.amd == null ? <span className="text-muted-foreground">not run</span> : fmt(l.amd)}
                      </TableCell>
                      {peakAmdFp8 > 0 && (
                        <TableCell className="text-right text-muted-foreground">
                          {l.amdFp8 == null ? "not run" : fmt(l.amdFp8)}
                        </TableCell>
                      )}
                      <TableCell className="text-right">
                        {fmt(l.tpuTtft, 2)} / {pending ? "pending" : l.h100Ttft == null ? "–" : fmt(l.h100Ttft, 2)} /{" "}
                        {l.amdTtft == null ? "–" : fmt(l.amdTtft, 2)}
                      </TableCell>
                      <TableCell className="text-right">
                        {fmt(l.tpuTpot, 1)} / {pending ? "pending" : l.h100Tpot == null ? "–" : fmt(l.h100Tpot, 1)} /{" "}
                        {l.amdTpot == null ? "–" : fmt(l.amdTpot, 1)}
                      </TableCell>
                    </TableRow>
                  ))}
              </TableBody>
            </Table>
          </div>
          <p className="text-sm text-muted-foreground">
            Peaks within concurrency 1–128: v6e-4 {fmt(peakTpu)} tok/s at {peakTpuAt};{" "}
            {pending ? "H100 BF16 run pending" : `H100 BF16 ${fmt(peakH100)} tok/s at ${peakH100At}`}
            {peakFp8 > 0 ? `; H100 FP8 ${fmt(peakFp8)} tok/s at ${peakFp8At}` : ""}
            {peakAmd > 0 ? `; MI325X BF16 ${fmt(peakAmd)} tok/s at ${peakAmdAt}` : ""}
            {peakAmdFp8 > 0 ? `; MI325X FP8 ${fmt(peakAmdFp8)} tok/s at ${peakAmdFp8At}` : ""}. Rows above 128 ran with max-num-seqs
            256 and are not used for the headline or cost.
          </p>

          {(model.scaling.body.length > 0 || model.h100Edge.body.length > 0) && (
            <div className="grid gap-4 md:grid-cols-2">
              {[model.scaling, model.h100Edge]
                .filter((c) => c.body.length > 0)
                .map((c) => (
                  <Card key={c.title}>
                    <CardHeader>
                      <CardTitle>{c.title}</CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-2 text-sm text-muted-foreground">
                      {c.body.map((b) => (
                        <p key={b}>{b}</p>
                      ))}
                    </CardContent>
                  </Card>
                ))}
            </div>
          )}

          <h3 className="pt-6 text-xl font-semibold">Cost per million output tokens</h3>
          <p className="max-w-3xl text-muted-foreground">
            Hourly price divided by each setup's best measured throughput at concurrency 1–128. Prices are list prices on
            Nov 5, 2026 (MI325X: Dec 26, 2026).
            {pending && " H100 rows appear once the H100 sweep for this model has run."}
          </p>
          <div className="grid gap-4 lg:grid-cols-[1.2fr_1fr]">
            <Card>
              <CardContent>
                <CostChart rows={costRows} />
              </CardContent>
            </Card>
            <div className="overflow-x-auto rounded-lg border">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Setup</TableHead>
                    <TableHead className="text-right">Per hour</TableHead>
                    <TableHead className="text-right">Per 1M tokens</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {costRows.map((r) => (
                    <TableRow key={r.setup}>
                      <TableCell className="whitespace-normal">{r.setup}</TableCell>
                      <TableCell className="text-right">${r.hourly.toFixed(2)}</TableCell>
                      <TableCell className="text-right font-medium">${r.perM.toFixed(2)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </div>

          <h3 className="pt-6 text-xl font-semibold">Output quality</h3>
          {data.quality.tpu ? (
            <p className="max-w-3xl text-muted-foreground">
              We compared the greedy outputs for {data.quality.tpu.images} frames against H100 BF16. "Field agreement"
              parses the <code className="rounded bg-neutral-100 px-1">- Field: value</code> lines of the scene report and
              checks whether both backends wrote the same value. This measures agreement between backends, not accuracy
              against ground truth. Greedy outputs changed slightly between TorchTPU 0.32 and 0.34, so both are shown.
            </p>
          ) : (
            <p className="max-w-3xl text-muted-foreground">
              Output agreement is measured against H100 BF16, and that run is still pending for {model.short}. The TPU and
              MI325X outputs below are the raw greedy results from the sweep.
            </p>
          )}
          {data.quality.tpu && (
          <div className="overflow-x-auto rounded-lg border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Compared with H100 BF16</TableHead>
                  <TableHead className="text-right">Identical outputs</TableHead>
                  <TableHead className="text-right">Character similarity</TableHead>
                  <TableHead className="text-right">Identical prefix</TableHead>
                  <TableHead className="text-right">Field agreement</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {[
                  { name: "TPU v6e-4, BF16, TorchTPU 0.34", q: data.quality.tpu, strong: true },
                  ...(data.quality.tpu032
                    ? [{ name: "TPU v6e-4, BF16, TorchTPU 0.32 (Nov 5)", q: data.quality.tpu032, strong: false }]
                    : []),
                  ...(data.quality.fp8 ? [{ name: "H100, FP8", q: data.quality.fp8, strong: false }] : []),
                  ...(data.quality.amd ? [{ name: "MI325X, BF16, vLLM 0.34", q: data.quality.amd, strong: true }] : []),
                  ...(data.quality.amdFp8 ? [{ name: "MI325X, FP8, vLLM 0.32", q: data.quality.amdFp8, strong: false }] : []),
                  ...(data.quality.amd032
                    ? [{ name: "MI325X, BF16, vLLM 0.32 (see AMD section)", q: data.quality.amd032, strong: false }]
                    : []),
                  ...(data.quality.h100v034
                    ? [{ name: "H100, BF16, vLLM 0.34 (same GPU, newer vLLM)", q: data.quality.h100v034, strong: false }]
                    : []),
                  ...(data.quality.h100v032
                    ? [{ name: "H100, BF16, vLLM 0.32 (same GPU, older vLLM)", q: data.quality.h100v032, strong: false }]
                    : []),
                ].map(({ name, q, strong }) => (
                  <TableRow key={name}>
                    <TableCell className={strong ? "font-medium" : ""}>{name}</TableCell>
                    <TableCell className={`text-right ${strong ? "font-semibold" : ""}`}>
                      {q.exact_match.replace("/", " / ")}
                    </TableCell>
                    <TableCell className="text-right">{q.mean_char_similarity.toFixed(3)}</TableCell>
                    <TableCell className="text-right">{(q.mean_identical_prefix_frac * 100).toFixed(1)}%</TableCell>
                    <TableCell className={`text-right ${strong ? "font-semibold" : ""}`}>{q.field_agreement}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          )}
          <ExampleViewer key={modelId} examples={data.examples} />
        </Section>

        <Separator />

        <Section id="setup" eyebrow="Setup" title="Three serving stacks, two models">
          <div className="grid gap-4 md:grid-cols-2">
            {(Object.values(MODELS) as ModelInfo[])
              .filter((m) => results[m.id])
              .map((m) => (
                <Card key={m.id}>
                  <CardHeader>
                    <CardTitle>
                      <a className="underline" href={`https://huggingface.co/${m.hf}`} target="_blank" rel="noreferrer">
                        {m.name}
                      </a>
                    </CardTitle>
                    <CardDescription>{m.summary}</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-2 text-sm">
                      <dt className="text-muted-foreground">Architecture</dt>
                      <dd>{m.architecture}</dd>
                      <dt className="text-muted-foreground">Weights</dt>
                      <dd>{m.weights}</dd>
                      <dt className="text-muted-foreground">Model flags</dt>
                      <dd className="break-all">
                        <code>{m.modelArgs || "none"}</code>
                      </dd>
                      <dt className="text-muted-foreground">Request</dt>
                      <dd className="break-all">
                        <code>{m.requestExtra ?? "default chat template"}</code>
                      </dd>
                      {m.plugin && (
                        <>
                          <dt className="text-muted-foreground">Plugin</dt>
                          <dd>{m.plugin}</dd>
                        </>
                      )}
                    </dl>
                  </CardContent>
                </Card>
              ))}
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            <Card className="border-t-4 border-t-[#1a73e8]">
              <CardHeader>
                <CardTitle>TPU side</CardTitle>
                <CardDescription>Google Kubernetes Engine, Spot</CardDescription>
              </CardHeader>
              <CardContent>
                <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-2 text-sm">
                  <dt className="text-muted-foreground">Hardware</dt>
                  <dd>TPU v6e-4 (Trillium): 4 chips, 2x2 topology, 128 GB HBM</dd>
                  <dt className="text-muted-foreground">Node</dt>
                  <dd>
                    <code>ct6e-standard-4t</code> Spot pool, us-east1-d
                  </dd>
                  <dt className="text-muted-foreground">Image</dt>
                  <dd>
                    <code>vllm/vllm-torchtpu:v0.34.0</code> (Nov 5: <code>v0.32.0</code>)
                  </dd>
                  <dt className="text-muted-foreground">Parallelism</dt>
                  <dd>Tensor parallel 4</dd>
                  <dt className="text-muted-foreground">Batching</dt>
                  <dd>
                    max-num-seqs 128 (256 for the Cosmos warm runs and for concurrency above 128), max-num-batched-tokens
                    4096, memory utilization 0.90
                  </dd>
                  <dt className="text-muted-foreground">Price</dt>
                  <dd>$0.671 per chip-hour Spot = $2.68/h</dd>
                </dl>
              </CardContent>
            </Card>
            <Card className="border-t-4 border-t-[#5b8f00]">
              <CardHeader>
                <CardTitle>H100 side</CardTitle>
                <CardDescription>Modal serverless GPU</CardDescription>
              </CardHeader>
              <CardContent>
                <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-2 text-sm">
                  <dt className="text-muted-foreground">Hardware</dt>
                  <dd>1x NVIDIA H100 80 GB</dd>
                  <dt className="text-muted-foreground">Container</dt>
                  <dd>16 vCPU, 128 GiB RAM, weights on a Modal Volume</dd>
                  <dt className="text-muted-foreground">Image</dt>
                  <dd>
                    <code>vllm/vllm-openai:v0.32.0</code>
                  </dd>
                  <dt className="text-muted-foreground">Parallelism</dt>
                  <dd>Single GPU</dd>
                  <dt className="text-muted-foreground">Batching</dt>
                  <dd>max-num-seqs 128 (256 for FP8), max-num-batched-tokens 8192, memory utilization 0.95</dd>
                  <dt className="text-muted-foreground">Price</dt>
                  <dd>$3.95/h GPU only, $5.73/h with the container as run</dd>
                </dl>
              </CardContent>
            </Card>
            <Card className="border-t-4 border-t-[#c5221f]">
              <CardHeader>
                <CardTitle>AMD side</CardTitle>
                <CardDescription>DigitalOcean GPU VM, on-demand</CardDescription>
              </CardHeader>
              <CardContent>
                <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-2 text-sm">
                  <dt className="text-muted-foreground">Hardware</dt>
                  <dd>1x AMD Instinct MI325X, 256 GB HBM3E</dd>
                  <dt className="text-muted-foreground">VM</dt>
                  <dd>
                    <code>gpu-mi325x1-256gb</code>, 20 vCPU, 160 GB RAM, nyc2
                  </dd>
                  <dt className="text-muted-foreground">Image</dt>
                  <dd>
                    <code>vllm/vllm-openai-rocm:v0.34.0</code> (FP8 and checks: <code>v0.32.0</code>)
                  </dd>
                  <dt className="text-muted-foreground">Parallelism</dt>
                  <dd>Single GPU</dd>
                  <dt className="text-muted-foreground">Batching</dt>
                  <dd>max-num-seqs 256, max-num-batched-tokens 8192, memory utilization 0.95</dd>
                  <dt className="text-muted-foreground">Price</dt>
                  <dd>$3.80/h for the whole VM</dd>
                </dl>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Serving flags shared by all backends and both models</CardTitle>
              <CardDescription>
                Prefix caching and the multimodal processor cache are off so every request does full prefill work. Only
                the model path and the model-specific flags above change between models.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <Code title={`vllm serve (TPU variant, ${model.short})`}>{`vllm serve ${model.serveTarget} \\
  --served-model-name ${modelId === "cosmos3" ? "cosmos3-super-reasoner" : "qwen3.8-27b"} \\${
    model.modelArgs ? `\n  ${model.modelArgs} \\` : ""
  }
  --generation-config vllm --max-model-len 4096 \\
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \\
  --no-enable-prefix-caching --mm-processor-cache-gb 0 --async-scheduling \\
  --tensor-parallel-size 4 --max-num-seqs 128 --max-num-batched-tokens 4096 \\
  --gpu-memory-utilization 0.90 --port 8000`}</Code>
            </CardContent>
          </Card>

          <Card className="border-amber-300 bg-amber-50/60">
            <CardHeader>
              <CardTitle>Gotchas we hit</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm">
              <p>
                <strong>Cosmos3: the model directory name matters on TPU.</strong> vllm-torchtpu applies its Qwen3-VL TPU
                patches only when the model path or architecture name contains{" "}
                <code className="rounded bg-amber-100 px-1">qwen3vl</code>. Cosmos3's architecture name does not, so the
                weights are downloaded to <code className="rounded bg-amber-100 px-1">/dev/shm/cosmos3-super-qwen3vl</code>.
              </p>
              <p>
                <strong>Qwen3.8: turn thinking off for a fixed-length benchmark.</strong> Its chat template thinks by
                default, which would spend the 150-token budget on reasoning text. Requests pass{" "}
                <code className="rounded bg-amber-100 px-1">{`chat_template_kwargs: {enable_thinking: false}`}</code>.
              </p>
            </CardContent>
          </Card>
        </Section>

        <Separator />

        <Section id="method" eyebrow="Method" title="Keeping the comparison fair">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {[
              [
                "Same precision",
                "BF16 on all three. TPU v6e has no FP8 hardware and NVIDIA validates this model only in BF16. FP8 on the GPUs is shown as a reference, not as the comparison.",
              ],
              [
                "Same flags and plugin",
                "The same vendored vllm-cosmos3 plugin, model override and serving flags everywhere. The H100 ran vLLM 0.32.0 for Cosmos3-Super and 0.34.0 for Qwen3.8-27B, the MI325X 0.34.0; TPU numbers use vLLM TorchTPU 0.34.0, with 0.32.0 shown in the update.",
              ],
              [
                "Warm before scoring",
                "One unscored pass over every concurrency level compiles all TPU programs first. Compile counters are checked before and after each scored level.",
              ],
              [
                "Same workload",
                "64 Argoverse 2 front-camera frames resized to 576x768, cycled in order, with one fixed 1,015-token scene-report prompt.",
              ],
              [
                "Fixed output length",
                "Greedy decoding (temperature 0, seed 0) with min_tokens = max_tokens = 150, so every request produces exactly 150 tokens.",
              ],
              [
                "Same load generator",
                "bench_client.py: streaming /v1/chat/completions, closed loop. After the warm pass, each level has an unscored round of c requests, then max(24, 3c) scored requests.",
              ],
              [
                "Best-vs-best cost",
                "Each setup is priced at its own best throughput level, so neither side is penalized for a concurrency it handles badly.",
              ],
            ].map(([t, d]) => (
              <Card key={t}>
                <CardHeader>
                  <CardTitle className="text-base">{t}</CardTitle>
                </CardHeader>
                <CardContent className="text-sm text-muted-foreground">{d}</CardContent>
              </Card>
            ))}
          </div>
          <Card>
            <CardHeader>
              <CardTitle>Metrics</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <ul className="list-disc space-y-1 pl-5">
                <li>Output throughput: total generated tokens / scored wall-clock seconds.</li>
                <li>Time to first token (TTFT): from request send to first streamed token, p50 and p99.</li>
                <li>Per-token latency: (end-to-end − TTFT) / (tokens − 1), p50 and p99.</li>
                <li>Quality: exact match, character similarity, identical-prefix length and field agreement vs H100 BF16.</li>
              </ul>
            </CardContent>
          </Card>
        </Section>

        <Separator />

        <Section id="capacity" eyebrow="Getting a TPU" title="Capacity was the hard part, not the software">
          <p className="max-w-3xl text-muted-foreground">
            The serving stack worked the first time a node stayed up. Getting a 4-chip v6e slice that stayed up took most
            of the night. Times are Pacific, Nov 5, 2026.
          </p>
          <ol className="relative space-y-4 border-l-2 border-neutral-200 pl-6">
            {timeline.map((t) => (
              <li key={t.when} className="relative">
                <span
                  className={`absolute top-1.5 -left-[31px] size-3.5 rounded-full border-2 border-white ${
                    t.tone === "good" ? "bg-green-600" : t.tone === "warn" ? "bg-amber-500" : "bg-red-500"
                  }`}
                />
                <p className="text-xs font-medium text-muted-foreground">{t.when}</p>
                <p className="font-medium">{t.what}</p>
                <p className="text-sm text-muted-foreground">{t.outcome}</p>
              </li>
            ))}
          </ol>
          <Card>
            <CardHeader>
              <CardTitle>Making Spot survivable</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm text-muted-foreground">
              <p>
                <code>race.sh</code> waited on both a Flex-start cluster and a Spot cluster, kept whichever produced a TPU
                node first, and deleted the other. <code>drive_gke_resumable.sh</code> runs one concurrency level at a
                time and copies each result off the pod, so a preemption only loses the level in flight; on pod loss it
                recreates the pod and resumes.
              </p>
              <p>
                Server start took about 12 minutes, of which about 6.5 were TorchTPU compilation. Persisting the compile
                cache to a disk or GCS would make each preemption restart much cheaper.
              </p>
              <p>
                The Qwen3.8-27B TPU sweep used the same GKE Spot setup. Its first two bring-ups were interrupted before the
                server was ready; the third, on a new node, was serving after 431 s and finished all six levels, 768/768
                requests OK, in under six minutes.
              </p>
            </CardContent>
          </Card>
        </Section>

        <Separator />

        <Section id="reproduce" eyebrow="Reproduce" title="Run it yourself">
          <p className="max-w-3xl text-muted-foreground">
            Everything is in the{" "}
            <a className="underline" href={`${REPO_URL}/tree/main/benchmark`} target="_blank" rel="noreferrer">
              benchmark/
            </a>{" "}
            folder of the repository. You need a GCP project with Spot TPU v6e quota in a zone that has stock, the{" "}
            <code>gcloud</code> and <code>kubectl</code> CLIs, and for the H100 side a Modal account.
          </p>
          <Code title="1. Stage the kit (downloads the 64 test frames from public S3)">{`git clone ${REPO_URL}.git && cd tpu-vs-h100-llm-bench
bash benchmark/stage.sh          # assembles /tmp/bench`}</Code>
          <Code title="2. Create a GKE cluster with a Spot v6e-4 node pool">{`export PROJECT=your-project ZONE=us-east1-d
gcloud container clusters create cosmos-spot --project=$PROJECT --location=$ZONE \\
  --node-locations=$ZONE --machine-type=e2-medium --num-nodes=1
gcloud container node-pools create tpu --project=$PROJECT --location=$ZONE \\
  --cluster=cosmos-spot --node-locations=$ZONE \\
  --machine-type=ct6e-standard-4t --num-nodes=1 --spot
gcloud container clusters get-credentials cosmos-spot --project=$PROJECT --location=$ZONE`}</Code>
          <Code title="3. Run the resumable TPU sweep with a warm pass, then delete the cluster">{`WARM_PASS=1 TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0 \\
  bash /tmp/bench/k8s/drive_gke_resumable.sh \\
  gke_\${PROJECT}_\${ZONE}_cosmos-spot v6e-4-bf16
# results: /tmp/bench/out/v6e-4-bf16/result_v6e-4-bf16.json
gcloud container clusters delete cosmos-spot --project=$PROJECT --location=$ZONE --quiet`}</Code>
          <Code title="4. Run the H100 side on Modal">{`cd /tmp/bench
modal run modal_app.py --mode download       # 129 GB of shards into a Modal Volume
modal run modal_app.py --variant bf16        # writes result_h100_bf16.json
modal run modal_app.py --variant fp8         # optional reference`}</Code>
          <Code title="5. Run the AMD side on a one-GPU ROCm VM with Docker">{`RUNS="cosmos3:bf16:v0.34.0 qwen38:bf16:v0.34.0" bash benchmark/amd-instinct/run_amd.sh
# results: /mnt/bench/results; destroy the VM afterwards, it bills even when powered off`}</Code>
          <Code title="6. Compare outputs">{`python benchmark/tools/compare_quality.py \\
  benchmark/results/result_h100_bf16.json \\
  benchmark/results/result_v6e-4-bf16.json benchmark/results/result_h100_fp8.json`}</Code>
          <p className="text-sm text-muted-foreground">
            A Spot v6e-4 costs about $2.68/h; the full TPU run (node up, weights, compile, sweep) fits in under an hour.
            Always delete the cluster when the sweep finishes.
          </p>
        </Section>

        <Separator />

        <Section id="lessons" eyebrow="Lessons" title="Takeaways for TPU builders">
          <div className="grid gap-4 md:grid-cols-2">
            {[
              [
                "Prefer GKE Spot over bare Spot TPU VMs",
                "In our run, GKE Spot in us-east1-d delivered a node in ~8 minutes and held it for the whole job, while three Cloud TPU API Spot VMs were each preempted within 16 minutes.",
              ],
              [
                "Design for preemption from the start",
                "Checkpoint results per step, detach long-running servers from kubectl exec, and make drivers idempotent so they resume instead of restart.",
              ],
              [
                "Warm up before you measure",
                "A ready server has not compiled every batch shape yet. Run one unscored pass over all load levels and check the compile counters before scoring; for us it moved the peaks by 1.5x and 2.3x.",
              ],
              [
                "Cache compilation",
                "TorchTPU compiles for several minutes at start and again for each new shape. Put the cache on a persistent disk or GCS before you rely on Spot.",
              ],
              [
                "Memory headroom is a TPU advantage for VLM serving",
                "128 GB across four chips leaves room for a 200k-token KV cache with a 65 GB model, which is what lets throughput keep scaling under load.",
              ],
              [
                "Check the model-path heuristics",
                "vllm-torchtpu keys some model-specific patches off the path or architecture name. Derived models may need a directory name that triggers them.",
              ],
              [
                "Compare at matched precision",
                "FP8 on H100 is faster but changes outputs noticeably on this model. Comparing TPU BF16 to GPU FP8 would mix a hardware question with a numerics question.",
              ],
            ].map(([t, d]) => (
              <Card key={t}>
                <CardHeader>
                  <CardTitle className="text-base">{t}</CardTitle>
                </CardHeader>
                <CardContent className="text-sm text-muted-foreground">{d}</CardContent>
              </Card>
            ))}
          </div>
          <Card className="bg-neutral-50">
            <CardHeader>
              <CardTitle className="text-base">Limits of this study</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground">
              <ul className="list-disc space-y-1 pl-5">
                <li>
                  One run per backend, one workload shape (single image, 1,457 prompt tokens for Cosmos3-Super and 1,492
                  for Qwen3.8-27B, 150 output tokens).
                </li>
                <li>Qwen3.8-27B formats its report less consistently than Cosmos3-Super, so its field agreement is lower between any two runs, including two H100 runs.</li>
                <li>The MI325X FP8 run is on vLLM 0.32, where BF16 outputs also drifted from the H100, so treat its quality figure with care.</li>
                <li>Two replicas of two chips each could not run on v6e-4 with torch_tpu 0.2.0 and libtpu 0.0.50.</li>
                <li>Outputs are capped at 150 tokens, so quality covers only the first three report sections.</li>
                <li>Quality is agreement with H100 BF16, not accuracy against ground truth.</li>
                <li>
                  A v6e-4 (four chips) is compared with one H100; the per-chip picture is different, and the cost per token
                  is the fairer headline.
                </li>
                <li>Prices are list prices on Nov 5, 2026 (AMD: Dec 26, 2026) and change often, especially Spot.</li>
              </ul>
            </CardContent>
          </Card>
        </Section>
      </main>

      <footer className="border-t bg-neutral-50">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-8 text-sm text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <p>
            Test images: Argoverse 2 (CC BY-NC-SA 4.0). Models: nvidia/Cosmos3-Super (OpenMDW-1.1), Qwen/Qwen3.8-27B.
            Built for TPU Builders.
          </p>
          <a href={REPO_URL} target="_blank" rel="noreferrer" className="flex items-center gap-1 hover:text-neutral-900">
            Source and raw data <ArrowUpRight className="size-4" />
          </a>
        </div>
      </footer>
    </div>
  )
}
