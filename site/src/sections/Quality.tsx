import { useState } from "react"

import { DataTable, Disclosure, Notes, Section, Stacked } from "@/components/page"
import { Button } from "@/components/ui/button"
import { results, type Example, type ModelData } from "@/data"
import { fmtShare } from "@/format"
import { MODELS } from "@/models"
import { COLORS, MODEL_IDS, type ModelId } from "@/setups"

const ROWS: { key: keyof ModelData["quality"]; name: string; detail?: string }[] = [
  { key: "tpu", name: "TPU v6e-4, BF16", detail: "TorchTPU 0.34" },
  { key: "amd", name: "MI325X, BF16", detail: "vLLM 0.34" },
  { key: "tpuInt8", name: "TPU v6e-4, INT8", detail: "TorchTPU 0.34" },
  { key: "amdFp8", name: "MI325X, FP8", detail: "Per-channel, vLLM 0.36" },
  { key: "fp8", name: "H100, FP8", detail: "Per-channel, vLLM 0.36" },
]
const H100_REPEAT: Record<ModelId, keyof ModelData["quality"]> = { cosmos3: "h100v034", qwen38: "h100v032" }

function Examples({ examples }: { examples: Example[] }) {
  const [i, setI] = useState(0)
  const ex = examples[i]
  const refLines = new Set(ex.h100?.split("\n"))
  const panes = [
    { title: "H100, BF16 (reference)", text: ex.h100, color: COLORS.h100 },
    { title: "TPU v6e-4, BF16", text: ex.tpu, color: COLORS.tpu },
    { title: "MI325X, BF16", text: ex.amd, color: COLORS.amd },
    { title: "H100, FP8", text: ex.fp8, color: COLORS.h100 },
  ]
  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-4 sm:flex-row">
        <img
          src={`${import.meta.env.BASE_URL}examples/${ex.file}`}
          alt={`Street scene from a car's front camera, frame ${ex.file.slice(0, 3)}`}
          className="w-40 self-start rounded-md border"
          loading="lazy"
        />
        <div className="space-y-3">
          <p className="max-w-xl text-sm text-muted-foreground">
            All setups received the same image and prompt. Lines that differ from the H100 BF16 output are highlighted. Outputs end at 150 tokens by design.
          </p>
          <div className="flex gap-2">
            {examples.map((e, n) => (
              <Button key={e.file} size="sm" variant={n === i ? "default" : "outline"} aria-pressed={n === i} onClick={() => setI(n)}>
                Frame {e.file.slice(0, 3)}
              </Button>
            ))}
          </div>
          <p className="text-xs break-all text-muted-foreground">Argoverse 2, {ex.source}</p>
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {panes.map((p) => (
          <div key={p.title} className="rounded-md border">
            <p className="flex items-center gap-2 border-b px-3 py-2 text-[13px] font-medium">
              <span className="size-2.5 rounded-[3px]" style={{ background: p.color }} />
              {p.title}
            </p>
            <div className="max-h-80 overflow-y-auto px-3 py-2 font-mono text-xs leading-relaxed whitespace-pre-wrap">
              {p.text?.split("\n").map((line, n) => (
                <div key={n} className={line && !refLines.has(line) ? "bg-amber-100" : ""}>
                  {line || "\u00a0"}
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export function Quality() {
  return (
    <Section
      id="quality"
      title="BF16 outputs match across accelerators about as closely as repeat H100 runs"
      intro="Each model generates a structured scene report for 24 test images. Every field is compared with the report from the H100 in BF16. This measures agreement between accelerators, not accuracy."
    >
      <DataTable
        minWidth={620}
        spans={[["", 1], ...MODEL_IDS.map((m): [string, number] => [MODELS[m].short, 2])]}
        columns={[
          { label: "Reference: H100, BF16" },
          ...MODEL_IDS.flatMap(() => [
            { label: "Field agreement", numeric: true },
            { label: "Identical reports", numeric: true },
          ]),
        ]}
        groups={[
          {
            rows: [
              ...ROWS.map((r) => ({ ...r, of: () => r.key })),
              { key: "repeat", name: "H100, BF16, repeat run", detail: "On a different vLLM version", of: (m: ModelId) => H100_REPEAT[m] },
            ].map((r) => ({
              key: r.key,
              cells: [
                <Stacked main={<span className="font-medium">{r.name}</span>} sub={r.detail} />,
                ...MODEL_IDS.flatMap((m) => {
                  const q = results[m].quality[r.of(m)]
                  return [<span className="font-medium">{fmtShare(q?.field_agreement)}</span>, q ? q.exact_match.replace("/", " of ") : "–"]
                }),
              ],
            })),
          },
        ]}
      />
      <Notes
        items={[
          <>
            <strong>FP8 lowers agreement,</strong> most clearly on Cosmos3-Super, where it is 74 to 78% against 90 to 92% in BF16.
          </>,
          <>
            <strong>Qwen3.8-27B varies more between runs.</strong> Two H100 runs in BF16 agree on only 72% of fields, so small differences on this model are
            not meaningful.
          </>,
          <>
            <strong>INT8 on the TPU has the lowest agreement on Qwen3.8-27B,</strong> 65% against 69 to 72% for FP8 on the GPUs. Its reports read normally at
            every load tested. Check accuracy on your own task before using it.
          </>,
          <>
            <strong>FP8 rows use per-channel quantization on both GPUs.</strong> On Qwen3.8-27B the H100 row comes from a run with an 8,192-token batch. Its
            fastest run used 4,096 tokens and has no single-request outputs to compare. The sample outputs below show the earlier per-tensor FP8.
          </>,
        ]}
      />
      <div>
        {MODEL_IDS.map((id) => (
          <Disclosure key={id} title={`${MODELS[id].short}: sample outputs`} hint="Two images, four setups">
            <Examples examples={results[id].examples} />
          </Disclosure>
        ))}
      </div>
    </Section>
  )
}
