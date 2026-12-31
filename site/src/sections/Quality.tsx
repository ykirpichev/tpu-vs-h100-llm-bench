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
  { key: "amdFp8", name: "MI325X, FP8", detail: "Per-channel, vLLM 0.36" },
  { key: "fp8", name: "H100, FP8", detail: "Per-tensor, vLLM 0.32 for Cosmos3-Super, 0.34 for Qwen3.8-27B" },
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
            Same image, prompt and greedy decoding. Lines that differ from the H100 BF16 output are highlighted. Every output stops at 150 tokens.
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
      title="In BF16 the outputs agree about as well as two H100 runs do; FP8 mostly drifts further"
      intro="Each model writes a structured scene report for 24 test images. We compare every field with the H100's BF16 report. This measures agreement between accelerators, not whether the answer is right."
    >
      <DataTable
        minWidth={620}
        spans={[["", 1], ...MODEL_IDS.map((m): [string, number] => [MODELS[m].short, 2])]}
        columns={[
          { label: "Compared with H100 BF16" },
          ...MODEL_IDS.flatMap(() => [
            { label: "Fields matching", numeric: true },
            { label: "Identical reports", numeric: true },
          ]),
        ]}
        groups={[
          {
            rows: [
              ...ROWS.map((r) => ({ ...r, of: () => r.key })),
              { key: "repeat", name: "H100, BF16, second run", detail: "The same GPU type on another vLLM version", of: (m: ModelId) => H100_REPEAT[m] },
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
          <>Qwen3.8-27B words its reports less consistently, so any two runs agree less, even on the same GPU type.</>,
          <>The MI325X FP8 row is its fastest setup. The H100 FP8 row comes from earlier runs, because its fastest ones did not save their outputs.</>,
        ]}
      />
      <div>
        {MODEL_IDS.map((id) => (
          <Disclosure key={id} title={`${MODELS[id].short}: compare the outputs`} hint="Two images, four setups">
            <Examples examples={results[id].examples} />
          </Disclosure>
        ))}
      </div>
    </Section>
  )
}
