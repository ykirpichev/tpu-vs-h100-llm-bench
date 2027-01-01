import { DataTable, Ext, Section, Stacked } from "@/components/page"
import type { Setup } from "@/data"
import { fmtMoney } from "@/format"
import { MODELS } from "@/models"
import { TIERS, perMillion, type PriceTier } from "@/pricing"
import { MODEL_IDS, bestOf } from "@/setups"

const GROUPS: { id: PriceTier["group"]; label: string; setup: Setup }[] = [
  { id: "tpu", label: "TPU v6e-4 on Google Cloud, four chips", setup: "tpu" },
  { id: "amd", label: "MI325X on DigitalOcean", setup: "amd" },
  { id: "h100-modal", label: "H100 on Modal", setup: "h100" },
  { id: "h100-gcp", label: "H100 on Google Cloud, one eighth of an A3 High machine", setup: "h100" },
]

/** Source strings hold a URL and a note, such as a SKU. Show the note as the link text. */
function Source({ text }: { text: string }) {
  const url = text.match(/https:\/\/\S+/)?.[0]
  if (!url) return <>{text}</>
  const note = text.replace(url, "").replace(/^[\s·]+/, "").replace(/^\((.*)\)$/, "$1")
  return <Ext href={url}>{note || "Price list"}</Ext>
}

export function Prices() {
  return (
    <Section
      id="pricing"
      title="Cost per million output tokens by pricing tier"
      intro="Each cost is the hourly list price divided by the best BF16 throughput from the summary. TPU, Modal and DigitalOcean prices are from Dec 31, 2026, and Google Cloud H100 prices are from Nov 5, 2026."
    >
      <DataTable
        minWidth={760}
        columns={[
          { label: "Tier", className: "w-72" },
          { label: "Per hour", numeric: true },
          ...MODEL_IDS.map((m) => ({ label: MODELS[m].short, numeric: true })),
          { label: "Region and source", className: "pl-8" },
        ]}
        groups={GROUPS.map((g) => ({
          label: g.label,
          rows: TIERS.filter((t) => t.group === g.id).map((t) => ({
            key: t.id,
            cells: [
              <Stacked main={t.label} sub={t.note ?? t.unit} />,
              fmtMoney(t.hourly),
              ...MODEL_IDS.map((m) => <span className="font-medium">{fmtMoney(perMillion(t.hourly, bestOf(m, g.setup).tps))}</span>),
              <span className="text-xs text-muted-foreground">
                {t.region}
                <span className="block break-words">
                  <Source text={t.source} />
                </span>
              </span>,
            ],
          })),
        }))}
      />
      <p className="max-w-3xl text-[15px] leading-relaxed text-muted-foreground">
        Measurements used TPU Spot, H100 on Modal and MI325X on demand. Costs for the other tiers assume the same throughput. Commitment prices require a contract.
      </p>
    </Section>
  )
}
