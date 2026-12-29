import { useEffect, useState, type ReactNode } from "react"
import { Check, ChevronRight, Copy } from "lucide-react"

import { cn } from "@/lib/utils"

export function Section({ id, title, intro, children }: { id: string; title: string; intro?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-16 border-t py-12 sm:py-16">
      <h2 className="max-w-3xl text-2xl font-semibold tracking-tight text-balance sm:text-3xl">{title}</h2>
      {intro && <p className="mt-3 max-w-2xl text-base leading-relaxed text-pretty text-muted-foreground">{intro}</p>}
      <div className="mt-8 space-y-8">{children}</div>
    </section>
  )
}

export function Ext({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className="text-foreground underline decoration-neutral-300 underline-offset-4 hover:decoration-current">
      {children}
    </a>
  )
}

export function Notes({ items }: { items: ReactNode[] }) {
  return (
    <ul className="max-w-3xl list-disc space-y-2 pl-5 text-[15px] leading-relaxed text-muted-foreground marker:text-neutral-300 [&_strong]:font-medium [&_strong]:text-foreground">
      {items.map((n, i) => (
        <li key={i}>{n}</li>
      ))}
    </ul>
  )
}

/** Collapsed block. A link to its id opens it. */
export function Disclosure({ id, title, hint, children }: { id?: string; title: string; hint?: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (!id) return
    const sync = () => {
      if (window.location.hash !== `#${id}`) return
      setOpen(true)
      requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView())
    }
    sync()
    window.addEventListener("hashchange", sync)
    return () => window.removeEventListener("hashchange", sync)
  }, [id])
  return (
    <details id={id} open={open} onToggle={(e) => setOpen(e.currentTarget.open)} className="group scroll-mt-16 border-b first:border-t">
      <summary className="flex cursor-pointer list-none items-center gap-2 py-3.5 [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-90" />
        <span className="font-medium">{title}</span>
        {hint && <span className="ml-auto hidden text-sm text-muted-foreground sm:inline">{hint}</span>}
      </summary>
      <div className="space-y-6 pt-2 pb-8 sm:pl-6">{children}</div>
    </details>
  )
}

export type Column = { label: ReactNode; numeric?: boolean; className?: string }
export type TableGroup = { label?: string; rows: { key: string; cells: ReactNode[] }[] }

/**
 * The one table style on the page. Wide tables scroll sideways inside their own box, and the first column stays in view.
 * `spans` adds a header row above the columns: [label, number of columns].
 */
export function DataTable({ columns, groups, spans, minWidth }: { columns: Column[]; groups: TableGroup[]; spans?: [string, number][]; minWidth?: number }) {
  const first = "sticky left-0 z-10 bg-background pl-0"
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm" style={{ minWidth }}>
        <thead className="text-left align-bottom text-[13px] text-muted-foreground">
          {spans && (
            <tr>
              {spans.map(([label, n], i) => (
                <th key={i} colSpan={n} scope="colgroup" className={cn("px-3 pb-1 font-medium text-foreground last:pr-0", i === 0 && first)}>
                  {label && <span className="block border-b border-neutral-300 pb-1 text-center">{label}</span>}
                </th>
              ))}
            </tr>
          )}
          <tr className="border-b border-neutral-400">
            {columns.map((c, i) => (
              <th key={i} scope="col" className={cn("px-3 py-2 font-normal last:pr-0", c.numeric && "text-right whitespace-nowrap", i === 0 && first, c.className)}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        {groups.map((g, gi) => (
          <tbody key={g.label ?? gi}>
            {g.label && (
              <tr>
                <th colSpan={columns.length} scope="rowgroup" className="pt-5 pb-1.5 text-left text-[13px] font-medium text-foreground">
                  <span className="sticky left-0">{g.label}</span>
                </th>
              </tr>
            )}
            {g.rows.map((r) => (
              <tr key={r.key} className="border-b border-neutral-200 align-top">
                {r.cells.map((c, i) => (
                  <td key={i} className={cn("px-3 py-2.5 last:pr-0", columns[i].numeric && "text-right whitespace-nowrap tabular-nums", i === 0 && first, columns[i].className)}>
                    {c}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        ))}
      </table>
    </div>
  )
}

/** A value with a quieter second line under it. */
export function Stacked({ main, sub, strong }: { main: ReactNode; sub?: ReactNode; strong?: boolean }) {
  return (
    <>
      <span className={strong ? "font-semibold" : ""}>{main}</span>
      {sub && <span className="block text-xs font-normal text-muted-foreground">{sub}</span>}
    </>
  )
}

export function Swatch({ color }: { color: string }) {
  return <span aria-hidden="true" className="mr-2 inline-block size-2.5 rounded-[3px]" style={{ background: color }} />
}

export function Code({ children, title }: { children: string; title: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="overflow-hidden rounded-lg border bg-neutral-50">
      <div className="flex items-center justify-between gap-3 border-b px-4 py-2 text-[13px] text-muted-foreground">
        <span>{title}</span>
        <button
          type="button"
          className="flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 hover:bg-neutral-200 hover:text-foreground"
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
