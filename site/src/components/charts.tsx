import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"

import { Swatch } from "@/components/page"
import type { Level } from "@/data"
import { fmt } from "@/format"
import type { Row } from "@/setups"

export type BarGroup = { label: string; bars: { row: Row; value: number; title: string }[] }

/** Horizontal bars as plain HTML, so labels never clip and the chart works at any width. */
export function Bars({ groups, max, format }: { groups: BarGroup[]; max: number; format: (v: number) => string }) {
  return (
    <div className="space-y-5">
      {groups.map((g) => (
        <div key={g.label}>
          <p className="mb-2 text-[13px] text-muted-foreground">{g.label}</p>
          <ul className="space-y-2">
            {g.bars.map(({ row, value, title }) => (
              <li key={row.key} title={title} className="grid grid-cols-[7.5rem_1fr] items-center gap-3 rounded hover:bg-neutral-50 sm:grid-cols-[9.5rem_1fr]">
                <span className="text-sm leading-tight">
                  {row.name} <span className="block text-xs text-muted-foreground sm:inline sm:text-sm">{row.detail}</span>
                </span>
                <span className="flex items-center gap-2">
                  <span className="h-5 rounded-r" style={{ width: `calc((100% - 4rem) * ${value / max})`, background: row.color }} />
                  <span className="text-sm font-medium tabular-nums">{format(value)}</span>
                </span>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  )
}

export type Series = { key: keyof Level; name: string; color: string; dashed?: boolean }

export function Legend({ series }: { series: Series[] }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
      {series.map((s) => (
        <li key={s.key} className="flex items-center">
          <Swatch color={s.color} />
          {s.name}
        </li>
      ))}
    </ul>
  )
}

/** Round axis steps from 0 to at least `top`, with 3 to 6 of them. */
export function ticksFor(top: number): number[] {
  const power = 10 ** Math.floor(Math.log10(top))
  const step = [0.2, 0.25, 0.5, 1, 2].map((s) => s * power).find((s) => top / s <= 6) ?? power
  return Array.from({ length: Math.ceil(top / step) + 1 }, (_, i) => i * step)
}

export function LoadChart({ levels, series, unit, digits = 0, ticks }: { levels: Level[]; series: Series[]; unit: string; digits?: number; ticks: number[] }) {
  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={levels} margin={{ top: 8, right: 12, bottom: 22, left: 0 }}>
          <CartesianGrid stroke="#e5e5e5" vertical={false} />
          <XAxis
            dataKey="concurrency"
            type="category"
            tick={{ fontSize: 12, fill: "#666" }}
            tickLine={false}
            axisLine={{ stroke: "#a3a3a3" }}
            label={{ value: "Concurrent requests", position: "insideBottom", offset: -14, fontSize: 12, fill: "#666" }}
          />
          <YAxis
            tick={{ fontSize: 12, fill: "#666" }}
            tickFormatter={(v) => fmt(Number(v))}
            tickLine={false}
            axisLine={false}
            width={44}
            domain={[0, ticks[ticks.length - 1]]}
            ticks={ticks}
          />
          <Tooltip
            isAnimationActive={false}
            contentStyle={{ fontSize: 13, borderRadius: 8, borderColor: "#e5e5e5" }}
            itemStyle={{ color: "#191919" }}
            formatter={(v, name) => [v == null ? "not run" : `${fmt(Number(v), digits)} ${unit}`, name]}
            labelFormatter={(l) => `${l} concurrent requests`}
          />
          {series.map((s) => (
            <Line
              key={s.key}
              type="linear"
              dataKey={s.key}
              name={s.name}
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? "5 4" : undefined}
              dot={{ r: 4, fill: s.color, stroke: "#fff", strokeWidth: 2, strokeDasharray: "" }}
              activeDot={{ r: 5 }}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
