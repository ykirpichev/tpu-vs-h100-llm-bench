export function fmt(v: number | null | undefined, digits = 0): string {
  return v == null ? "–" : v.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits })
}

export function fmtMoney(n: number | null | undefined): string {
  return n == null ? "–" : `$${fmt(n, 2)}`
}

export function fmtSeconds(v: number | null | undefined): string {
  return v == null ? "–" : `${fmt(v, v < 10 ? 1 : 0)} s`
}

/** "229/254 (90.2%)" → "90%" */
export function fmtShare(s: string | null | undefined): string {
  const m = s?.match(/\(([\d.]+)%\)/)
  return m ? `${Math.round(Number(m[1]))}%` : "–"
}
