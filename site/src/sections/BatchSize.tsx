import { DataTable, Disclosure, Ext, Notes, Section, Stacked } from "@/components/page"
import { REPO_URL } from "@/config"
import { results, type BatchCell, type Setup, type TuningRow } from "@/data"
import { fmt, fmtMoney, fmtSeconds, fmtShare } from "@/format"
import { MODELS } from "@/models"
import { HOURLY, perMillion } from "@/pricing"
import { MODEL_IDS, type ModelId } from "@/setups"

const COLS = [
  ["amd", "MI325X"],
  ["h100", "H100"],
  ["amdFp8", "MI325X"],
  ["h100Fp8", "H100"],
] as const

const NAMES: Record<Setup, string> = { tpu: "TPU v6e-4", h100: "H100 BF16", h100Fp8: "H100 FP8", amd: "MI325X BF16", amdFp8: "MI325X FP8" }

function Cell({ cell, best }: { cell: BatchCell; best: number }) {
  if (cell == null) return <span className="text-muted-foreground">–</span>
  if (typeof cell === "string") return <span className="text-xs whitespace-normal text-muted-foreground">{cell}</span>
  return <Stacked main={fmt(cell.tps)} sub={fmtSeconds(cell.ttft)} strong={cell.tps === best} />
}

function TuningTable({ rows, hourly }: { rows: TuningRow[]; hourly: number }) {
  return (
    <DataTable
      minWidth={680}
      columns={[
        { label: "Setup" },
        { label: "Peak tokens/s", numeric: true },
        { label: "Requests", numeric: true },
        { label: "First token", numeric: true },
        { label: "Cost per 1M", numeric: true },
        { label: "Fields matching H100 BF16", numeric: true },
      ]}
      groups={[
        {
          rows: rows.map((r) => ({
            key: r.name,
            cells: [
              <Stacked main={r.name} sub={r.settings} />,
              r.peak == null ? "did not start" : fmt(r.peak),
              fmt(r.at),
              fmtSeconds(r.ttft),
              r.peak == null ? "–" : fmtMoney(perMillion(hourly, r.peak)),
              r.agreement ? fmtShare(r.agreement) : r.peak == null ? "–" : "reference",
            ],
          })),
        },
      ]}
    />
  )
}

function BatchTable({ id }: { id: ModelId }) {
  const { batch } = results[id]
  const top = (k: (typeof COLS)[number][0]) => Math.max(...batch.map((r) => (r[k] != null && typeof r[k] === "object" ? r[k].tps : 0)))
  return (
    <div className="min-w-0">
      <h3 className="mb-3 font-medium">{MODELS[id].short}</h3>
      <DataTable
        minWidth={420}
        spans={[
          ["", 1],
          ["BF16", 2],
          ["FP8", 2],
        ]}
        columns={[{ label: "Batch, tokens" }, ...COLS.map(([, label]) => ({ label, numeric: true }))]}
        groups={[
          {
            rows: batch.map((row) => ({
              key: String(row.tokens),
              cells: [fmt(row.tokens), ...COLS.map(([k]) => <Cell key={k} cell={row[k]} best={top(k)} />)],
            })),
          },
        ]}
      />
    </div>
  )
}

export function BatchSize() {
  return (
    <Section
      id="batch"
      title="Best batch size: 4,096 to 8,192 tokens on the H100, 8,192 on the MI325X"
      intro={
        <>
          Batch size is vLLM's <code className="text-[0.9em]">--max-num-batched-tokens</code>, the most tokens processed in one step. Each cell shows
          the best tokens per second over all loads tried, with the median wait for the first token under it. The fastest in each column is bold, and a
          dash means not run. These runs share one set of settings per GPU, so the later MI325X tuning below is not in them.
        </>
      }
    >
      <div className="grid gap-x-12 gap-y-10 lg:grid-cols-2">
        {MODEL_IDS.map((id) => (
          <BatchTable key={id} id={id} />
        ))}
      </div>
      <Notes
        items={[
          <>
            <strong>H100:</strong> bigger batches take memory away from running requests, so fewer fit and speed drops.
          </>,
          <>
            <strong>MI325X:</strong> batch size barely changes the speed, but bigger batches make people wait much longer for the first token. More
            requests at once do not help either: the GPU is already 100% busy at about 1,000 W.
          </>,
          <>
            <strong>FP8 is the largest gain on both GPUs,</strong> and it changes more of the output. See <a href="#quality" className="text-foreground underline decoration-neutral-300 underline-offset-4">output quality</a>.
          </>,
          <>
            <strong>Small gaps are noise.</strong> Repeat runs differ by 2 to 3%, and the same settings ran 7% faster on one MI325X VM than on another.
          </>,
        ]}
      />
      <div>
        <Disclosure id="amd" title="MI325X tuning runs" hint="Attention backend, batch size, FP8 type">
          {MODEL_IDS.map((id) => (
            <div key={id}>
              <h4 className="mb-2 font-medium">{MODELS[id].short}</h4>
              <TuningTable rows={results[id].amdTuning} hourly={HOURLY.mi325x} />
            </div>
          ))}
          <Notes
            items={[
              <>
                AMD's AITER attention adds 6 to 7% at 128 requests. All the batch size runs above use it.
              </>,
              <>
                <strong>Per-channel FP8 with AMD's own FP8 multiply is the fastest setup.</strong> At 256 requests on the same VM it gave 1,438 tok/s on
                Qwen3.8-27B, against 1,253 with the older FP8 setting, and 1,268 against 1,145 on Cosmos3-Super. It needs vLLM 0.36 and a small patch in{" "}
                <Ext href={`${REPO_URL}/blob/main/benchmark/amd-instinct/run_amd.sh`}>run_amd.sh</Ext>.
              </>,
              <>
                Do not use per-channel FP8 on vLLM 0.34 with its default settings. Qwen3.8-27B then repeats one word, so we dropped those speeds. For the
                runs shown here we read the answers at every load.
              </>,
              <>
                Keeping Qwen3.8-27B's recurrent state in BF16 (<code>--mamba-ssm-cache-dtype bfloat16</code>) brought its BF16 speed to 917 tok/s at 256
                requests. We did not try that setting on the H100.
              </>,
              <>
                In BF16, use vLLM 0.34 rather than 0.32 on AMD. It is no faster, but on 0.32 only 69% of Cosmos3-Super fields matched the H100, against 91% on 0.34.
                Turning off the AITER kernels on 0.32 raised that to 94%.
              </>,
              <>
                During the runs the GPU clock was about 1.3 to 1.5 GHz out of 2.1. A plain BF16 matrix multiply reached about 60% of the data sheet peak.
              </>,
              <>
                Raw data: <Ext href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/amd-mi325x`}>Cosmos3-Super</Ext> and{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/amd-mi325x`}>Qwen3.8-27B</Ext>.
              </>,
            ]}
          />
        </Disclosure>
        <Disclosure id="h100" title="H100 tuning runs" hint="Memory share, batch size, FP8">
          {MODEL_IDS.map((id) => (
            <div key={id}>
              <h4 className="mb-2 font-medium">{MODELS[id].short}</h4>
              <TuningTable rows={results[id].h100Tuning} hourly={HOURLY.h100} />
            </div>
          ))}
          <Notes
            items={[
              <>
                Cosmos3-Super in BF16 is short of memory. Giving vLLM 97% of the GPU instead of 95% lifts the peak by 10% on the same vLLM version.
              </>,
              <>
                Settings sized for the MI325X do not start in BF16. Cosmos3-Super has under 1 GiB left for its requests, and Qwen3.8-27B has room for at
                most 371 of the 512.
              </>,
              <>
                Raw data: <Ext href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/h100-tuning`}>Cosmos3-Super</Ext> and{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/h100-tuning`}>Qwen3.8-27B</Ext>.
              </>,
            ]}
          />
        </Disclosure>
        <Disclosure title="Every batch size run" hint="64 requests and up">
          {MODEL_IDS.map((id) => (
            <div key={id}>
              <h4 className="mb-2 font-medium">{MODELS[id].short}</h4>
              <DataTable
                minWidth={680}
                columns={[
                  { label: "Setup" },
                  { label: "Batch, tokens", numeric: true },
                  { label: "Requests", numeric: true },
                  { label: "Tokens/s", numeric: true },
                  { label: "Cost per 1M", numeric: true },
                  { label: "First token", numeric: true },
                  { label: "Time per token", numeric: true },
                ]}
                groups={[
                  {
                    rows: results[id].batchRuns.map((r, i) => ({
                      key: String(i),
                      cells: [
                        NAMES[r.setup],
                        fmt(r.tokens),
                        fmt(r.at),
                        fmt(r.tps),
                        fmtMoney(perMillion(r.setup.startsWith("amd") ? HOURLY.mi325x : HOURLY.h100, r.tps)),
                        fmtSeconds(r.ttft),
                        `${fmt(r.tpot)} ms`,
                      ],
                    })),
                  },
                ]}
              />
            </div>
          ))}
        </Disclosure>
      </div>
    </Section>
  )
}
