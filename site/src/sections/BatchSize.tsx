import { DataTable, Disclosure, Ext, Notes, Section, Stacked } from "@/components/page"
import { REPO_URL } from "@/config"
import { results, type BatchCell, type Setup, type TuningRow } from "@/data"
import { fmt, fmtMoney, fmtSeconds, fmtShare } from "@/format"
import { MODELS } from "@/models"
import { HOURLY, perMillion } from "@/pricing"
import { MODEL_IDS, type ModelId } from "@/setups"

const COLS = [
  ["tpu", "TPU"],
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
        { label: "Peak output tokens/s", numeric: true },
        { label: "Concurrency", numeric: true },
        { label: "Median TTFT", numeric: true },
        { label: "Cost per 1M", numeric: true },
        { label: "Field agreement with H100 BF16", numeric: true },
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
              r.agreement === "not measured" ? r.agreement : r.agreement ? fmtShare(r.agreement) : r.peak == null ? "–" : "reference",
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
        minWidth={480}
        spans={[
          ["", 1],
          ["BF16", 3],
          ["FP8", 2],
        ]}
        columns={[{ label: "Batch size" }, ...COLS.map(([, label]) => ({ label, numeric: true }))]}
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
      title="Batches above 8,192 tokens bring little or no gain on either GPU"
      intro={
        <>
          Batch size here is vLLM's <code className="text-[0.9em]">--max-num-batched-tokens</code>, the maximum number of tokens processed in one step. Each
          cell shows the highest output tokens/s at any tested concurrency, with median TTFT below it. The highest value in each column is bold, and a dash
          means the size was not tested. Later tuning on vLLM 0.36 is listed separately below.
        </>
      }
    >
      <div className="space-y-10">
        {MODEL_IDS.map((id) => (
          <BatchTable key={id} id={id} />
        ))}
      </div>
      <Notes
        items={[
          <>
            <strong>TPU:</strong> on Qwen3.8-27B, 8,192 tokens is no faster than 4,096 at 128 and 192 concurrent requests. At 256 it reached only 796
            tokens/s, but that level ran on a newly restarted server, so the result is not conclusive. Other sizes, and larger batches on
            Cosmos3-Super, were not measured because the Spot time ran out.
          </>,
          <>
            <strong>H100:</strong> larger batches reduce the memory available for active requests, which lowers throughput in most cases.
          </>,
          <>
            <strong>MI325X:</strong> batch size changes BF16 throughput by about 2% or less, but larger batches lengthen TTFT considerably. The GPU is
            fully utilized at 256 concurrent requests, drawing about 1,000 W.
          </>,
          <>
            <strong>FP8 brings the largest gain on both GPUs,</strong> at the cost of lower{" "}
            <a href="#quality" className="text-foreground underline decoration-neutral-300 underline-offset-4">
              output agreement
            </a>
            .
          </>,
          <>
            <strong>Measurement variation:</strong> repeat runs differ by 2 to 3%. One configuration ran 7% faster on one MI325X virtual machine than on
            another, so smaller differences should not be treated as meaningful.
          </>,
        ]}
      />
      <div>
        <Disclosure id="amd" title="MI325X tuning runs" hint="Attention backend, batch size and FP8 mode">
          {MODEL_IDS.map((id) => (
            <div key={id}>
              <h4 className="mb-2 font-medium">{MODELS[id].short}</h4>
              <TuningTable rows={results[id].amdTuning} hourly={HOURLY.mi325x} />
            </div>
          ))}
          <Notes
            items={[
              <>
                <strong>Attention:</strong> AMD's AITER attention backend raises throughput by 6 to 7% at 128 concurrent requests. All MI325X batch size
                results use it.
              </>,
              <>
                <strong>FP8 mode:</strong> per-channel FP8 with AMD's optimized FP8 matrix multiply is the fastest setup. At 256 concurrent requests on the
                same virtual machine, it raises throughput from 1,253 to 1,438 tokens/s on Qwen3.8-27B and from 1,145 to 1,268 on Cosmos3-Super. It requires
                vLLM 0.36 and a small patch, included in{" "}
                <Ext href={`${REPO_URL}/blob/main/benchmark/amd-instinct/run_amd.sh`}>run_amd.sh</Ext>.
              </>,
              <>
                <strong>Known issue:</strong> on vLLM 0.34, per-channel FP8 with default settings makes Qwen3.8-27B repeat a single word. Those results are
                excluded. Outputs from the per-channel results shown here were inspected at every concurrency level.
              </>,
              <>
                <strong>Recurrent state:</strong> storing the Qwen3.8-27B recurrent state in BF16 (<code>--mamba-ssm-cache-dtype bfloat16</code>) gives 917
                tokens/s in BF16 at 256 concurrent requests. On the H100, the same setting on vLLM 0.36 with a 4,096-token batch gives 913.
              </>,
              <>
                <strong>vLLM version:</strong> versions 0.32 and 0.34 are equally fast in BF16, but field agreement on Cosmos3-Super is 69% on 0.32 and 91% on
                0.34. Disabling the AITER kernels on 0.32 raises it to 94%.
              </>,
              <>
                <strong>Hardware limit:</strong> the GPU clock ran at about 1.3 to 1.5 GHz, below its 2.1 GHz maximum. A standalone BF16 matrix multiply
                reached about 60% of the data sheet peak.
              </>,
              <>
                Raw data: <Ext href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/amd-mi325x`}>Cosmos3-Super</Ext> and{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/amd-mi325x`}>Qwen3.8-27B</Ext>.
              </>,
            ]}
          />
        </Disclosure>
        <Disclosure id="h100" title="H100 tuning runs" hint="Memory allocation, batch size and FP8 mode">
          {MODEL_IDS.map((id) => (
            <div key={id}>
              <h4 className="mb-2 font-medium">{MODELS[id].short}</h4>
              <TuningTable rows={results[id].h100Tuning} hourly={HOURLY.h100} />
            </div>
          ))}
          <Notes
            items={[
              <>
                <strong>Memory allocation:</strong> on Cosmos3-Super in BF16, giving vLLM 97% of GPU memory instead of 95% raises peak throughput by 10% on the
                same vLLM version.
              </>,
              <>
                <strong>MI325X batch settings:</strong> these do not start on the H100 in BF16. Cosmos3-Super has less than 1 GiB left for active requests, and
                Qwen3.8-27B has room for at most 371 of the 512 configured.
              </>,
              <>
                <strong>Per-channel FP8:</strong> on vLLM 0.36 it raises Qwen3.8-27B from 1,198 to 1,337 tokens/s, in a setup that also uses a smaller batch and
                the BF16 recurrent state. On Cosmos3-Super it brings no gain: 992 tokens/s against 993 for per-tensor FP8 on the same version.
              </>,
              <>
                Raw data: <Ext href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/h100-tuning`}>Cosmos3-Super</Ext> and{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/h100-tuning`}>Qwen3.8-27B</Ext>.
              </>,
            ]}
          />
        </Disclosure>
        <Disclosure title="All batch size results" hint="64 or more concurrent requests">
          {MODEL_IDS.map((id) => (
            <div key={id}>
              <h4 className="mb-2 font-medium">{MODELS[id].short}</h4>
              <DataTable
                minWidth={680}
                columns={[
                  { label: "Setup" },
                  { label: "Batch size", numeric: true },
                  { label: "Concurrency", numeric: true },
                  { label: "Output tokens/s", numeric: true },
                  { label: "Cost per 1M", numeric: true },
                  { label: "Median TTFT", numeric: true },
                  { label: "Median time per token", numeric: true },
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
                        fmtMoney(perMillion(r.setup === "tpu" ? HOURLY.tpuSpot : r.setup.startsWith("amd") ? HOURLY.mi325x : HOURLY.h100, r.tps)),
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
