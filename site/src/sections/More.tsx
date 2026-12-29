import { Legend, LoadChart, type Series } from "@/components/charts"
import { Code, DataTable, Disclosure, Ext, Notes, Section } from "@/components/page"
import { REPO_URL } from "@/config"
import { results, type Level } from "@/data"
import { fmt, fmtMoney } from "@/format"
import { MODELS } from "@/models"
import { HOURLY, STUDY_SPEND, perMillion } from "@/pricing"
import { COLORS, MODEL_IDS, type ModelId } from "@/setups"

const COTIDAL_URL = "https://cotidal-ai.github.io/tpu-v6e-inference/#warm-up"

const WARM_SERIES: Series[] = [
  { key: "tpuCold", name: "Nov 5, still compiling (0.32)", color: "#a3a3a3", dashed: true },
  { key: "tpuWarm032", name: "Warm, 0.32", color: "#84b9f3" },
  { key: "tpu", name: "Warm, 0.34 (used on this page)", color: COLORS.tpu },
]

const TIMELINE = [
  ["12:13 to 1:01 AM", "Three Spot TPU VMs through the Cloud TPU API", "Each was preempted after 4 to 16 minutes."],
  ["1:02 to 2:15 AM", "On-demand v6e-4 in 13 Cloud TPU zones, then GKE in 5 zones", "No capacity, no quota or a permission error everywhere."],
  ["2:28 to 3:12 AM", "GKE Flex-start node pool in us-central1", "Queued without getting a node."],
  ["2:58 to 3:50 AM", "GKE Spot node pool in us-east1-d", "Ready in about 8 minutes and never preempted. The full sweep ran."],
]

function peak(id: ModelId, key: keyof Level) {
  return Math.max(...results[id].levels.filter((l) => l.concurrency <= 128).map((l) => l[key] ?? 0))
}

export function More() {
  const spend = Object.entries(STUDY_SPEND)
  const levels = MODEL_IDS.map((id) => results[id].levels.filter((l) => l.concurrency <= 128))
  return (
    <Section id="more" title="More detail">
      <div>
        <Disclosure id="update" title="Correction: our first TPU numbers were too low" hint="Dec 19, 2026">
          <p className="max-w-3xl text-[15px] leading-relaxed text-muted-foreground">
            TorchTPU compiles a program the first time it sees each batch shape, and our Nov 5 runs were scored while it was still compiling.{" "}
            <span className="font-medium text-foreground">Ivan Bogatyy (Cotidal)</span> reproduced our Qwen3.8-27B run, spotted the problem and measured
            about 1,450 tok/s once everything was compiled (<Ext href={COTIDAL_URL}>Cotidal's numbers</Ext>). Thank you, Ivan. Every TPU number on this page now
            comes from a warm server.
          </p>
          <Legend series={WARM_SERIES} />
          <div className="grid gap-x-10 gap-y-8 lg:grid-cols-2">
            {MODEL_IDS.map((id, i) => (
              <figure key={id}>
                <figcaption className="mb-2 font-medium">{MODELS[id].short}, tokens per second</figcaption>
                <LoadChart levels={levels[i]} series={WARM_SERIES} unit="tok/s" ticks={[0, 500, 1000, 1500]} />
              </figure>
            ))}
          </div>
          <DataTable
            minWidth={560}
            spans={[["", 1], ...MODEL_IDS.map((m): [string, number] => [MODELS[m].short, 2])]}
            columns={[
              { label: "Peak up to 128 requests" },
              ...MODEL_IDS.flatMap(() => [
                { label: "Tokens/s", numeric: true },
                { label: "Spot cost per 1M", numeric: true },
              ]),
            ]}
            groups={[
              {
                rows: WARM_SERIES.map((s) => ({
                  key: s.key,
                  cells: [s.name, ...MODEL_IDS.flatMap((id) => [fmt(peak(id, s.key)), fmtMoney(perMillion(HOURLY.tpuSpot, peak(id, s.key)))])],
                })),
              },
            ]}
          />
          <Notes
            items={[
              <>
                <strong>Why 0.34 is faster:</strong> both images ship the same jax, libtpu, torch and torch_tpu. The main change is the model runner, which
                is the likely cause but not one we isolated.
              </>,
              <>
                <strong>The H100 does not have this problem.</strong> vLLM on GPU compiles before it reports ready, so warm and cold runs agree within 1 to 3%.
              </>,
              <>
                <strong>Two replicas of two chips each cannot start on a v6e-4.</strong> torch_tpu 0.2.0 only knows slices of 1, 4 and 8 chips.
              </>,
              <>
                Raw data: <Ext href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/warm`}>Cosmos3-Super</Ext> and{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/warm`}>Qwen3.8-27B</Ext>.
              </>,
            ]}
          />
        </Disclosure>

        <Disclosure id="capacity" title="Getting a TPU was harder than running it" hint="Nov 5, 2026">
          <DataTable
            minWidth={600}
            columns={[{ label: "Pacific time", className: "w-40 whitespace-nowrap" }, { label: "What we tried" }, { label: "What happened" }]}
            groups={[{ rows: TIMELINE.map((t) => ({ key: t[0], cells: t })) }]}
          />
          <Notes
            items={[
              <>
                <code>race.sh</code> waited on a Flex-start and a Spot cluster at once, kept the first to get a node and deleted the other.
              </>,
              <>
                <code>drive_gke_resumable.sh</code> runs one load level at a time and copies each result off the pod, so a preemption loses only the level in
                progress.
              </>,
              <>Server start took about 12 minutes, about 6.5 of them compiling. The Qwen3.8-27B server was ready after 431 s.</>,
            ]}
          />
        </Disclosure>

        <Disclosure id="lessons" title="Lessons for TPU builders">
          <Notes
            items={[
              <>
                <strong>Prefer GKE Spot over bare Spot TPU VMs.</strong> Ours held a node for the whole job, while three VMs were preempted within 16 minutes.
              </>,
              <>
                <strong>Design for preemption.</strong> Save results after each step, and make drivers resume instead of restart.
              </>,
              <>
                <strong>Warm up before you measure.</strong> Run one unscored pass over every load level and check the compile counters.
              </>,
              <>
                <strong>Cache compilation</strong> on a persistent disk or GCS before you rely on Spot.
              </>,
              <>
                <strong>Check the model path rules.</strong> vllm-torchtpu turns on some patches by path or architecture name.
              </>,
              <>
                <strong>Compare at the same precision.</strong> Setting TPU BF16 against GPU FP8 mixes a hardware question with a numerics one.
              </>,
            ]}
          />
        </Disclosure>

        <Disclosure id="reproduce" title="Run it yourself">
          <p className="max-w-3xl text-[15px] leading-relaxed text-muted-foreground">
            Everything is in the <Ext href={`${REPO_URL}/tree/main/benchmark`}>benchmark folder</Ext>. You need a Google Cloud project with Spot TPU v6e
            quota, <code>gcloud</code> and <code>kubectl</code>, a Modal account for the H100, and a one-GPU ROCm VM for the MI325X.
          </p>
          <Code title="1. Stage the kit (downloads the 64 test images)">{`git clone ${REPO_URL}.git && cd tpu-vs-h100-llm-bench
bash benchmark/stage.sh          # assembles /tmp/bench`}</Code>
          <Code title="2. Create a GKE cluster with a Spot v6e-4 node pool">{`export PROJECT=your-project ZONE=us-east1-d
gcloud container clusters create cosmos-spot --project=$PROJECT --location=$ZONE \\
  --node-locations=$ZONE --machine-type=e2-medium --num-nodes=1
gcloud container node-pools create tpu --project=$PROJECT --location=$ZONE \\
  --cluster=cosmos-spot --node-locations=$ZONE \\
  --machine-type=ct6e-standard-4t --num-nodes=1 --spot
gcloud container clusters get-credentials cosmos-spot --project=$PROJECT --location=$ZONE`}</Code>
          <Code title="3. Run the TPU sweep with a warm pass, then delete the cluster">{`WARM_PASS=1 TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0 \\
  bash /tmp/bench/k8s/drive_gke_resumable.sh \\
  gke_\${PROJECT}_\${ZONE}_cosmos-spot v6e-4-bf16
# results: /tmp/bench/out/v6e-4-bf16/result_v6e-4-bf16.json
gcloud container clusters delete cosmos-spot --project=$PROJECT --location=$ZONE --quiet`}</Code>
          <Code title="4. Run the H100 side on Modal">{`cd /tmp/bench
modal run modal_app.py --mode download       # 129 GB of shards into a Modal Volume
modal run modal_app.py --variant bf16        # writes result_h100_bf16.json
modal run modal_app.py --variant fp8         # optional reference
modal run --detach modal_app.py --mode suite --suite-name h100-batch   # batch size search`}</Code>
          <Code title="5. Run the MI325X side on a one-GPU ROCm VM with Docker">{`RUNS="cosmos3:bf16:v0.34.0 qwen38:bf16:v0.34.0" bash benchmark/amd-instinct/run_amd.sh
# results: /mnt/bench/results; destroy the VM afterwards, it bills even when powered off`}</Code>
          <Code title="6. Compare outputs">{`python benchmark/tools/compare_quality.py \\
  benchmark/results/result_h100_bf16.json \\
  benchmark/results/result_v6e-4-bf16.json benchmark/results/result_h100_fp8.json`}</Code>
        </Disclosure>

        <Disclosure id="spend" title="What the study cost" hint={STUDY_SPEND.total.label}>
          <DataTable
            columns={[{ label: "Estimate from logs and list prices, not an invoice" }, { label: "USD", numeric: true }]}
            groups={[
              {
                rows: spend.map(([k, s]) => ({
                  key: k,
                  cells: k === "total" ? [<strong className="font-medium">Total</strong>, <strong className="font-medium">{s.label}</strong>] : [s.detail, s.label],
                })),
              },
            ]}
          />
        </Disclosure>
      </div>
    </Section>
  )
}
