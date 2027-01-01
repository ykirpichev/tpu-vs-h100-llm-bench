import { Legend, LoadChart, type Series } from "@/components/charts"
import { Code, DataTable, Disclosure, Ext, Notes, Section } from "@/components/page"
import { REPO_URL } from "@/config"
import { results, type Level } from "@/data"
import { fmt, fmtMoney } from "@/format"
import { MODELS } from "@/models"
import { HOURLY, STUDY_SPEND, perMillion } from "@/pricing"
import { COLORS, MODEL_IDS, type ModelId } from "@/setups"

const COTIDAL_URL = "https://cotidal-ai.github.io/tpu-v6e-inference/#warm-up"

const WARM_SERIES: Series<keyof Level>[] = [
  { key: "tpuCold", name: "Original, Nov 5 (0.32)", color: "#a3a3a3", dashed: true },
  { key: "tpuWarm032", name: "Warm server (0.32)", color: "#84b9f3" },
  { key: "tpu", name: "Warm server (0.34, current)", color: COLORS.tpu },
]

const TIMELINE = [
  ["12:13 to 1:01 AM", "Three Spot TPU VMs through the Cloud TPU API", "Each was preempted after 4 to 16 minutes."],
  ["1:02 to 2:15 AM", "On-demand v6e-4 in 13 Cloud TPU zones, then GKE in 5 zones", "No zone had capacity, quota and access."],
  ["2:28 to 3:12 AM", "GKE Flex-start node pool in us-central1", "Queued; no node was allocated."],
  ["2:58 to 3:50 AM", "GKE Spot node pool in us-east1-d", "Ready in about 8 minutes. The full run completed without preemption."],
]

function peak(id: ModelId, key: keyof Level) {
  return Math.max(...results[id].levels.filter((l) => l.concurrency <= 128).map((l) => l[key] ?? 0))
}

export function More() {
  const spend = Object.entries(STUDY_SPEND)
  const levels = MODEL_IDS.map((id) => results[id].levels.filter((l) => l.concurrency <= 128))
  return (
    <Section id="more" title="Supplementary material">
      <div>
        <Disclosure id="update" title="Correction: initial TPU results understated throughput" hint="Dec 19, 2026">
          <p className="max-w-3xl text-[15px] leading-relaxed text-muted-foreground">
            TorchTPU compiles a program the first time it encounters each batch shape, and the original Nov 5 runs were scored while compilation was still in
            progress. <span className="font-medium text-foreground">Ivan Bogatyy (Cotidal)</span> identified the problem after reproducing the Qwen3.8-27B run
            and measured about 1,450 tokens/s on a fully compiled server (<Ext href={COTIDAL_URL}>published results</Ext>). We thank Ivan for the
            correction. All other TPU results on this page were measured on a warm server.
          </p>
          <Legend series={WARM_SERIES} />
          <div className="grid gap-x-10 gap-y-8 lg:grid-cols-2">
            {MODEL_IDS.map((id, i) => (
              <figure key={id}>
                <figcaption className="mb-2 font-medium">{MODELS[id].short}, output tokens/s</figcaption>
                <LoadChart levels={levels[i]} series={WARM_SERIES} unit="tok/s" ticks={[0, 500, 1000, 1500]} />
              </figure>
            ))}
          </div>
          <DataTable
            minWidth={560}
            spans={[["", 1], ...MODEL_IDS.map((m): [string, number] => [MODELS[m].short, 2])]}
            columns={[
              { label: "Peak at up to 128 concurrent requests" },
              ...MODEL_IDS.flatMap(() => [
                { label: "Output tokens/s", numeric: true },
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
                <strong>vLLM version:</strong> the 0.32 and 0.34 images contain the same jax, libtpu, torch and torch_tpu versions. The main difference is the
                model runner, which is the likely reason that 0.34 is faster. We did not isolate the cause.
              </>,
              <>
                <strong>H100:</strong> not affected. vLLM on GPU compiles before it reports ready, and warm and cold runs agree within 1 to 3%.
              </>,
              <>
                <strong>Multiple replicas:</strong> a v6e-4 cannot run two replicas of two chips each, because torch_tpu 0.2.0 supports only slices of 1, 4 and 8
                chips.
              </>,
              <>
                Raw data: <Ext href={`${REPO_URL}/tree/main/benchmark/results/cosmos3/warm`}>Cosmos3-Super</Ext> and{" "}
                <Ext href={`${REPO_URL}/tree/main/benchmark/results/qwen38/warm`}>Qwen3.8-27B</Ext>.
              </>,
            ]}
          />
        </Disclosure>

        <Disclosure id="capacity" title="TPU capacity and provisioning" hint="Nov 5, 2026">
          <DataTable
            minWidth={600}
            columns={[{ label: "Pacific time", className: "w-40 whitespace-nowrap" }, { label: "Attempt" }, { label: "Outcome" }]}
            groups={[{ rows: TIMELINE.map((t) => ({ key: t[0], cells: t })) }]}
          />
          <Notes
            items={[
              <>
                <strong>Parallel provisioning:</strong> <code>race.sh</code> requests a Flex-start and a Spot cluster together, keeps the first to receive a node
                and deletes the other.
              </>,
              <>
                <strong>Preemption handling:</strong> <code>drive_gke_resumable.sh</code> runs one concurrency level at a time and saves each result, so a
                preemption loses only the level in progress.
              </>,
              <>
                <strong>Startup time:</strong> about 12 minutes for Cosmos3-Super, including about 6.5 minutes of compilation, and about 7 minutes for
                Qwen3.8-27B.
              </>,
            ]}
          />
        </Disclosure>

        <Disclosure id="lessons" title="Recommendations for TPU deployments">
          <Notes
            items={[
              <>
                <strong>Consider GKE Spot node pools before standalone Spot TPU VMs.</strong> In this study one GKE node ran the full job, while three
                standalone VMs were preempted within 16 minutes.
              </>,
              <>
                <strong>Plan for preemption.</strong> Save results after each step and let jobs resume from the last one.
              </>,
              <>
                <strong>Warm up before measuring.</strong> Run an unscored pass over every concurrency level and confirm that no compilation occurs during
                scoring.
              </>,
              <>
                <strong>Persist the compilation cache</strong> on a disk or in Cloud Storage to shorten restarts.
              </>,
              <>
                <strong>Check model path rules.</strong> vllm-torchtpu enables some patches based on the model path or architecture name.
              </>,
              <>
                <strong>Compare at equal precision.</strong> Comparing TPU BF16 with GPU FP8 combines hardware and numerical differences.
              </>,
            ]}
          />
        </Disclosure>

        <Disclosure id="reproduce" title="Reproducing the results">
          <p className="max-w-3xl text-[15px] leading-relaxed text-muted-foreground">
            Scripts, configurations and raw results are in the <Ext href={`${REPO_URL}/tree/main/benchmark`}>benchmark folder</Ext>. Requirements are a Google Cloud project with Spot TPU v6e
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

        <Disclosure id="spend" title="Cost of the study" hint={STUDY_SPEND.total.label}>
          <DataTable
            columns={[{ label: "Estimated from logs and list prices" }, { label: "USD", numeric: true }]}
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
