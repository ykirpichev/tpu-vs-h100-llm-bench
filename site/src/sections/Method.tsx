import { DataTable, Disclosure, Ext, Notes, Section, Swatch, Code } from "@/components/page"
import { MODELS } from "@/models"
import { COLORS, MODEL_IDS } from "@/setups"

const head = (name: string, color: string) => (
  <span className="text-sm font-medium text-foreground">
    <Swatch color={color} />
    {name}
  </span>
)

const SETUP: [string, string, string, string][] = [
  ["Hardware", "TPU v6e-4 (Trillium), 4 chips, 128 GB HBM", "1x AMD Instinct MI325X, 256 GB HBM3E", "1x NVIDIA H100, 80 GB"],
  ["Where it ran", "Google Kubernetes Engine, ct6e-standard-4t Spot, us-east1-d", "DigitalOcean VM, 20 vCPU, 160 GB RAM, nyc2", "Modal container, 16 vCPU, 128 GiB RAM"],
  ["vLLM image", "vllm/vllm-torchtpu:v0.34.0", "vllm/vllm-openai-rocm, v0.34.0 for BF16 and v0.36.0 for the best FP8 results", "vllm/vllm-openai, v0.32.0 for Cosmos3-Super and v0.34.0 for Qwen3.8-27B and tuning"],
  ["Starting settings", "4,096-token batch, 128 requests (256 on Cosmos3-Super and above 128), 90% of memory", "8,192-token batch, 256 requests, 95% of memory", "8,192-token batch, 128 requests (256 in FP8), 95% of memory"],
  ["Price used", "$2.68/h Spot, $10.80/h on-demand", "$3.80/h for the whole VM", "$3.95/h GPU only ($5.73/h for the container as run)"],
]

export function Method() {
  return (
    <Section
      id="method"
      title="How we tested"
      intro="Same model weights, images, prompt and load generator on all three, and the same serving flags apart from batch and memory settings. Prompt caching is off everywhere, so every request does its full work."
    >
      <div id="setup" className="scroll-mt-16">
        <DataTable
          minWidth={820}
          columns={[
            { label: "", className: "w-36" },
            { label: head("TPU v6e-4", COLORS.tpu) },
            { label: head("MI325X", COLORS.amd) },
            { label: head("H100", COLORS.h100) },
          ]}
          groups={[{ rows: SETUP.map(([k, ...v]) => ({ key: k, cells: [<span className="text-muted-foreground">{k}</span>, ...v] })) }]}
        />
      </div>
      <Notes
        items={[
          <>
            <strong>Workload:</strong> 64 front-camera images at 576x768 with one fixed scene-report prompt, about 1,450 to 1,500 prompt tokens in total.
            Every answer is exactly 150 tokens, with greedy decoding.
          </>,
          <>
            <strong>Load:</strong> a fixed number of requests is kept running at all times. Each level has an unscored round, then at least 24 scored
            requests, or three times the load if that is more.
          </>,
          <>
            <strong>Warm servers:</strong> one unscored pass over every load level compiles all programs before anything is scored.
          </>,
          <>
            <strong>Speed</strong> is output tokens divided by wall-clock time. <strong>Cost</strong> is the hourly price divided by that speed.
          </>,
        ]}
      />
      <div>
        <Disclosure title="Limits of this study">
          <Notes
            items={[
              <>One run per setup and one kind of request: a single image and a 150-token answer.</>,
              <>A four-chip TPU is compared with one GPU, so cost per token says more than raw speed.</>,
              <>FP8 is a separate group because TPU v6e has no FP8 hardware and NVIDIA validates Cosmos3-Super only in BF16.</>,
              <>Outputs stop at 150 tokens, so the quality check covers only the first three report sections.</>,
              <>
                Two H100 batch sizes were fastest at the smallest size tried (4,096 tokens, for Qwen3.8-27B in BF16 and Cosmos3-Super in FP8), so 2,048 might
                be slightly faster still. Qwen3.8-27B in FP8 was not run below 8,192.
              </>,
              <>List prices change often, especially Spot.</>,
            ]}
          />
        </Disclosure>
        <Disclosure title="Models and serving flags">
          <DataTable
            minWidth={640}
            columns={[
              { label: "", className: "w-32" },
              ...MODEL_IDS.map((id) => ({ label: <Ext href={`https://huggingface.co/${MODELS[id].hf}`}>{MODELS[id].name}</Ext> })),
            ]}
            groups={[
              {
                rows: (
                  [
                    ["About", (m) => m.summary],
                    ["Architecture", (m) => m.architecture],
                    ["Weights", (m) => m.weights],
                    ["Model flags", (m) => <code className="break-all">{m.modelArgs || "none"}</code>],
                    ["Request", (m) => <code className="break-all">{m.requestExtra ?? "default chat template"}</code>],
                    ["Plugin", (m) => m.plugin ?? "none"],
                  ] as [string, (m: (typeof MODELS)[keyof typeof MODELS]) => React.ReactNode][]
                ).map(([k, get]) => ({ key: k, cells: [<span className="text-muted-foreground">{k}</span>, ...MODEL_IDS.map((id) => get(MODELS[id]))] })),
              },
            ]}
          />
          {MODEL_IDS.map((id) => {
            const m = MODELS[id]
            return (
              <Code key={id} title={`vllm serve, ${m.short} on the TPU`}>{`vllm serve ${m.serveTarget} \\
  --served-model-name ${id === "cosmos3" ? "cosmos3-super-reasoner" : "qwen3.8-27b"} \\${m.modelArgs ? `\n  ${m.modelArgs} \\` : ""}
  --generation-config vllm --max-model-len 4096 \\
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \\
  --no-enable-prefix-caching --mm-processor-cache-gb 0 --async-scheduling \\
  --tensor-parallel-size 4 --max-num-seqs 128 --max-num-batched-tokens 4096 \\
  --gpu-memory-utilization 0.90 --port 8000`}</Code>
            )
          })}
          <Notes
            items={[
              <>
                <strong>The Cosmos3 directory name matters on TPU.</strong> vllm-torchtpu applies its Qwen3-VL patches only when the model path or
                architecture name contains <code>qwen3vl</code>, so the weights go to <code>/dev/shm/cosmos3-super-qwen3vl</code>.
              </>,
              <>
                <strong>Thinking is off for Qwen3.8-27B.</strong> By default it would spend the 150-token budget on reasoning text.
              </>,
            ]}
          />
        </Disclosure>
      </div>
    </Section>
  )
}
