export type ModelInfo = {
  id: "cosmos3" | "qwen38"
  name: string
  short: string
  hf: string
  summary: string
  architecture: string
  weights: string
  serveTarget: string
  modelArgs: string
  plugin: string | null
  requestExtra: string | null
}

export const MODELS: Record<ModelInfo["id"], ModelInfo> = {
  cosmos3: {
    id: "cosmos3",
    name: "NVIDIA Cosmos3-Super Reasoner",
    short: "Cosmos3-Super",
    hf: "nvidia/Cosmos3-Super",
    summary:
      "The Reasoner tower of Cosmos3-Super: a Qwen3-VL-32B-shaped vision-language model, about 33B parameters and 65 GB in BF16.",
    architecture: "Dense transformer, 64 full-attention layers, Qwen3-VL vision encoder",
    weights: "≈ 65 GB BF16 (129 GB download: Reasoner and generator weights are interleaved)",
    serveTarget: "/dev/shm/cosmos3-super-qwen3vl",
    modelArgs: `--hf-overrides '{"architectures": ["Cosmos3ReasonerForConditionalGeneration"]}'`,
    plugin: "NVIDIA vllm-cosmos3 plugin registers Cosmos3ReasonerForConditionalGeneration and keeps only the understanding weights.",
    requestExtra: null,
  },
  qwen38: {
    id: "qwen38",
    name: "Qwen3.8-27B",
    short: "Qwen3.8-27B",
    hf: "Qwen/Qwen3.8-27B",
    summary:
      "Qwen3.8-27B: a natively multimodal 27.8B-parameter model with a hybrid stack of Gated DeltaNet linear-attention layers and full-attention layers, about 56 GB in BF16.",
    architecture: "Hybrid: 48 Gated DeltaNet (linear attention) + 16 full-attention layers, built-in vision encoder",
    weights: "≈ 56 GB BF16",
    serveTarget: "/dev/shm/qwen3.8-27b",
    modelArgs: "",
    plugin: null,
    requestExtra: `"chat_template_kwargs": {"enable_thinking": false}`,
  },
}
