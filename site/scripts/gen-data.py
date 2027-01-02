"""Builds site/src/data.ts from benchmark/results/<model>/*.json.

python3 site/scripts/gen-data.py
"""

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "benchmark", "tools"))
from compare_quality import compare  # noqa: E402
from fixed_response_time import TARGETS, table as fixed_time_table  # noqa: E402

RES = os.path.join(ROOT, "benchmark", "results")

MODELS = {
    "cosmos3": {
        "tpu": "warm/cosmos3-warm-v034/result_cosmos3-warm-v034.json",
        "tpu032": "warm/cosmos3-warm-v032/result_cosmos3-warm-v032.json",
        "cold": "result_v6e-4-bf16.json",
        "h100": "warm/h100-bf16-v032/result_h100-bf16-v032-warm.json",
        "fp8": "warm/h100-fp8-v032/result_h100-fp8-v032-warm.json",
        "fp8Quality": "h100-tuning/ptpcb4k-v036/result.json",
        "h100v034": "warm/h100-bf16-v034/result_h100-bf16-v034-warm.json",
        "amd": "amd-mi325x/bf16-v034/result_bf16-v034.json",
        "amd032": "amd-mi325x/bf16-v032/result_bf16-v032.json",
        "amdFp8": "amd-mi325x/fp8-v032/result_fp8-v032.json",
        "amdFp8Quality": "amd-mi325x/ptpcb8k_hip-v036/result_ptpcb8k_hip-v036.json",
        "examples": ["000_02678d04_315969912349927217.jpg", "012_15ec0778_315970267899927219.jpg"],
    },
    "qwen38": {
        "tpu": "warm/qwen38-warm-v034/result_qwen38-warm-v034.json",
        "tpuHi": "warm/qwen38-warm-v034-hiconc/result_qwen38-warm-v034-hiconc.json",
        "tpu032": "warm/qwen38-warm-v032/result_qwen38-warm-v032.json",
        "tpuInt8": "tpu-8bit/tpu-int8-v034/result.json",
        "cold": "result_qwen38-v6e-4-bf16.json",
        "h100": "h100-tuning/bf16-v034/result.json",
        "fp8": "h100-tuning/fp8wide-v034/result.json",
        "fp8Quality": "spec-decoding/h100-ptpcspec-v036/result.json",
        "h100v032": "h100-tuning/bf16-v032/result.json",
        "amd": "amd-mi325x/bf16-v034/result_bf16-v034.json",
        "amdFp8Quality": "amd-mi325x/ptpcb8k_hip_state-v036/result_ptpcb8k_hip_state-v036.json",
        "examples": ["000_02678d04_315969912349927217.jpg", "012_15ec0778_315970267899927219.jpg"],
    },
}


# H100 tuning table, in display order: (folder under <model>/, label, settings). A folder without result.json is a
# configuration that did not start. Agreement is against the same BF16 reference as the quality table.
BASE = "0.95 memory, 8,192-token batch"
BIG = "0.95 memory, 32,768-token batch, 512 requests"
WIDE = "0.97 memory, 16,384-token batch, 256 requests"
KV = "0.97 memory, 8,192-token batch, 256 requests"
SMALL = "0.97 memory, 4,096-token batch"
TUNING = {
    "cosmos3": [
        ("warm/h100-bf16-v032/result_h100-bf16-v032-warm.json", "BF16, vLLM 0.32 (initial settings)", BASE + ", 128 requests"),
        ("warm/h100-bf16-v034/result_h100-bf16-v034-warm.json", "BF16, vLLM 0.34", BASE + ", 128 requests"),
        ("h100-tuning/bf16kv-v034/result.json", "BF16, more memory", KV),
        ("h100-tuning/bf16big-v034/result.json", "BF16, MI325X batch settings", BIG),
        ("warm/h100-fp8-v032/result_h100-fp8-v032-warm.json", "FP8, vLLM 0.32", BASE + ", 256 requests"),
        ("h100-tuning/fp8kv-v034/result.json", "FP8, more memory", KV),
        ("h100-tuning/fp8b4k-v036/result.json", "FP8, smaller batches, vLLM 0.36", SMALL + ", 256 requests"),
        ("h100-tuning/ptpcb4k-v036/result.json", "Per-channel FP8, smaller batches, vLLM 0.36", SMALL + ", 512 requests"),
        ("h100-tuning/ptpcb8k-v036/result.json", "Per-channel FP8, vLLM 0.36", "0.97 memory, 8,192-token batch, 512 requests"),
        ("h100-tuning/fp8big-v034/result.json", "FP8, MI325X batch settings", BIG),
    ],
    "qwen38": [
        ("h100-tuning/bf16-v032/result.json", "BF16, vLLM 0.32", BASE + ", 128 requests"),
        ("h100-tuning/bf16-v034/result.json", "BF16, vLLM 0.34 (initial settings)", BASE + ", 128 requests"),
        ("h100-tuning/bf16wide-v034/result.json", "BF16, bigger batches", WIDE),
        ("h100-tuning/bf16big-v034/result.json", "BF16, MI325X batch settings", BIG),
        ("h100-tuning/bf16b4k_state-v036/result.json", "BF16, smaller batches, BF16 recurrent state, vLLM 0.36", SMALL + ", 512 requests"),
        ("h100-tuning/fp8wide-v034/result.json", "FP8, bigger batches", WIDE),
        ("h100-tuning/fp8b8k-v036/result.json", "FP8, vLLM 0.36", KV),
        ("h100-tuning/ptpcb4k_state-v036/result.json", "Per-channel FP8, smaller batches, BF16 recurrent state, vLLM 0.36", SMALL + ", 512 requests"),
        ("h100-tuning/fp8big-v034/result.json", "FP8, MI325X batch settings", BIG),
    ],
}

# MI325X tuning table, same layout, for both models.
AMD_TUNING = [
    ("bf16-v034", "BF16, vLLM defaults", "8,192-token batch, 256 requests"),
    ("bf16fa-v034", "BF16, AITER attention", "8,192-token batch, 256 requests"),
    ("bf16fabig-v034", "BF16, AITER attention, bigger batches", "32,768-token batch, 512 requests"),
    ("fp8fabig-v034", "FP8, AITER attention, bigger batches", "32,768-token batch, 512 requests"),
]


# Tuned MI325X runs from Dec 28 to 31, all with an 8,192-token batch: (setup, folder, label, settings). They count for the
# best results and appear in the tuning table. They stay out of the batch size table, which compares like with like.
PTPC = "Per-channel FP8, AMD's FP8 multiply, vLLM 0.36"
TUNED = {
    "cosmos3": [("amdFp8", "ptpcb8k_hip-v036", PTPC, "8,192-token batch, 1,024 requests")],
    "qwen38": [
        ("amd", "bf16b8k_state-v034", "BF16, AITER attention, BF16 recurrent state", "8,192-token batch, 1,024 requests"),
        ("amdFp8", "ptpcb8k_hip_state-v036", PTPC, "8,192-token batch, 1,024 requests, BF16 recurrent state"),
    ],
}


# Tuned H100 runs from Dec 31 on vLLM 0.36, handled like TUNED: (setup, folder, batch size).
H100_TUNED = {
    "cosmos3": [("h100Fp8", "ptpcb4k-v036", 4096), ("h100Fp8", "fp8b4k-v036", 4096), ("h100Fp8", "ptpcb8k-v036", 8192)],
    "qwen38": [("h100", "bf16b4k_state-v036", 4096), ("h100Fp8", "ptpcb4k_state-v036", 4096), ("h100Fp8", "fp8b8k-v036", 8192)],
}

# Batch size table: --max-num-batched-tokens -> result folders (globs) under <model>/. The best level of any match wins.
# vLLM 0.34, prompt caching off; the MI325X runs use AITER attention and one VM.
# The TPU folders are paths under <model>/, because its runs are spread over several studies.
TPU_BATCH = {
    "cosmos3": {4096: ["warm/cosmos3-warm-v034", "tpu-batch/b4k-v034"]},
    "qwen38": {4096: ["warm/qwen38-warm-v034", "warm/qwen38-warm-v034-hiconc", "spec-decoding/tpu-b4k-v034"], 8192: ["tpu-batch/b8k-v034"]},
}
BATCH = {
    2048: {"h100": ["bf16b2k"], "h100Fp8": ["fp8b2k"], "amd": ["bf16b2k"], "amdFp8": ["fp8b2k"]},
    4096: {"h100": ["bf16b4k"], "h100Fp8": ["fp8b4k"], "amd": ["bf16b4k"], "amdFp8": ["fp8b4k"]},
    8192: {"h100": ["bf16", "bf16kv"], "h100Fp8": ["fp8kv", "fp8b8k"], "amd": ["bf16b8k"], "amdFp8": ["fp8b8k"]},
    16384: {"h100": ["bf16wide"], "h100Fp8": ["fp8wide", "fp8b16k"], "amd": ["bf16b16k"], "amdFp8": ["fp8b16k"]},
    32768: {"h100": ["bf16big", "bf16b32k"], "h100Fp8": ["fp8big"], "amd": ["bf16b32k"], "amdFp8": ["fp8b32k"]},
    65536: {"h100": ["bf16b64k"], "h100Fp8": ["fp8b64k"], "amd": ["bf16b64k"], "amdFp8": ["fp8b64k"]},
}


def batch_levels(model, gpu, variants):
    """Every scored level of the matching runs, and whether any run was tried."""
    levels, tried = [], False
    for v in variants:
        d = os.path.join(RES, model, "h100-tuning" if gpu == "h100" else "amd-mi325x", v + "-v034")
        tried |= os.path.isdir(d)
        for f in glob.glob(os.path.join(d, "result*.json")):
            levels += [point(l) for l in json.load(open(f))["levels"]]
    return levels, tried


def tpu_levels(model, tokens):
    return [point(l) for d in TPU_BATCH[model].get(tokens, []) for f in glob.glob(os.path.join(RES, model, d, "result*.json")) for l in json.load(open(f))["levels"]]


def point(l):
    return {"tps": r3(l["out_tok_per_s"]), "at": l["concurrency"], "ttft": r3(l["ttft_p50_s"]), "tpot": r3(l["tpot_p50_ms"])}


def gpu_of(key):
    return "amd" if key.startswith("amd") else "h100"


def fastest(points):
    return max(points, key=lambda p: p["tps"])


def batch_cell(model, gpu, variants):
    levels, tried = batch_levels(model, gpu, variants)
    return fastest(levels) if levels else ("did not start" if tried else None)


def batch_table(model):
    rows = []
    for tokens, cols in BATCH.items():
        row = {k: batch_cell(model, gpu_of(k), v) for k, v in cols.items()}
        tpu = tpu_levels(model, tokens)
        row["tpu"] = fastest(tpu) if tpu else None
        if any(row.values()):
            rows.append({"tokens": tokens, **row})
    return rows


def batch_runs(model):
    """Every level at 64 or more requests from the batch size search, for the full table."""
    return [{"setup": "tpu", "tokens": t, **p} for t in TPU_BATCH[model] for p in tpu_levels(model, t) if p["at"] >= 64] + [
        {"setup": k, "tokens": tokens, **p}
        for k in ("h100", "amd", "h100Fp8", "amdFp8")
        for tokens, cols in BATCH.items()
        for p in batch_levels(model, gpu_of(k), cols[k])[0]
        if p["at"] >= 64
    ]


def amd_result(run):
    return f"amd-mi325x/{run}/result_{run}.json"


def best_results(model):
    """Fastest level of any run per setup."""
    best = {"tpu": fastest([{"tokens": t, **p} for t in TPU_BATCH[model] for p in tpu_levels(model, t)])}
    for k in ("h100", "h100Fp8", "amd", "amdFp8"):
        points = [{"tokens": t, **p} for t, cols in BATCH.items() for p in batch_levels(model, gpu_of(k), cols[k])[0]]
        for setup, run, *_ in TUNED[model]:
            if setup == k:
                points += [{"tokens": 8192, **point(l)} for l in json.load(open(os.path.join(RES, model, amd_result(run))))["levels"]]
        for setup, run, tokens in H100_TUNED[model]:
            if setup == k:
                points += [{"tokens": tokens, **point(l)} for l in json.load(open(os.path.join(RES, model, "h100-tuning", run, "result.json")))["levels"]]
        best[k] = fastest(points)
    int8 = load(model, "tpuInt8")[0]
    if int8:
        best["tpuInt8"] = fastest([{"tokens": 4096, **point(l)} for l in int8["levels"]])
    return best


FIXED_TIME = fixed_time_table(RES + "/")
FIXED_SETUPS = {("TPU v6e-4", "BF16"): "tpu", ("MI325X", "BF16"): "amd", ("H100", "BF16"): "h100",
                ("TPU v6e-4", "INT8"): "tpuInt8", ("MI325X", "FP8"): "amdFp8", ("H100", "FP8"): "h100Fp8"}


def fixed_time(model):
    """Highest output tokens/s within each mean answer time, per setup, without speculative decoding. Wide gaps between loads are left out."""
    rows = {}
    for r in FIXED_TIME:
        if r["model"] == model and not r["speculative"] and "solid" in r:
            rows.setdefault(FIXED_SETUPS[r["accel"], r["precision"]], {})[r["target_s"]] = r["solid"]["tps"]
    return {k: [v.get(t) for t in TARGETS] for k, v in rows.items()}


def tuning_table(model, runs, ref):
    rows = []
    for path, name, settings in runs:
        full = os.path.join(RES, model, path)
        row = {"name": name, "settings": settings, "peak": None, "at": None, "ttft": None, "tpot": None, "agreement": None}
        if os.path.exists(full):
            top = fastest([point(l) for l in json.load(open(full))["levels"]])
            row.update(peak=top["tps"], at=top["at"], ttft=top["ttft"], tpot=top["tpot"])
            if not json.load(open(full))["samples"]:
                row["agreement"] = "not measured"  # no run at concurrency 1
            elif os.path.realpath(full) != os.path.realpath(ref):
                row["agreement"] = compare(ref, full)["field_agreement"]
        rows.append(row)
    return rows


def load(model, key):
    if key not in MODELS[model]:
        return None, None
    p = os.path.join(RES, model, MODELS[model][key])
    return (json.load(open(p)), p) if os.path.exists(p) else (None, None)


def r3(x):
    return None if x is None else round(x, 3)


out = {}
for model, cfg in MODELS.items():
    (t, tp), (b, bp), (f, fp) = load(model, "tpu"), load(model, "h100"), load(model, "fp8")
    if not t:
        continue
    lv = lambda d: {l["concurrency"]: l for l in d["levels"]} if d else {}
    T, B = lv(t), lv(b)
    F = {c: l for c, l in lv(f).items() if c <= 128}  # H100 levels above 128 are in the tuning table only
    (a, ap), (af, afp) = load(model, "amd"), load(model, "amdFp8")
    A, AF = lv(a), lv(af)
    hi, old, cold = load(model, "tpuHi")[0], load(model, "tpu032")[0], load(model, "cold")[0]
    for c, l in lv(hi).items():  # levels above 128 from a separate run on a fresh warm server
        T.setdefault(c, l)
    O, C = lv(old), lv(cold)
    rows = []
    for c in sorted(set(T) | set(B) | set(F) | set(O) | set(C) | set(A) | set(AF)):
        g = lambda D, k: r3(D[c][k]) if c in D else None
        rows.append({
            "concurrency": c,
            "tpu": g(T, "out_tok_per_s"), "h100": g(B, "out_tok_per_s"), "h100fp8": g(F, "out_tok_per_s"),
            "tpuCold": g(C, "out_tok_per_s"), "tpuWarm032": g(O, "out_tok_per_s"),
            "tpuTtft": g(T, "ttft_p50_s"), "h100Ttft": g(B, "ttft_p50_s"), "h100fp8Ttft": g(F, "ttft_p50_s"),
            "tpuTpot": g(T, "tpot_p50_ms"), "h100Tpot": g(B, "tpot_p50_ms"), "h100fp8Tpot": g(F, "tpot_p50_ms"),
            "amd": g(A, "out_tok_per_s"), "amdFp8": g(AF, "out_tok_per_s"),
            "amdTtft": g(A, "ttft_p50_s"), "amdFp8Ttft": g(AF, "ttft_p50_s"),
            "amdTpot": g(A, "tpot_p50_ms"), "amdFp8Tpot": g(AF, "tpot_p50_ms"),
        })
    strip = lambda q: {k: v for k, v in q.items() if k not in ("ref", "cand")}
    quality = {}
    if b:
        quality["tpu"] = strip(compare(bp, tp))
        cold_path = load(model, "cold")[1]
        if cold_path:  # Nov 5 run on vLLM TorchTPU v0.32.0, for the version comparison
            quality["tpu032"] = strip(compare(bp, cold_path))
        if fp:
            quality["fp8"] = strip(compare(bp, load(model, "fp8Quality")[1]))
        for key, path in (("amd", ap), ("amdFp8", load(model, "amdFp8Quality")[1]), ("amd032", load(model, "amd032")[1]), ("tpuInt8", load(model, "tpuInt8")[1]),
                          ("h100v034", load(model, "h100v034")[1]), ("h100v032", load(model, "h100v032")[1])):
            if path:
                quality[key] = strip(compare(bp, path))
    examples = []
    for k in cfg["examples"]:
        if k in t["samples"]:
            examples.append({
                "file": k[:3] + ".jpg", "source": k, "tpu": t["samples"][k],
                "h100": (b or {}).get("samples", {}).get(k), "fp8": (f or {}).get("samples", {}).get(k),
                "amd": (a or {}).get("samples", {}).get(k),
            })
    amd_tuning = [(amd_result(d), name, settings) for d, name, settings in AMD_TUNING + [t[1:] for t in TUNED[model]]]
    prompt_tokens = next((l["mean_prompt_tokens"] for l in t["levels"] if l.get("mean_prompt_tokens")), None)
    out[model] = {"levels": rows, "quality": quality, "examples": examples, "promptTokens": prompt_tokens, "h100Tuning": tuning_table(model, TUNING[model], bp), "amdTuning": tuning_table(model, amd_tuning, bp),
                  "batch": batch_table(model), "batchRuns": batch_runs(model), "best": best_results(model), "fixedTime": fixed_time(model)}

# Speculative decoding on Qwen3.8-27B: {accelerator}-{run}{suffix}, one server per draft length. Missing folders are left out.
SPEC = [
    ("tpu", "bf16", "tpu-b4k%s-v034"),
    ("amd", "bf16", "mi325x-bf16b8k_state%s-v036"),
    ("h100", "bf16", "h100-bf16spec%s-v036"),
    ("amd", "fp8", "mi325x-ptpcb8k_hip_state%s-v036"),
    ("h100", "fp8", "h100-ptpcspec%s-v036"),
]
spec = []
for gpu, precision, pattern in SPEC:
    path = lambda n: os.path.join(RES, "qwen38", "spec-decoding", pattern % (f"_mtp{n}" if n else ""), "result.json")
    for n in (0, 1, 3):
        if not os.path.exists(path(n)):
            continue
        d = json.load(open(path(n)))
        spec.append({
            "gpu": gpu, "precision": precision, "draft": n,
            "levels": [{**point(l), "acceptance": r3(l.get("spec_decode", {}).get("acceptance")),
                        "tokensPerStep": r3(l.get("spec_decode", {}).get("tokens_per_step"))} for l in d["levels"]],
            "agreement": compare(path(0), path(n))["field_agreement"] if n else None,
        })

ts = "// Generated by site/scripts/gen-data.py from benchmark/results/<model>/*.json\n\n"
ts += "export type Level = {\n  concurrency: number\n" + "".join(
    f"  {k}: number | null\n" for k in ["tpu", "h100", "h100fp8", "tpuCold", "tpuWarm032", "tpuTtft", "h100Ttft", "h100fp8Ttft", "tpuTpot", "h100Tpot", "h100fp8Tpot",
                                         "amd", "amdFp8", "amdTtft", "amdFp8Ttft", "amdTpot", "amdFp8Tpot"]
) + "}\n\n"
ts += "export type Example = { file: string; source: string; tpu: string; h100: string | null; fp8: string | null; amd: string | null }\n\n"
ts += ("export type Quality = { images: number; exact_match: string; mean_char_similarity: number; "
       "mean_identical_prefix_frac: number; field_agreement: string }\n\n")
ts += ("export type TuningRow = { name: string; settings: string; peak: number | null; at: number | null; "
       "ttft: number | null; tpot: number | null; agreement: string | null }\n\n")
ts += 'export type BatchCell = Point | "did not start" | null\n'
ts += "export type Setup = \"tpu\" | \"h100\" | \"h100Fp8\" | \"amd\" | \"amdFp8\"\n"
ts += "export type BestSetup = Setup | \"tpuInt8\"\n"
ts += "export type Best = { tokens: number } & Point\n"
ts += f"export const ANSWER_TIMES = {json.dumps(TARGETS)}\n"
ts += "export type Point = { tps: number; at: number; ttft: number; tpot: number }\n"
ts += "export type BatchRow = { tokens: number; tpu: BatchCell; h100: BatchCell; h100Fp8: BatchCell; amd: BatchCell; amdFp8: BatchCell }\n\n"
ts += ("export type ModelData = { levels: Level[]; quality: { tpu?: Quality; tpu032?: Quality; tpuInt8?: Quality; fp8?: Quality; amd?: Quality; amdFp8?: Quality; amd032?: Quality; h100v034?: Quality; h100v032?: Quality }; examples: Example[]; "
       "promptTokens: number | null; h100Tuning: TuningRow[]; amdTuning: TuningRow[]; batch: BatchRow[]; "
       "batchRuns: ({ setup: Setup; tokens: number } & Point)[]; best: Record<Setup, Best> & { tpuInt8?: Best }; "
       "fixedTime: Partial<Record<BestSetup, (number | null)[]>> }\n\n")
ts += "export const results: Record<\"cosmos3\" | \"qwen38\", ModelData> = " + json.dumps(out, indent=2) + "\n\n"
ts += ('export type SpecRun = { gpu: "tpu" | "amd" | "h100"; precision: "bf16" | "fp8"; draft: number; agreement: string | null; '
       "levels: (Point & { acceptance: number | null; tokensPerStep: number | null })[] }\n\n")
ts += "export const specRuns: SpecRun[] = " + json.dumps(spec, indent=2) + "\n"
open(os.path.join(ROOT, "site", "src", "data.ts"), "w").write(ts)
print("models:", list(out))
