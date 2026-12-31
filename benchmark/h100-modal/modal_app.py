"""H100 side of the benchmark on Modal.

modal run modal_app.py --model cosmos3 --mode download
modal run modal_app.py --model cosmos3 --variant bf16      # or fp8
modal run modal_app.py --model qwen38 --mode download
modal run modal_app.py --model qwen38 --variant bf16

Warm pass (default on): after the server is ready, one unscored pass over all levels runs
first, so CUDA graph capture / torch.compile / lazy kernels land outside the scored run.
  modal run modal_app.py --model cosmos3 --variant bf16 --no-warm-pass        # old behavior
  BENCH_VLLM_IMAGE=vllm/vllm-openai:v0.34.0 modal run modal_app.py --model cosmos3 --variant bf16

Unattended suite (SUITES below). It runs on Modal, so with --detach the computer that started it can go
offline. Every run is written to the llm-bench-results volume; results_app.py serves that volume over HTTPS.
  modal run --detach modal_app.py --mode suite --suite-name h100-tuning
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time

import modal

APP = "llm-h100-bench"
HERE = os.path.dirname(os.path.abspath(__file__))

PROFILES = {
    "cosmos3": {
        "repo": "nvidia/Cosmos3-Super",
        "dir": "/weights/Cosmos3-Super",
        "served": "cosmos3-super-reasoner",
        "patterns": ["*.json", "*.txt", "*.jinja", "transformer/*", "vision_encoder/*", "text_tokenizer/*"],
        "model_args": ["--hf-overrides", json.dumps({"architectures": ["Cosmos3ReasonerForConditionalGeneration"]})],
        "extra_body": None,
        "label": "h100",
    },
    "qwen38": {
        "repo": "Qwen/Qwen3.8-27B",
        "dir": "/weights/Qwen3.8-27B",
        "served": "qwen3.8-27b",
        "patterns": ["*.json", "*.txt", "*.jinja", "*.safetensors"],
        "model_args": [],
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "label": "qwen38-h100",
    },
}

# BENCH_VOLUME lets an existing weights volume be reused (it must hold <dir> from PROFILES at its root).
vol = modal.Volume.from_name(os.environ.get("BENCH_VOLUME", "llm-bench-weights"), create_if_missing=True)
results_vol = modal.Volume.from_name("llm-bench-results", create_if_missing=True)
app = modal.App(APP)

dl_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]>=0.34")

# The image tag is read at import time; .env() pins it so the container sees the same value.
VLLM_IMAGE = os.environ.get("BENCH_VLLM_IMAGE", "vllm/vllm-openai:v0.32.0")



def vllm_image(ref: str) -> modal.Image:
    return (
        modal.Image.from_registry(
            ref,
            setup_dockerfile_commands=["RUN ln -sf $(command -v python3) /usr/local/bin/python || true"],
        )
        .entrypoint([])
        .env({"BENCH_VLLM_IMAGE": ref})
        .add_local_dir(os.path.join(HERE, "pkgs"), "/pkgs", copy=True)
        .run_commands("pip install --no-deps /pkgs/transformers-cosmos3 /pkgs/vllm-cosmos3", "pip install aiohttp")
        .add_local_dir(HERE, "/bench", ignore=["images", "*.json", "*.log", "__pycache__", "logs.txt", "pkgs", "out", "results", "k8s"])
    )


GPU = dict(gpu="H100", volumes={"/weights": vol, "/results": results_vol}, memory=131072, cpu=16)
RUN_TIMEOUT_S = 12 * 60  # enough for the h100-batch suites; the first two suites used 40 minutes; per suite run; also what the suite reserves from its GPU budget


@app.function(image=dl_image, volumes={"/weights": vol}, timeout=3 * 3600, cpu=8, memory=16384)
def download(repo: str, local_dir: str, patterns: list[str]):
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    t0 = time.time()
    snapshot_download(repo, local_dir=local_dir, allow_patterns=patterns, max_workers=16)
    vol.commit()
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(local_dir) for f in fs)
    return {"seconds": time.time() - t0, "bytes": size}


def run_bench(model_dir: str, served: str, server_args: list[str], label: str, concurrency: str,
              extra_body: dict | None = None, rounds: int = 3, warm_pass: bool = True,
              warm_rounds: int | None = None, out_dir: str | None = None):
    for f in ("result.json", "warm_pass.json"):  # Modal reuses containers; never pick up the previous run's files
        if os.path.exists("/tmp/" + f):
            os.remove("/tmp/" + f)
    t0 = time.time()
    log = open("/tmp/vllm.log", "w")
    proc = subprocess.Popen(["vllm", "serve", model_dir, "--served-model-name", served, *server_args],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        import urllib.request

        while True:
            if proc.poll() is not None:
                raise RuntimeError("vllm exited:\n" + open("/tmp/vllm.log").read()[-6000:])
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
                break
            except Exception:
                time.sleep(5)
            if time.time() - t0 > 5400:
                raise TimeoutError(open("/tmp/vllm.log").read()[-6000:])
        ready_s = time.time() - t0
        base = [sys.executable, "/bench/bench_client.py", "--images", "/bench/img576", "--prompt", "/bench/prompt.txt",
                "--concurrency", concurrency, "--rounds", str(rounds), "--label", label]
        if extra_body:
            base += ["--extra-body", json.dumps(extra_body)]
        warm, warm_s = None, 0.0
        if warm_pass:  # unscored pass over every level; its numbers are the cold ones
            tw = time.time()
            subprocess.run(base + ["--rounds", str(warm_rounds or rounds), "--warmup-rounds", "0",
                                   "--out", "/tmp/warm_pass.json"], check=True)
            warm_s = time.time() - tw
            warm = json.load(open("/tmp/warm_pass.json"))["levels"]
        subprocess.run(base + ["--out", "/tmp/result.json"], check=True)
        res = json.load(open("/tmp/result.json"))
        res["server_ready_s"] = ready_s
        res["vllm_image"] = os.environ.get("BENCH_VLLM_IMAGE", "")
        res["warm_pass"] = warm
        res["warm_pass_s"] = warm_s
        keep = ("Model loading took", "torch.compile took", "Compiling a graph", "Graph capturing finished",
                "GPU KV cache size", "Available KV cache memory", "init engine", "CUDA graph pool memory",
                "JIT compilation during inference", "non-default args")
        res["vllm_startup_highlights"] = [l for l in open("/tmp/vllm.log").read().splitlines()
                                          if any(k in l for k in keep)][:200]
        res["server_args"] = server_args
        res["vllm_log_tail"] = open("/tmp/vllm.log").read()[-8000:]
        res["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv"],
                                           capture_output=True, text=True).stdout
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        if out_dir:  # keep the files even when the run failed
            os.makedirs(out_dir, exist_ok=True)
            for f in ("vllm.log", "warm_pass.json", "result.json"):
                if os.path.exists("/tmp/" + f):
                    shutil.copy("/tmp/" + f, out_dir)
            results_vol.commit()


@app.function(image=vllm_image(VLLM_IMAGE), timeout=3 * 3600, **GPU)
def bench(*args, **kwargs):
    return run_bench(*args, **kwargs)


# Suite runs name their vLLM version, so both images exist side by side. No retries: a retry would spend twice.
@app.function(image=vllm_image("vllm/vllm-openai:v0.32.0"), timeout=RUN_TIMEOUT_S, retries=0, **GPU)
def bench_v032(*args, **kwargs):
    return run_bench(*args, **kwargs)


@app.function(image=vllm_image("vllm/vllm-openai:v0.34.0"), timeout=RUN_TIMEOUT_S, retries=0, **GPU)
def bench_v034(*args, **kwargs):
    return run_bench(*args, **kwargs)


@app.function(image=vllm_image("vllm/vllm-openai:v0.36.0"), timeout=15 * 60, retries=0, **GPU)
def bench_v036(*args, **kwargs):
    return run_bench(*args, **kwargs)


SHARED_ARGS = [
    "--generation-config", "vllm",
    "--max-model-len", "4096",
    "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
    "--no-enable-prefix-caching",
    "--mm-processor-cache-gb", "0",
    "--async-scheduling",
    "--port", "8000",
]

VARIANTS = {
    "bf16": ["--gpu-memory-utilization", "0.95", "--max-num-seqs", "128", "--max-num-batched-tokens", "8192"],
    "fp8": ["--quantization", "fp8", "--gpu-memory-utilization", "0.95", "--max-num-seqs", "256",
            "--max-num-batched-tokens", "8192"],
}

# Tuning variants, matching bf16fabig / fp8fabig / bf16cache in amd-instinct/run_amd.sh. There is no
# counterpart to AMD's attention-backend switch: vLLM already uses flash attention on CUDA.
BIG = ["--gpu-memory-utilization", "0.95", "--max-num-seqs", "512", "--max-num-batched-tokens", "32768"]
VARIANTS |= {
    "bf16big": BIG,
    "fp8big": BIG + ["--quantization", "fp8"],
    # The client cycles the same 64 images, so after the warm pass whole prompts are cached. Best case, not typical.
    "bf16cache": BIG + ["--enable-prefix-caching"],
    "fp8cache": BIG + ["--quantization", "fp8", "--enable-prefix-caching"],
}
# The AMD-sized settings above don't fit BF16 in 80 GB: Qwen has too few state blocks for 512 requests, and
# Cosmos3-Super has under 1 GiB left for its KV cache. These are sized for the H100 instead.
WIDE = ["--gpu-memory-utilization", "0.97", "--max-num-seqs", "256", "--max-num-batched-tokens", "16384"]
KV = ["--gpu-memory-utilization", "0.97", "--max-num-seqs", "256", "--max-num-batched-tokens", "8192"]
for _name, _args in (("wide", WIDE), ("kv", KV)):
    VARIANTS |= {
        f"bf16{_name}": _args,
        f"fp8{_name}": _args + ["--quantization", "fp8"],
        f"bf16{_name}cache": _args + ["--enable-prefix-caching"],
        f"fp8{_name}cache": _args + ["--quantization", "fp8", "--enable-prefix-caching"],
    }
# Batch size search: H100-sized settings, only --max-num-batched-tokens changes. 8k is "kv" and 16k is "wide" above.
for _k in (2, 4, 8, 16, 32):
    _args = ["--gpu-memory-utilization", "0.97", "--max-num-seqs", "256", "--max-num-batched-tokens", str(_k * 1024)]
    VARIANTS |= {f"bf16b{_k}k": _args, f"fp8b{_k}k": _args + ["--quantization", "fp8"]}
# Speculative decoding and per-channel FP8, on vLLM 0.36. "state" keeps Qwen's recurrent state in BF16, as in the best
# MI325X runs; mtpN drafts N tokens with Qwen's built-in layer. Runs that are compared with each other share all other flags.
STATE = ["--mamba-ssm-cache-dtype", "bfloat16"]
PTPC = ["--quantization", "fp8_per_channel"]


def sized(batch_k: int, seqs: int, mem: str = "0.97") -> list[str]:
    return ["--gpu-memory-utilization", mem, "--max-num-seqs", str(seqs), "--max-num-batched-tokens", str(batch_k * 1024)]


VARIANTS |= {
    "bf16spec": sized(8, 256, "0.95") + STATE,
    "ptpcspec": sized(8, 512, "0.95") + PTPC + STATE,
    "ptpcb4k_state": sized(4, 512) + PTPC + STATE,
    "bf16b4k_state": sized(4, 512) + STATE,
    "ptpcb4k": sized(4, 512) + PTPC,
    "ptpcb8k": sized(8, 512) + PTPC,
}
for _name in ("bf16spec", "ptpcspec"):
    for _n in (1, 3):
        VARIANTS[f"{_name}_mtp{_n}"] = VARIANTS[_name] + [
            "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": _n})]
TUNE_CONCURRENCY = {"bf16big": "1,64,128,256,512"}  # other tuning variants stop at 256, as on AMD

# (model, variant, vLLM version[, concurrency levels]), most informative first: if the budget runs out, the tail is skipped.
SUITES = {
    "h100-tuning": [
        ("qwen38", "bf16", "v032"),
        ("qwen38", "bf16", "v034"),
        ("qwen38", "bf16big", "v034"),
        ("cosmos3", "fp8big", "v034"),
        ("qwen38", "fp8big", "v034"),
        ("cosmos3", "bf16big", "v034"),
    ],
    "h100-sized": [
        ("qwen38", "bf16wide", "v034"),
        ("cosmos3", "fp8kv", "v034"),
        ("cosmos3", "bf16kv", "v034"),
        ("qwen38", "fp8wide", "v034"),
    ],
    "h100-batch": [
        ("cosmos3", "fp8b16k", "v034"),
        ("qwen38", "fp8b8k", "v034"),
        ("qwen38", "bf16b32k", "v034"),
        ("cosmos3", "fp8b4k", "v034"),
        ("qwen38", "bf16b4k", "v034"),
        ("cosmos3", "bf16b4k", "v034"),
    ],
    # The best sizes above sat at the small end of the range, so go one step smaller.
    "h100-batch-small": [
        ("cosmos3", "fp8b2k", "v034"),
        ("qwen38", "fp8b4k", "v034"),
        ("qwen38", "bf16b2k", "v034"),
    ],
    # Speculative decoding on and off, then the settings the MI325X had and the H100 had not. modal run ... --gpu-hours 2.5
    "h100-spec": [
        ("qwen38", "bf16spec", "v036", "1,16,128,256"),
        ("qwen38", "bf16spec_mtp1", "v036", "1,16,128,256"),
        ("qwen38", "bf16spec_mtp3", "v036", "1,16,128,256"),
        ("qwen38", "ptpcspec", "v036", "1,16,128,256,512"),
        ("qwen38", "ptpcspec_mtp1", "v036", "1,16,128,256"),
        ("qwen38", "ptpcspec_mtp3", "v036", "1,16,128,256"),
        ("cosmos3", "ptpcb4k", "v036", "1,128,256,512"),
        ("qwen38", "ptpcb4k_state", "v036", "256,512"),
        ("qwen38", "fp8b8k", "v036", "128,256"),
        ("cosmos3", "fp8b4k", "v036", "128,256"),
        ("cosmos3", "ptpcb8k", "v036", "128,256"),
        ("qwen38", "bf16b4k_state", "v036", "256,512"),
    ],
}


@app.function(image=dl_image, volumes={"/weights": vol, "/results": results_vol}, timeout=6 * 3600, retries=0)
def suite(name: str, runs: list[tuple[str, str, str]], budget_s: int, lanes: int = 2):
    """Runs `runs` on up to `lanes` H100s at once and starts nothing that could take GPU time past budget_s."""
    root = f"/results/{name}"
    os.makedirs(root, exist_ok=True)
    lock = threading.Lock()
    queue = list(runs)
    spent = {}  # run -> GPU seconds; RUN_TIMEOUT_S while it is running
    status = {"started": time.time(), "budget_s": budget_s, "runs": {}}

    def save():
        json.dump(status, open(f"{root}/status.json", "w"), indent=1)
        results_vol.commit()

    for model in dict.fromkeys(r[0] for r in runs):
        p = PROFILES[model]
        status["runs"]["download-" + model] = download.remote(p["repo"], p["dir"], p["patterns"])
        save()

    def lane():
        while True:
            with lock:
                if not queue:
                    return
                model, variant, ver, *levels = queue.pop(0)
                timeout_s = 15 * 60 if ver == "v036" else RUN_TIMEOUT_S
                label = f"{PROFILES[model]['label']}-{variant}-{ver}"
                if sum(spent.values()) + timeout_s > budget_s:
                    status["runs"][label] = {"state": "skipped: budget"}
                    save()
                    continue
                spent[label] = timeout_s
                status["runs"][label] = {"state": "running", "at": time.time()}
                save()
            t0 = time.time()
            tuned = variant not in ("bf16", "fp8")
            p = PROFILES[model]
            fn = {"v032": bench_v032, "v034": bench_v034, "v036": bench_v036}[ver]
            # Batch size does not change single-request outputs, so the search skips concurrency 1.
            if levels:
                conc = levels[0]
            elif name.startswith("h100-batch"):
                conc = "32,64,128" if model == "cosmos3" else "64,128,256"
            else:
                conc = TUNE_CONCURRENCY.get(variant, "1,64,128,256") if tuned else "1,8,16,32,64,128"
            try:
                res = fn.remote(p["dir"], p["served"], p["model_args"] + SHARED_ARGS + VARIANTS[variant], label, conc,
                                p["extra_body"], warm_rounds=1 if tuned else None, out_dir=f"{root}/{label}")
                done = {"state": "ok", "peak": max(round(l["out_tok_per_s"]) for l in res["levels"])}
            except Exception as e:
                res, done = None, {"state": "failed", "error": repr(e)[-3000:]}
            with lock:
                # Includes any wait for a GPU, so this never undercounts. A timeout is charged in full.
                spent[label] = time.time() - t0
                done["seconds"] = spent[label]
                status["runs"][label] = done
                if res:
                    json.dump(res, open(f"{root}/result_{label}.json", "w"), indent=1)
                save()

    threads = [threading.Thread(target=lane) for _ in range(lanes)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    status["finished"] = time.time()
    save()
    return status


@app.local_entrypoint()
def main(model: str = "cosmos3", mode: str = "bench", variant: str = "bf16",
         concurrency: str = "1,8,16,32,64,128", rounds: int = 3, warm_pass: bool = True, tag: str = "",
         suite_name: str = "h100-tuning", gpu_hours: float = 3.5):
    if mode == "suite":
        call = suite.spawn(suite_name, SUITES[suite_name], int(gpu_hours * 3600))
        print("suite started:", call.object_id, "-> volume llm-bench-results, folder", suite_name)
        return
    p = PROFILES[model]
    if mode == "download":
        print(download.remote(p["repo"], p["dir"], p["patterns"]))
        return
    label = f"{p['label']}-{variant}" + (f"-{tag}" if tag else "")
    res = bench.remote(p["dir"], p["served"], p["model_args"] + SHARED_ARGS + VARIANTS[variant], label,
                       concurrency, p["extra_body"], rounds, warm_pass)
    out = f"result_{label}.json"
    json.dump(res, open(out, "w"), indent=1)
    for lvl in res["levels"]:
        print(json.dumps({k: lvl[k] for k in ("concurrency", "ok", "errors", "out_tok_per_s", "req_per_s", "ttft_p50_s", "tpot_p50_ms")}))
    if res.get("warm_pass"):
        print("warm pass (cold):", [(l["concurrency"], round(l["out_tok_per_s"])) for l in res["warm_pass"]])
    print("ready_s", res["server_ready_s"], "image", res.get("vllm_image"), "->", out)
