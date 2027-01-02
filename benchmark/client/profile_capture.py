"""Profile one load on a running vLLM server: an unprofiled baseline, then a short trace in steady state.

Runs next to the server (it reads the server log). For one scenario it
  1. sends unscored warm-up rounds, so compiling is over,
  2. measures throughput with the profiler off and keeps the server's per-step log lines for that window,
  3. starts the same load again and records WINDOW seconds with /start_profile and /stop_profile.
The server needs --profiler-config with torch_profiler_dir and --enable-logging-iteration-details.

  python profile_capture.py --scenario c128 --out /bench/cap

Scenarios: cN      N requests at a time, the benchmark's own image, prompt and 150 output tokens
           textN   the same number of prompt tokens without an image
           decodeN short prompt, 400 output tokens: generation only
           prefillN the benchmark's prompt with 1 output token: prompt processing only
"""

import argparse
import asyncio
import json
import os
import re
import time

import aiohttp

from bench_client import body, load_inputs, one, summarize


def payload(kind, model, prompt, image, extra, text_words):
    p = body(model, prompt, image, extra)
    if kind == "text":
        p["messages"][0]["content"] = " ".join(text_words)
    elif kind == "decode":
        p["messages"][0]["content"] = "Count upwards from one, in words, and never stop."
        p["max_tokens"] = p["min_tokens"] = 400
    elif kind == "prefill":
        p["max_tokens"] = p["min_tokens"] = 1
    return p


class Load:
    """Closed loop with `conc` workers. Runs until n_req requests are started or stop is set."""

    def __init__(self, session, url, make, images, conc, n_req=None):
        self.s, self.url, self.make, self.images, self.conc, self.n_req = session, url, make, images, conc, n_req
        self.started, self.stop, self.results = 0, False, []

    async def worker(self):
        while not self.stop and (self.n_req is None or self.started < self.n_req):
            i, self.started = self.started, self.started + 1
            try:
                self.results.append(await one(self.s, self.url, self.make(self.images[i % len(self.images)][1])))
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                self.results.append({"error": repr(e)})
                await asyncio.sleep(1)

    async def run(self):
        t0 = time.perf_counter()
        await asyncio.gather(*[self.worker() for _ in range(self.conc)])
        return self.results, time.perf_counter() - t0


async def text_of_length(session, url, model, prompt, images, extra):
    """Words whose prompt is as long in tokens as the benchmark's image prompt."""
    async def tokens(p):
        r = await one(session, url, {**p, "max_tokens": 1, "min_tokens": 1})
        return r["prompt_tokens"]
    target = await tokens(body(model, prompt, images[0][1], extra))
    words = (prompt.split() * 40)[:600]
    for _ in range(4):
        have = await tokens(payload("text", model, prompt, images[0][1], extra, words))
        if abs(have - target) <= 8:
            break
        n = max(50, round(len(words) * target / have))
        words = (prompt.split() * 60)[:n]
    return words


async def main_async(a):
    kind, conc = re.fullmatch(r"(c|text|decode|prefill)(\d+)(?:_\w+)?", a.scenario).groups()
    conc = int(conc)
    prompt, images = load_inputs(a.images, a.prompt)
    extra = json.load(open(a.extra_body)) if os.path.getsize(a.extra_body) else None
    url = a.base + "/v1/chat/completions"
    size = lambda: os.path.getsize(a.server_log)
    report = {"scenario": a.scenario, "kind": kind, "concurrency": conc, "window_s": a.window}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800), connector=aiohttp.TCPConnector(limit=0)) as s:
        async with s.get(a.base + "/v1/models") as r:
            model = (await r.json())["data"][0]["id"]
        words = await text_of_length(s, url, model, prompt, images, extra) if kind == "text" else None
        make = lambda img: payload(kind, model, prompt, img, extra, words)

        await Load(s, url, make, images, conc, max(8, a.warm_rounds * conc)).run()
        log0 = size()
        res, wall = await Load(s, url, make, images, conc, max(a.min_requests, a.rounds * conc)).run()
        report["baseline"] = summarize(res, wall, conc)
        await asyncio.sleep(1)
        log1 = size()
        with open(a.server_log, "rb") as f:
            f.seek(log0)
            steps = [ln for ln in f.read(log1 - log0).decode(errors="replace").splitlines() if "Iteration(" in ln]
        with open(os.path.join(a.out, a.scenario + ".steps.log"), "w") as f:
            f.write("\n".join(steps) + "\n")
        report["baseline_steps"] = len(steps)

        load = Load(s, url, make, images, conc)
        task = asyncio.create_task(load.run())
        # Until every first request is past its prompt, plus one answer's worth of mixed steps.
        lat = (report["baseline"]["ttft_mean_s"] or 1) + 1e-3 * 150 * (report["baseline"]["tpot_mean_ms"] or 10)
        await asyncio.sleep(a.settle or min(45, max(4, 1.5 * lat)))
        t = {"start_call": time.time()}
        opts = {"profile_prefix": a.scenario, "profiler_kwargs": {"python_tracer_level": a.python_level, "host_tracer_level": a.host_level}}
        async with s.post(a.base + "/start_profile", json=opts) as r:
            report["start_status"] = r.status
            if r.status != 200:
                report["start_error"] = (await r.text())[:500]
        t["started"] = time.time()
        if report["start_status"] == 200:
            await asyncio.sleep(a.window)
            t["stop_call"] = time.time()
            async with s.post(a.base + "/stop_profile") as r:
                report["stop_status"] = r.status
            t["stopped"] = time.time()
        load.stop = True
        await task
        report["times"] = t
        report["profiled_errors"] = [r["error"] for r in load.results if "error" in r][:3]
    with open(os.path.join(a.out, a.scenario + ".json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True)
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--images", default="/bench/img576")
    p.add_argument("--prompt", default="/bench/prompt.txt")
    p.add_argument("--extra-body", default="/bench/extra_body.json")
    p.add_argument("--server-log", default="/bench/vllm_tpu.log")
    p.add_argument("--out", default="/bench/cap")
    p.add_argument("--window", type=float, default=2.0)
    p.add_argument("--settle", type=float, default=0, help="seconds of load before the trace; 0 picks 1.5 answers")
    p.add_argument("--warm-rounds", type=int, default=2)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--min-requests", type=int, default=12)
    p.add_argument("--host-level", type=int, default=2)
    p.add_argument("--python-level", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
