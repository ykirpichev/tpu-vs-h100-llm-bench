"""Throughput at a fixed mean time for a complete 150-token answer, from the saved closed-loop sweeps.

python3 benchmark/tools/fixed_response_time.py benchmark/results [output.json]

Mean answer time = mean TTFT + 149 x mean time per token (every answer is exactly 150 tokens). Between two measured loads of
the same run, answer time and tail efficiency are interpolated linearly in concurrency. Each figure is the highest throughput
with a mean answer time of at most the target, so a faster measured load below the target counts too. A gap wider than 8x is marked "thin".
Left out: prompt cache runs, the TPU runs that were still compiling, TorchTPU 0.32 (slower runner), and the vLLM 0.32 AITER
runs that change Cosmos3-Super outputs.
"""
import glob, json, os, sys

TARGETS = [5, 10, 20]
PRICE = {"TPU v6e-4": 2.53, "MI325X": 3.80, "H100": 4.29}
SKIP = ("cache", "v6e", "warm-v032/result_", "warm_pass", "amd-mi325x/bf16-v032", "tanh", "noaiter")


def setup(p):
    if "cosmos3-warm" in p or "qwen38-warm" in p or "tpu-" in p: return "TPU v6e-4", ("INT8" if "int8" in p else "BF16")
    return ("MI325X" if "mi325x" in p else "H100"), ("FP8" if "fp8" in p or "ptpc" in p else "BF16")


def at(levels, t):
    """Best (tok/s, concurrency, low, high) with a mean answer time of at most t, or None if one request already takes longer."""
    pts = [(l["concurrency"], l["ttft_mean_s"] + 0.149 * l["tpot_mean_ms"], l["out_tok_per_s"]) for l in levels]
    # A measured level within the target counts as measured: no gap, so low == high.
    found = [(tps, c, c, c) for c, L, tps in pts if L <= t]
    pts = sorted((c, L, tps * L / (150 * c)) for c, L, tps in pts)
    for (c0, l0, e0), (c1, l1, e1) in zip(pts, pts[1:]):
        if l0 <= t < l1:
            f = (t - l0) / (l1 - l0)
            c = c0 + f * (c1 - c0)
            found.append((150 * c / t * (e0 + f * (e1 - e0)), c, c0, c1))
    return max(found) if found else None


def table(R):
    """One row per model, accelerator, precision, speculative decoding setting and target time."""
    out = []
    for model in ("qwen38", "cosmos3"):
        runs = {}
        for f in glob.glob(R + model + "/**/result*.json", recursive=True):
            p = f[len(R):]
            if any(s in p for s in SKIP): continue
            runs[p] = json.load(open(f))["levels"]
        for spec in (False, True):
            for s in (("TPU v6e-4", "BF16"), ("TPU v6e-4", "INT8"), ("MI325X", "BF16"), ("H100", "BF16"), ("MI325X", "FP8"), ("H100", "FP8")):
                mine = {p: l for p, l in runs.items() if setup(p) == s and ("mtp" in p) == spec}
                for t in TARGETS:
                    c = [(at(l, t), p) for p, l in mine.items()]
                    c = [x for x in c if x[0]]
                    if not c: continue
                    row = {}
                    for name, sel in (("solid", [x for x in c if x[0][3] <= 8 * x[0][2]]), ("thin", [x for x in c if x[0][3] > 8 * x[0][2]])):
                        if sel:
                            (tps, conc, lo, hi), p = max(sel)
                            row[name] = dict(tps=round(tps), conc=round(conc), between=[lo, hi], usd_per_m=round(PRICE[s[0]] / tps / 3600 * 1e6, 2), run=p)
                    out.append(dict(model=model, accel=s[0], precision=s[1], speculative=spec, target_s=t, **row))
    return out


def main():
    R = os.path.abspath(sys.argv[1]) + "/"
    out = table(R)
    for r in out: print(r["model"], r["accel"], r["precision"], "spec" if r["speculative"] else "", r["target_s"], *[(k, r[k]["tps"], r[k]["conc"], r[k]["between"], r[k]["usd_per_m"], r[k]["run"][-60:]) for k in ("solid", "thin") if k in r])
    if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)
    # Interpolation error: drop each measured middle level and predict it from its neighbours.
    errs = []
    for f in glob.glob(R + "*/**/result*.json", recursive=True):
        if any(s in f[len(R):] for s in SKIP): continue
        L = {l["concurrency"]: l for l in json.load(open(f))["levels"]}
        for a, m, b in ((8, 16, 32), (16, 32, 64), (16, 64, 128), (32, 64, 128), (1, 8, 16), (64, 128, 256)):
            if {a, m, b} <= set(L):
                t = L[m]["ttft_mean_s"] + 0.149 * L[m]["tpot_mean_ms"]
                g = at([L[a], L[b]], t)
                errs.append((round(100 * (g[0] / L[m]["out_tok_per_s"] - 1), 1), (a, m, b), f[len(R):][-50:]))
    for w in {e[1] for e in errs}:
        v = [abs(e[0]) for e in errs if e[1] == w]; print(w, len(v), "median %.1f%% max %.1f%%" % (sorted(v)[len(v) // 2], max(v)))


if __name__ == "__main__":
    main()
