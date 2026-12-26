"""Sustained dense matrix multiply speed in TFLOPS, with the shapes of a 5,120-wide model layer."""
import time

import torch

for name, m, k, n in [("square", 16384, 16384, 16384), ("mlp batch 8k", 8192, 5120, 17408), ("mlp batch 32k", 32768, 5120, 17408)]:
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    t0, reps = time.perf_counter(), 0
    while time.perf_counter() - t0 < 8:
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        reps += 10
    print(f"{name}: {2 * m * k * n * reps / (time.perf_counter() - t0) / 1e12:.0f} TFLOPS", flush=True)
