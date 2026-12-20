#!/bin/bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_XLA_CACHE_PATH=/dev/shm/xla_cache 
cd /bench
exec vllm serve /dev/shm/qwen3.8-27b --served-model-name qwen3.8-27b --generation-config vllm --tensor-parallel-size 2 --data-parallel-size 2 --max-model-len 4096 --limit-mm-per-prompt '{"image": 1, "video": 0}' --no-enable-prefix-caching --mm-processor-cache-gb 0 --max-num-seqs ${MNS:-64} --max-num-batched-tokens 4096 --gpu-memory-utilization ${GMU:-0.90} --async-scheduling --port 8000
