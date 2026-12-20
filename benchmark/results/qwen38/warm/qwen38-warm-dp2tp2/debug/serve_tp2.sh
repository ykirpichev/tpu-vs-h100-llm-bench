#!/bin/bash
# One TP=2 server pinned to a chip pair: serve_tp2.sh <chips e.g. 0,1> <port>
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_XLA_CACHE_PATH=/dev/shm/xla_cache_$2
export TPU_VISIBLE_CHIPS=$1 TPU_VISIBLE_DEVICES=$1 ALLOW_MULTIPLE_LIBTPU_LOAD=1 ${TPU_EXTRA_ENV:-}
cd /bench
exec vllm serve /dev/shm/qwen3.8-27b --served-model-name qwen3.8-27b --generation-config vllm --tensor-parallel-size 2 --max-model-len 4096 --limit-mm-per-prompt '{"image": 1, "video": 0}' --no-enable-prefix-caching --mm-processor-cache-gb 0 --max-num-seqs ${MNS:-128} --max-num-batched-tokens 4096 --gpu-memory-utilization ${GMU:-0.90} --async-scheduling --port $2
