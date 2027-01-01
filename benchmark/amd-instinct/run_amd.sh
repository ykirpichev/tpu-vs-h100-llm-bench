#!/bin/bash
# AMD Instinct side of the benchmark. Runs unattended on a one-GPU ROCm VM with Docker.
# Same client, images, prompt, flags and warm pass as h100-modal/modal_app.py.
#
#   bash benchmark/amd-instinct/run_amd.sh                         # default RUNS below
#   RUNS="qwen38:bf16:v0.32.0" bash benchmark/amd-instinct/run_amd.sh
#   RUNS="$(grep -v '^#' benchmark/amd-instinct/tuning-runs.txt)" bash benchmark/amd-instinct/run_amd.sh
#
# Results: $OUT/<label>/{result.json,warm_pass.json,vllm.log,gpu.txt}, then $OUT/DONE or $OUT/FAILED.
# The VM bills until it is DESTROYED, not just powered off. This script does not destroy it.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
WORK=${WORK:-/mnt/bench}
OUT=${OUT:-$WORK/results}
IMAGE_REPO=${IMAGE_REPO:-vllm/vllm-openai-rocm}
# model:variant:vLLM version[:concurrency levels]. Together these reproduce every run in benchmark/results/*/amd-mi325x.
# bf16tanh and bf16noaiter are checks on why AMD outputs differ from H100 (see run_one).
RUNS=${RUNS:-"cosmos3:bf16:v0.34.0 qwen38:bf16:v0.34.0 cosmos3:bf16:v0.32.0 qwen38:bf16:v0.32.0 \
cosmos3:fp8:v0.32.0 cosmos3:bf16tanh:v0.32.0 cosmos3:bf16noaiter:v0.32.0"}
CONCURRENCY=${CONCURRENCY:-1,8,16,32,64,128}
ROUNDS=${ROUNDS:-3}
READY_TIMEOUT=${READY_TIMEOUT:-3600}
AITER=${AITER:-1}
NAME=bench-vllm

mkdir -p "$OUT" "$WORK/weights"
rm -f "$OUT/DONE" "$OUT/FAILED"
exec > >(tee -a "$OUT/driver.log") 2>&1
# cloud-init.sh sets RUNS_PATH, so a list pushed to the branch replaces the one the VM booted with.
[ -n "${RUNS_PATH:-}" ] && RUNS=$(grep -v '^#' "$REPO/$RUNS_PATH")
log() { echo "[$(date -u +%FT%TZ)] $*"; }
trap 'docker rm -f $NAME >/dev/null 2>&1' EXIT

setup() {
  DEST=$WORK/kit
  if [ "$(ls "$DEST/img576" 2>/dev/null | wc -l)" -lt 64 ]; then
    command -v python3 >/dev/null && python3 -m venv --help >/dev/null 2>&1 || return 1
    python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q awscli pillow || return 1
    PATH="$WORK/venv/bin:$PATH" DEST=$DEST bash "$REPO/benchmark/stage.sh" || { log "staging images failed"; return 1; }
  fi
  [ "$(ls "$DEST/img576" | wc -l)" -eq 64 ] || { log "expected 64 images"; return 1; }
}

in_container() { docker exec -i "$NAME" "$@"; }

run_one() {
  local model=$1 variant=$2 ver=$3 levels=${4:-} dir
  local image=$IMAGE_REPO:$ver v=${ver%.*}
  # Nightly tags are nightly-<commit>; keep seven characters of it.
  case $ver in nightly-*) v=nightly${ver#nightly-}; v=${v:0:14} ;; esac
  local label="$model-amd-$variant-${v//./}"
  dir=$OUT/$label; mkdir -p "$dir"
  [ -f "$dir/finished" ] && { log "$label: already finished, skipping"; return 0; }
  docker pull -q "$image" || return 1
  docker image inspect "$image" --format '{{json .RepoDigests}}' > "$dir/image_digest.txt"
  local MODEL_REPO SERVED_NAME ALLOW_PATTERNS INSTALL_PLUGIN MODEL_ARGS EXTRA_BODY MODEL_DIR
  # shellcheck disable=SC1090
  source "$REPO/benchmark/models/$model.sh"
  local weights=/weights/${MODEL_REPO##*/}
  local aiter=$AITER conc=$CONCURRENCY envs= patch_tgemm=
  local vargs="--max-num-seqs ${MAX_NUM_SEQS:-256}" warm_rounds=$ROUNDS
  local fa="--attention-backend ROCM_AITER_FA" big="--max-num-batched-tokens 32768 --max-num-seqs 512"
  case $variant in
    bf16|bf16tanh) ;;
    bf16noaiter) aiter=0 conc=1 ;;
    fp8) vargs="$vargs --quantization fp8" ;;
    # Tuning. vLLM picks ROCM_ATTN for the decoder by default; these select AMD's AITER flash attention.
    bf16fa) vargs="$vargs $fa" ;;
    # VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1, which AMD suggests here, crashes both models at startup on 0.34.
    bf16fabig) vargs="$fa $big" ;;
    fp8fabig) vargs="$fa $big --quantization fp8" ;;
    # The client cycles the same 64 images, so after the warm pass whole prompts are cached. Best case, not typical.
    bf16cache) vargs="$fa $big --enable-prefix-caching" ;;
    # Batch size search: bf16b16k is BF16 with a 16,384-token batch and up to 1,024 requests.
    # "ptpc" is per-channel FP8 (use vLLM 0.36: on 0.34 its fused kernels make Qwen repeat one word), "ckpt" is Qwen's own FP8 checkpoint. Suffixes, joined with "_", add one setting each:
    #   blas   TORCH_BLAS_PREFER_HIPBLASLT=1 (AMD's vLLM guide)
    #   hip    VLLM_ROCM_USE_AITER_LINEAR_HIPBMM=1: AMD's FP8 multiply on hipBLASLt, needs ptpc
    #   tgemm  use AMD's tuned BF16 multiply, which vLLM only turns on for MI350X and newer
    #   state  keep Qwen's recurrent state in BF16 instead of FP32
    #   kvfp8  FP8 KV cache
    #   rust   VLLM_USE_RUST_FRONTEND=1
    #   nofuse no fused norm/activation + FP8 quantization kernels
    #   nograph no graph capture
    #   mtpN   speculative decoding with N tokens from the built-in draft layer (Qwen3.8-27B only)
    bf16b*k|bf16b*k_*|fp8b*k|fp8b*k_*|ptpcb*k|ptpcb*k_*|ckptb*k|ckptb*k_*|bf16b*kblas)
      local k=${variant%%_*} opt
      k=${k%blas}; k=${k#fp8b}; k=${k#ptpcb}; k=${k#ckptb}; k=${k#bf16b}; k=${k%k}
      vargs="$fa --max-num-batched-tokens $((k * 1024)) --max-num-seqs 1024"
      case $variant in fp8*) vargs="$vargs --quantization fp8" ;; ptpc*) vargs="$vargs --quantization fp8_per_channel" ;;
        ckpt*) MODEL_REPO=$MODEL_REPO-FP8; weights=/weights/${MODEL_REPO##*/} ;; esac
      case $variant in *kblas) envs="-e TORCH_BLAS_PREFER_HIPBLASLT=1" ;; esac
      for opt in $(cut -s -d_ -f2- <<< "$variant" | tr _ ' '); do
        case $opt in
          blas) envs="$envs -e TORCH_BLAS_PREFER_HIPBLASLT=1" ;;
          hip) envs="$envs -e VLLM_ROCM_USE_AITER_LINEAR_HIPBMM=1" ;;
          rust) envs="$envs -e VLLM_USE_RUST_FRONTEND=1" ;;
          state) vargs="$vargs --mamba-ssm-cache-dtype bfloat16" ;;
          nofuse) vargs="$vargs -cc.pass_config.fuse_norm_quant=False -cc.pass_config.fuse_act_quant=False" ;;
          nograph) vargs="$vargs -cc.cudagraph_mode=NONE" ;;
          kvfp8) vargs="$vargs --kv-cache-dtype fp8" ;;
          tgemm) patch_tgemm=1 ;;
          mtp[1-9]) vargs="$vargs --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${opt#mtp}}'" ;;
          *) log "unknown option $opt in $variant"; return 1 ;;
        esac
      done ;;
    *) log "unknown variant $variant"; return 1 ;;
  esac
  case $variant in *fa*|*cache) conc=${TUNE_CONCURRENCY:-1,64,128,256} warm_rounds=1 ;; esac
  [ "$model:$variant" = qwen38:bf16fabig ] && conc=$conc,512
  local warm_conc=$conc
  # A fourth field in RUNS names the levels; the warm pass then runs at 256 only (each level still gets its own
  # unscored round first).
  [ -n "$levels" ] && conc=$levels warm_conc=256 warm_rounds=1
  docker rm -f "$NAME" >/dev/null 2>&1
  docker run -d --name "$NAME" --device=/dev/kfd --device=/dev/dri --group-add video \
    --security-opt seccomp=unconfined --ipc=host --ulimit nofile=65536:65536 \
    -e VLLM_ROCM_USE_AITER="$aiter" $envs \
    -v "$WORK/weights:/weights" -v "$WORK/kit:/bench:ro" -v "$dir:/out" \
    --entrypoint sleep "$image" infinity >/dev/null || return 1
  in_container pip install -q aiohttp || return 1
  # Once per VM: the matrix multiply speed this GPU reaches, next to its 1,307 (BF16) TFLOPS peak.
  [ -f "$OUT/matmul.txt" ] || in_container timeout 180 python3 - > "$OUT/matmul.txt" 2>&1 < "$HERE/matmul.py"
  if [ "$INSTALL_PLUGIN" = 1 ]; then
    in_container sh -c 'cp -r /bench/pkgs /tmp/pkgs && pip install -q --no-deps /tmp/pkgs/transformers-cosmos3 /tmp/pkgs/vllm-cosmos3' || return 1
  fi
  if [ "$variant" = bf16tanh ]; then
    # vLLM on ROCm replaces the vision encoder's tanh GELU with the exact one. Put tanh back, as on H100.
    in_container python3 - <<'PY' || return 1
import importlib.util, os, re
p = os.path.join(os.path.dirname(importlib.util.find_spec("vllm").origin), "model_executor/layers/activation.py")
s = open(p).read()
s, n = re.subn(r'(def _get_gelu_pytorch_tanh.*?return nn\.GELU\(approximate=)"none"', r'\1"tanh"', s, count=1, flags=re.S)
assert n == 1, "activation.py changed"
open(p, "w").write(s)
PY
  fi
  if [[ $variant == *_hip* ]]; then
    # The hipBLASLt multiply needs sizes divisible by 32, but vLLM checks 16 and then crashes on the vision
    # encoder's 4,304-wide layers. Send those to the next kernel instead.
    in_container python3 - <<'PY' || return 1
import glob, importlib.util, os
root = os.path.dirname(importlib.util.find_spec("vllm").origin)
old, n = "N >= 16 and N % 16 == 0 and K % 16 == 0", 0
for p in glob.glob(root + "/model_executor/kernels/linear/**/aiter.py", recursive=True):
    s = open(p).read()
    n += s.count(old)
    open(p, "w").write(s.replace(old, "N >= 32 and N % 32 == 0 and K % 32 == 0"))
assert n, "aiter.py changed"
PY
  fi
  if [ -n "$patch_tgemm" ]; then
    in_container python3 - <<'PY' || return 1
import importlib.util, os, re
p = os.path.join(os.path.dirname(importlib.util.find_spec("vllm").origin), "_aiter_ops.py")
s = open(p).read()
s, n = re.subn(r"(def is_tgemm_enabled\(cls\) -> bool:.*?return cls\.is_linear_enabled\(\)) and on_gfx950\(\)", r"\1", s, count=1, flags=re.S)
assert n == 1, "_aiter_ops.py changed"
open(p, "w").write(s)
PY
  fi
  log "$label: weights"
  in_container python3 -c "from huggingface_hub import snapshot_download as d; d('$MODEL_REPO', local_dir='$weights', allow_patterns=$ALLOW_PATTERNS, max_workers=16)" || return 1

  local t0=$SECONDS
  rm -f "$dir/vllm.exit"
  log "$label: serve"
  docker exec -d "$NAME" bash -c "vllm serve $weights --served-model-name $SERVED_NAME $MODEL_ARGS \
    --generation-config vllm --max-model-len 4096 --limit-mm-per-prompt '{\"image\": 1, \"video\": 0}' \
    --no-enable-prefix-caching --mm-processor-cache-gb 0 --async-scheduling --port 8000 \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 8192 $vargs ${SERVE_EXTRA:-} > /out/vllm.log 2>&1; echo \$? > /out/vllm.exit"
  until in_container python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/v1/models', timeout=5)" 2>/dev/null; do
    [ -f "$dir/vllm.exit" ] && { log "$label: vllm exited"; tail -40 "$dir/vllm.log"; return 1; }
    [ $((SECONDS - t0)) -gt "$READY_TIMEOUT" ] && { log "$label: not ready in time"; return 1; }
    sleep 5
  done
  echo $((SECONDS - t0)) > "$dir/server_ready_s.txt"
  log "$label: ready after $(cat "$dir/server_ready_s.txt") s"

  local cmd=(python3 /bench/bench_client.py --images /bench/img576 --prompt /bench/prompt.txt
             --concurrency "$conc" --rounds "$ROUNDS" --label "$label")
  [ -n "$EXTRA_BODY" ] && cmd+=(--extra-body "$EXTRA_BODY")
  log "$label: unscored warm pass"
  in_container "${cmd[@]}" --concurrency "$warm_conc" --rounds "$warm_rounds" --warmup-rounds 0 --out /out/warm_pass.json || return 1
  log "$label: scored sweep"
  while sleep 10; do date -u +%T; in_container amd-smi metric --usage --power --clock --temperature; done > "$dir/gpu_load.txt" 2>&1 &
  local mon=$!
  in_container "${cmd[@]}" --out /out/result.json || { kill $mon; return 1; }
  kill $mon
  { in_container amd-smi static --asic --vram --driver || in_container rocm-smi; } > "$dir/gpu.txt" 2>&1
  { in_container amd-smi metric --mem-usage || true; in_container vllm --version; } >> "$dir/gpu.txt" 2>&1
  touch "$dir/finished"
  log "$label: finished"
}

# A VM started by cloud-init.sh has no SSH. After a failure, wait for a fix on the branch and start again;
# finished runs and downloaded weights are kept.
retry_on_push() {
  [ "$REPO" = "$WORK/repo" ] || return 0
  local old; old=$(git -C "$REPO" rev-parse HEAD)
  log "waiting for a new commit after ${old:0:7}"
  while sleep 20; do
    git -C "$REPO" pull -q --ff-only || continue
    [ "$(git -C "$REPO" rev-parse HEAD)" = "$old" ] || exec bash "$REPO/benchmark/amd-instinct/run_amd.sh"
  done
}

log "runs: $RUNS, commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
if ! setup; then log "setup failed"; touch "$OUT/FAILED"; retry_on_push; exit 1; fi
failed=0
for r in $RUNS; do
  IFS=: read -r m var ver levels <<< "$r"
  run_one "$m" "$var" "$ver" "$levels" || { log "$r FAILED"; failed=1; }
  tar -C "$WORK" -czf "$WORK/results.tgz.tmp" "$(basename "$OUT")" && mv "$WORK/results.tgz.tmp" "$WORK/results.tgz"
  # On a cloud-init VM, pick up a changed run list or driver between runs. Finished runs are skipped.
  if [ -n "${RUNS_PATH:-}" ]; then
    old=$(git -C "$REPO" rev-parse HEAD)
    git -C "$REPO" pull -q --ff-only
    if [ "$(git -C "$REPO" rev-parse HEAD)" != "$old" ]; then
      exec bash "$REPO/benchmark/amd-instinct/run_amd.sh"
    fi
  fi
done
[ $failed = 0 ] && touch "$OUT/DONE" || touch "$OUT/FAILED"
log "all runs attempted (failed=$failed)"
[ $failed = 0 ] || retry_on_push
