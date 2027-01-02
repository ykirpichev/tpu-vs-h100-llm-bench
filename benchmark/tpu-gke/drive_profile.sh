#!/bin/bash
# Profiles one server on the GKE TPU pod: bash drive_profile.sh <kube-context> <label> <model-profile>
#   SCENARIOS="c128 c1 ..."   see client/profile_capture.py
#   TPU_ENV="NAME=value ..."  extra environment for the server
# The server and every capture run detached in the pod and are polled, so a dropped API connection costs nothing.
# A pod is replaced only when Kubernetes itself reports it gone or failed.
set -u
CTX=$1; LABEL=$2; PROFILE=$3
KIT=${KIT:-/tmp/bench}
TPU_IMAGE=${TPU_IMAGE:-vllm/vllm-torchtpu:v0.34.0}
SCENARIOS=${SCENARIOS:?}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}; MAX_BATCHED=${MAX_BATCHED:-4096}
POLL=${POLL:-10}
CAPTURE_TIMEOUT_S=${CAPTURE_TIMEOUT_S:-900}; READY_TIMEOUT_S=${READY_TIMEOUT_S:-1500}; POD_TIMEOUT_S=${POD_TIMEOUT_S:-2700}
# shellcheck source=/dev/null
source "$KIT/models/$PROFILE.sh"
OUT=$KIT/out/$LABEL; mkdir -p "$OUT"
K="kubectl --context $CTX --request-timeout=0"
log() { echo "$(date -u +%T) $*" | tee -a "$OUT/driver.log"; }
ex() { $K exec bench-tpu -- bash -lc "$1"; }
# A short command that changes nothing or may be repeated: try again when the API server is away.
ex_retry() { local i; for i in 1 2 3 4 5 6; do ex "$1" 2>/dev/null && return 0; sleep "$POLL"; done; return 1; }
# Running, Gone, or another phase. Gone only when the API server answers that there is no such pod.
phase() {
  local i o
  for i in $(seq 30); do
    if o=$($K get pod bench-tpu --ignore-not-found -o 'jsonpath={.status.phase}' 2>/dev/null); then echo "${o:-Gone}"; return; fi
    sleep "$POLL"
  done
  echo Unknown
}

# After a timeout: is the pod still reachable? If not, its machine is gone although the pod still says Running.
reachable() { ex_retry true && return 0; log "pod unreachable, replacing it"; $K delete pod bench-tpu --ignore-not-found --grace-period=0 --force >/dev/null 2>&1; return 1; }

bring_up() {
  local t0 p i
  p=$(phase)
  if [ "$p" != Running ]; then
    log "pod state $p, requesting a new pod ($TPU_IMAGE)"
    $K delete pod bench-tpu --ignore-not-found --wait=true >/dev/null 2>&1
    sed "s#TPU_IMAGE#$TPU_IMAGE#" "$KIT/k8s/tpu-pod.yaml" | $K apply -f - >/dev/null || return 1
    t0=$(date +%s)
    until [ "$(phase)" = Running ]; do
      [ $(( $(date +%s) - t0 )) -gt "$POD_TIMEOUT_S" ] && { log "no pod in time"; return 1; }
      sleep "$POLL"
    done
    log "pod running"
  fi
  ex "curl -s -m 5 localhost:8000/v1/models" 2>/dev/null | grep -q "$SERVED_NAME" && return 0
  if ! ex "test -f /bench/.started" 2>/dev/null; then
    for i in 1 2 3; do
      tar -C "$KIT" --exclude out --exclude k8s --exclude images -cf - . | $K exec -i bench-tpu -- bash -c 'mkdir -p /bench && tar -C /bench -xf -' && break
      sleep "$POLL"
    done
    [ "$INSTALL_PLUGIN" = 1 ] && { ex_retry "pip install -q --no-deps /bench/pkgs/transformers-cosmos3 /bench/pkgs/vllm-cosmos3 >/dev/null 2>&1" || return 1; }
    ex_retry "pip install -q aiohttp 'huggingface_hub[hf_transfer]' >/dev/null 2>&1" || return 1
    t0=$(date +%s)
    ex_retry "HF_HUB_ENABLE_HF_TRANSFER=1 python -c \"from huggingface_hub import snapshot_download; snapshot_download('$MODEL_REPO', local_dir='$MODEL_DIR', max_workers=32, allow_patterns=$ALLOW_PATTERNS)\" >/dev/null 2>&1" || return 1
    log "weights downloaded in $(( $(date +%s) - t0 )) s"
    ex_retry "test -f /bench/.started || { touch /bench/.started; setsid nohup bash /bench/serve.sh < /dev/null > /bench/vllm_tpu.log 2>&1 & }" || return 1
    log "serve started"
  fi
  t0=$(date +%s)
  until ex "curl -s -m 5 localhost:8000/v1/models" 2>/dev/null | grep -q "$SERVED_NAME"; do
    [ "$(phase)" = Running ] || { log "pod lost while starting"; return 1; }
    if ex "grep -qE 'Traceback|EngineCore failed' /bench/vllm_tpu.log" 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt "$READY_TIMEOUT_S" ]; then
      reachable || return 1
      sleep "$POLL"; ex "cat /bench/vllm_tpu.log" > "$OUT/vllm_fail.log"; log "server failed, see vllm_fail.log"; exit 3
    fi
    sleep "$POLL"
  done
  log "server ready after $(( $(date +%s) - t0 )) s"
}

# Copies a file off the pod and checks it.
fetch() {
  local want i
  want=$(ex_retry "sha256sum < $1") || return 1
  for i in 1 2 3; do
    ex "cat $1" > "$2" 2>/dev/null; [ "$(sha256sum < "$2")" = "$want" ] && return 0
    sleep "$POLL"
  done
  rm -f "$2"; return 1
}

cat > "$KIT/serve.sh" <<EOF
#!/bin/bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_XLA_CACHE_PATH=/dev/shm/xla_cache ${TPU_ENV:-}
cd /bench
exec vllm serve $MODEL_DIR --served-model-name $SERVED_NAME $MODEL_ARGS \\
  --generation-config vllm --tensor-parallel-size 4 --max-model-len 4096 \\
  --limit-mm-per-prompt '{"image": 1, "video": 0}' --no-enable-prefix-caching --mm-processor-cache-gb 0 \\
  --max-num-seqs $MAX_NUM_SEQS --max-num-batched-tokens $MAX_BATCHED --gpu-memory-utilization 0.90 \\
  --async-scheduling --port 8000 --enable-logging-iteration-details \\
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/bench/prof", "ignore_frontend": true}'
EOF
printf '%s' "$EXTRA_BODY" > "$KIT/extra_body.json"

capture() { # returns 0 when the scenario is on this machine
  local s=$1 t0 st
  bring_up || return 1
  ex_retry "mkdir -p /bench/cap; test -f /bench/cap/$s.started || { touch /bench/cap/$s.started; cd /bench; setsid nohup bash -c 'python profile_capture.py --scenario $s > cap/$s.stdout 2>&1; echo \$? > cap/$s.rc' < /dev/null > /dev/null 2>&1 & }" || return 1
  log "$s start"
  t0=$(date +%s)
  while :; do
    sleep "$POLL"
    st=$(ex "cat /bench/cap/$s.rc 2>/dev/null || echo running" 2>/dev/null)
    case $st in running|"") ;; *) break ;; esac
    [ "$(phase)" = Running ] || { log "$s: pod lost"; return 1; }
    [ $(( $(date +%s) - t0 )) -gt "$CAPTURE_TIMEOUT_S" ] && { reachable || return 1; log "$s: timed out"; ex "cat /bench/cap/$s.stdout" > "$OUT/$s.stdout" 2>/dev/null; st=timeout; break; }
  done
  if [ "$st" != 0 ]; then
    ex "tail -c 3000 /bench/cap/$s.stdout" > "$OUT/$s.stdout" 2>/dev/null; log "$s failed ($st)"
    ex "tail -c 200000 /bench/vllm_tpu.log" > "$OUT/vllm_tail_$s.log" 2>/dev/null
    touch "$OUT/$s.failed"; return 0
  fi
  ex_retry "cd /bench && tar -czf /tmp/$s.tgz cap/$s.* \$(test -d prof/$s && echo prof/$s)" && fetch "/tmp/$s.tgz" "$OUT/$s.tgz" || { log "$s: copy failed"; return 1; }
  ex "rm -rf /bench/prof/$s /tmp/$s.tgz" >/dev/null 2>&1
  log "$s done, $(du -h "$OUT/$s.tgz" | cut -f1): $(tar -xzOf "$OUT/$s.tgz" "cap/$s.json" | tr -d '\n ' | grep -oE '"(out_tok_per_s|start_status|stop_status)":[0-9.]+' | tr '\n' ' ')"
}

for s in $SCENARIOS; do
  for try in 1 2 3; do
    [ -s "$OUT/$s.tgz" ] || [ -e "$OUT/$s.failed" ] && break
    capture "$s" || { log "$s: try $try interrupted"; sleep "$POLL"; }
  done
done
ex_retry "gzip -c /bench/vllm_tpu.log > /tmp/log.gz" && fetch /tmp/log.gz "$OUT/vllm_tpu.log.gz"
log "all scenarios done"
