#!/usr/bin/env bash
# Creates one Spot v6e-4 GKE cluster, runs warm-pass sweeps (WARM_PASS=1), and ALWAYS deletes the cluster,
# including on failure, Ctrl-C or when TPU_BUDGET_S runs out. Needs bash 4+, gcloud, kubectl and a staged
# kit in /tmp/bench (bash benchmark/stage.sh).
#   PROJECT=my-project bash benchmark/tpu-gke/run_warm_sweeps.sh
set -u
PROJECT=${PROJECT:?set PROJECT to your GCP project id}
CLUSTER=${CLUSTER:-cosmos-spot}
SWEEP=${SWEEP:-dec19}   # dec19, spec, fp8 or profile, see the bottom
ZONES=${ZONES:-"us-east1-d us-east5-b us-east5-a us-central1-b us-south1-a"}
LOG=/tmp/bench/orchestrate.log
DRIVER=/tmp/bench/k8s/drive_gke_resumable.sh
STOCK_DEADLINE=$(( $(date +%s) + ${STOCK_WAIT_S:-1800} ))   # keep going round ZONES until then
TPU_BUDGET_S=${TPU_BUDGET_S:-$((150*60))}
ZONE=""
log() { echo "$(date -u +%T) $*" | tee -a "$LOG"; }

cleanup() {
  trap - EXIT INT TERM
  [ -n "${WATCHDOG:-}" ] && kill "$WATCHDOG" 2>/dev/null
  pkill -f 'drive_(gke_resumable|profile).sh' 2>/dev/null
  if [ -n "$ZONE" ]; then
    log "deleting cluster $CLUSTER in $ZONE"
    for i in 1 2 3; do
      gcloud container clusters delete $CLUSTER --project=$PROJECT --location=$ZONE --quiet >>"$LOG" 2>&1 && break
      sleep 30
    done
  fi
  log "clusters remaining in $PROJECT:"
  gcloud container clusters list --project=$PROJECT 2>&1 | tee -a "$LOG"
  log "orchestrator exit"
}
trap cleanup EXIT INT TERM

# ---- get a cluster with a Spot v6e-4 node ----
while [ "$(date +%s)" -lt "$STOCK_DEADLINE" ] && [ -z "$ZONE" ]; do
for z in $ZONES; do
  [ "$(date +%s)" -gt "$STOCK_DEADLINE" ] && { log "no stock in time"; exit 2; }
  log "trying zone $z"
  ZONE=$z
  if ! gcloud container clusters create $CLUSTER --project=$PROJECT --location=$z \
       --node-locations=$z --machine-type=e2-medium --num-nodes=1 >>"$LOG" 2>&1; then
    log "cluster create failed in $z"
    gcloud container clusters describe $CLUSTER --project=$PROJECT --location=$z >/dev/null 2>&1 || ZONE=""
    [ -n "$ZONE" ] && { gcloud container clusters delete $CLUSTER --project=$PROJECT --location=$z --quiet >>"$LOG" 2>&1; ZONE=""; }
    continue
  fi
  TPU_T0=$(date +%s)
  if gcloud container node-pools create tpu --project=$PROJECT --location=$z --cluster=$CLUSTER \
       --node-locations=$z --machine-type=ct6e-standard-4t --num-nodes=1 --spot --timeout="${POOL_TIMEOUT_S:-1800}" >>"$LOG" 2>&1; then
    log "TPU node pool up in $z after $(( $(date +%s) - TPU_T0 )) s"
    break
  fi
  log "TPU node pool failed in $z; deleting cluster"
  # After a timeout the create operation still runs and blocks the delete, so retry until the cluster is gone.
  gone=0
  for i in $(seq 20); do
    gcloud container clusters delete $CLUSTER --project=$PROJECT --location=$z --quiet >>"$LOG" 2>&1 && { gone=1; break; }
    sleep 90
  done
  [ $gone = 1 ] || { log "could not delete the cluster in $z"; exit 3; }  # ZONE is still set, so cleanup tries again
  ZONE=""
done
done
[ -z "$ZONE" ] && { log "no zone worked"; exit 2; }
TPU_START=$(date +%s)
echo "$TPU_START" > /tmp/bench/tpu_start

# hard budget watchdog: kill everything (trap deletes cluster) after TPU_BUDGET_S
( sleep "$TPU_BUDGET_S"; echo "$(date -u +%T) BUDGET REACHED, aborting" >> "$LOG"; pkill -f 'drive_(gke_resumable|profile).sh'; kill -TERM $$ ) &
WATCHDOG=$!

gcloud container clusters get-credentials $CLUSTER --project=$PROJECT --location=$ZONE >>"$LOG" 2>&1
CTX=gke_${PROJECT}_${ZONE}_${CLUSTER}
K="kubectl --context $CTX"

run() { # label, model profile, env...
  local label=$1 profile=$2; shift 2
  log "=== run $label ($profile $*) start"
  $K delete pod bench-tpu --ignore-not-found --wait=true >/dev/null 2>&1
  local t0=$(date +%s)
  env "$@" WARM_PASS=1 bash $DRIVER "$CTX" "$label" "$profile" >>"$LOG" 2>&1
  log "=== run $label exit=$? in $(( $(date +%s) - t0 )) s"
}

if [ "$SWEEP" = dec19 ]; then
# The runs behind the Dec 19, 2026 update. Each gets a fresh server.
run qwen38-warm-v032 qwen38 TPU_IMAGE=vllm/vllm-torchtpu:v0.32.0
run qwen38-warm-v034 qwen38 TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0
run qwen38-warm-v034-hiconc qwen38 TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0 MAX_NUM_SEQS=256 "LEVELS=128 192 256"
run cosmos3-warm-v032 cosmos3 TPU_IMAGE=vllm/vllm-torchtpu:v0.32.0 MAX_NUM_SEQS=256 "LEVELS=1 8 16 32 64 128 192 256"
run cosmos3-warm-v034 cosmos3 TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0 MAX_NUM_SEQS=256 "LEVELS=1 8 16 32 64 128 192 256"
elif [ "$SWEEP" = spec ]; then
# Speculative decoding on and off, then the batch size search (4,096 is the setting of every earlier TPU run).
# Most useful first: when TPU_BUDGET_S runs out, the tail is lost.
V=TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0
mtp() { echo "EXTRA_SERVE_ARGS=--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$1}'"; }
run qwen38-b4k qwen38 $V MAX_NUM_SEQS=256 "LEVELS=1 16 128 192 256"
run qwen38-b4k-mtp1 qwen38 $V MAX_NUM_SEQS=256 "LEVELS=1 16 128 256" "$(mtp 1)"
run qwen38-b4k-mtp3 qwen38 $V MAX_NUM_SEQS=256 "LEVELS=1 16 128 256" "$(mtp 3)"
run qwen38-b8k qwen38 $V MAX_NUM_SEQS=256 MAX_BATCHED=8192 "LEVELS=128 192 256"
run cosmos3-b4k cosmos3 $V MAX_NUM_SEQS=256 "LEVELS=64 128 192"
run cosmos3-b8k cosmos3 $V MAX_NUM_SEQS=256 MAX_BATCHED=8192 "LEVELS=64 128 192"
run qwen38-b16k qwen38 $V MAX_NUM_SEQS=256 MAX_BATCHED=16384 "LEVELS=128 192 256"
run cosmos3-b16k cosmos3 $V MAX_NUM_SEQS=256 MAX_BATCHED=16384 "LEVELS=64 128 192"
run qwen38-b2k qwen38 $V MAX_NUM_SEQS=256 MAX_BATCHED=2048 "LEVELS=128 192 256"
run cosmos3-b2k cosmos3 $V MAX_NUM_SEQS=256 MAX_BATCHED=2048 "LEVELS=64 128 192"
elif [ "$SWEEP" = fp8 ]; then
# 8-bit against a BF16 control on the same machine. "layers" matches the language model only; the vision tower uses "blocks".
V="TPU_IMAGE=vllm/vllm-torchtpu:v0.34.0"
L="LEVELS=1 16 32 64 128 192 256"
run qwen38-fp8 qwen38 $V MAX_NUM_SEQS=256 "$L" TPU_ENV=QUANTIZE_ON_LOAD_PREFIXES=layers
run qwen38-bf16 qwen38 $V MAX_NUM_SEQS=256 "$L"
run cosmos3-fp8 cosmos3 $V MAX_NUM_SEQS=256 "$L" TPU_ENV=QUANTIZE_ON_LOAD_PREFIXES=layers
run cosmos3-bf16 cosmos3 $V MAX_NUM_SEQS=256 "$L"
run qwen38-int8 qwen38-fp8ckpt $V MAX_NUM_SEQS=256 "$L" TPU_ENV=REQUANTIZE_WEIGHT_DTYPE=int8
elif [ "$SWEEP" = profile ]; then
# Where the time goes: traces and per-step times. Most useful first.
DRIVER=/tmp/bench/k8s/drive_profile.sh
run prof-qwen38-bf16 qwen38 "SCENARIOS=c128 c1 c16 prefill64 decode128 text128 c192 c256"
run prof-cosmos3-bf16 cosmos3 "SCENARIOS=c128 c1"
run prof-qwen38-int8 qwen38-fp8ckpt "SCENARIOS=c128 c1 c192" TPU_ENV=REQUANTIZE_WEIGHT_DTYPE=int8
run prof-qwen38-linear qwen38 "SCENARIOS=c128 c16 c64" TPU_ENV=TPU_TOKEN_BUCKET_LINEAR=1
run prof-qwen38-tiling qwen38 "SCENARIOS=c128 c1" TPU_ENV=TPU_ENABLE_GDN_DYNAMIC_TILING=1
fi
log "TPU wall time $(( $(date +%s) - TPU_START )) s"
