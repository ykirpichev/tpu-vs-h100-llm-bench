#!/bin/bash
# Second safety net on the controller VM, independent of run_warm_sweeps.sh. It deletes the cluster cosmos-spot as soon
# as that script is no longer running, or at STOP_AT whatever happens, and retries until Google's list shows it gone.
# It then removes the firewall rule at CLOSE_AT. Run it as a service that restarts:
#   systemd-run --unit bench-guard -p Restart=on-failure -p RestartSec=30 -E STOP_AT=... -E CLOSE_AT=... bash guard.sh
set -u
export HOME=${HOME:-/root}
STOP_AT=$(date -d "${STOP_AT:?UTC time}" +%s) || exit 1
CLOSE_AT=$(date -d "${CLOSE_AT:?UTC time}" +%s) || exit 1
CLUSTER=${CLUSTER:-cosmos-spot}
RULE=${RULE:-bench-controller-http}
EVERY=${EVERY:-60}
OLD_VM=${OLD_VM:-}       # optional: once this VM is gone, also remove its rule OLD_RULE
OLD_RULE=${OLD_RULE:-}
LOG=${LOG:-/tmp/bench/out/guard.log}
PROJECT=${PROJECT:-$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/project/project-id)}
[ -n "$PROJECT" ] || exit 1
log() { echo "$(date -u +'%F %T') $*" >> "$LOG"; }
last=""
say() { [ "$*" = "$last" ] || log "$*"; last="$*"; }   # log changes only

log "guard started"
while :; do
  now=$(date +%s)
  if [ -n "$OLD_VM" ] && [ -n "$OLD_RULE" ] \
     && vm=$(gcloud compute instances list --project "$PROJECT" --filter "name=$OLD_VM" --format 'value(name)' 2>> "$LOG") && [ -z "$vm" ] \
     && rule=$(gcloud compute firewall-rules list --project "$PROJECT" --filter "name=$OLD_RULE" --format 'value(name)' 2>> "$LOG"); then
    if [ -z "$rule" ]; then log "$OLD_VM and $OLD_RULE are gone"; OLD_VM=""
    else gcloud compute firewall-rules delete "$OLD_RULE" --project "$PROJECT" --quiet >> "$LOG" 2>&1; fi
  fi
  running=0; pgrep -f '[r]un_warm_sweeps.sh' > /dev/null && running=1
  if [ $running = 1 ] && [ "$now" -ge "$STOP_AT" ]; then
    log "time limit passed, stopping the sweep"
    pkill -TERM -f '[r]un_warm_sweeps.sh'; pkill -f '[d]rive_(gke_resumable|profile).sh'
    running=0
  fi
  if [ $running = 1 ]; then
    say "sweep running"
  elif ! found=$(gcloud container clusters list --project "$PROJECT" --filter "name=$CLUSTER" --format 'value(location,status)' 2>> "$LOG"); then
    log "could not list clusters, trying again"
  elif [ -n "$found" ]; then
    log "cluster still there: $found; deleting"
    gcloud container clusters delete "$CLUSTER" --project "$PROJECT" --location "$(echo "$found" | head -1 | cut -f1)" --quiet >> "$LOG" 2>&1 \
      && log "delete finished" || log "delete refused or failed, trying again"
  elif ! tpus=$(gcloud compute instances list --project "$PROJECT" --filter 'machineType~ct6e' --format 'value(name,zone,status)' 2>> "$LOG"); then
    log "could not list machines, trying again"
  elif [ -n "$tpus" ]; then
    say "cluster gone, but TPU machines are listed: $tpus"
  else
    say "CLEAN: Google lists no cluster $CLUSTER and no ct6e machine"
    if [ "$now" -ge "$CLOSE_AT" ]; then
      gcloud compute firewall-rules delete "$RULE" --project "$PROJECT" --quiet >> "$LOG" 2>&1 && { log "firewall rule removed"; exit 0; }
      gcloud compute firewall-rules list --project "$PROJECT" --filter "name=$RULE" --format 'value(name)' 2>> "$LOG" | grep -q . || exit 0
    fi
  fi
  sleep "$EVERY"
done
