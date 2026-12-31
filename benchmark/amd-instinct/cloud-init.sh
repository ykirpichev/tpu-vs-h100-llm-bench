#!/bin/bash
# User-data for the AMD GPU VM: starts run_amd.sh at first boot and serves its output on port 80,
# so the run needs no SSH. Only benchmark output is served; nothing here is secret.
# The VM bills until it is DESTROYED. Destroy it from outside once DONE or FAILED appears.
set -uo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive WORK=/mnt/bench
BRANCH=claude/project-thread-4ur26y
mkdir -p "$WORK/results" "$WORK/public"
exec > "$WORK/results/boot.log" 2>&1
set -x
ln -sfn "$WORK/results" "$WORK/public/results"
ln -sfn "$WORK/results.tgz" "$WORK/public/results.tgz"
nohup python3 -m http.server 80 --directory "$WORK/public" > /dev/null 2>&1 &
command -v ufw > /dev/null && ufw allow 80/tcp
fail() { echo "boot: $*"; touch "$WORK/results/FAILED"; exit 1; }
for _ in 1 2 3 4 5; do
  apt-get -o DPkg::Lock::Timeout=300 update && apt-get -o DPkg::Lock::Timeout=300 install -y git python3-venv && break
  sleep 15
done
command -v docker > /dev/null || curl -fsSL https://get.docker.com | sh || fail "docker install"
ls -l /dev/kfd /dev/dri || fail "no AMD GPU device"
git clone -b "$BRANCH" https://github.com/ykirpichev/tpu-vs-h100-llm-bench "$WORK/repo" || fail "clone"
# RUNS_FILE is empty for the default runs; set it to a file in this directory for another list.
RUNS_FILE=spec-runs.txt
[ -n "$RUNS_FILE" ] && export RUNS_PATH="benchmark/amd-instinct/$RUNS_FILE"
bash "$WORK/repo/benchmark/amd-instinct/run_amd.sh"
