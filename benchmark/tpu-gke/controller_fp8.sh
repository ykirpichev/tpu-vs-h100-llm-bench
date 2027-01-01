#!/bin/bash
# Startup script for the small VM bench-fp8, which runs SWEEP=fp8 inside Google Cloud without a laptop.
# On every boot it starts guard.sh, which deletes the cluster bench-fp8 whenever the sweep is not running, and retries
# until it is gone. After a restart the sweep does not run again, so the guard deletes the cluster at once.
#
#   gcloud compute instances create bench-fp8 --zone us-east1-c --machine-type e2-small --tags bench-fp8 \
#     --image-family debian-12 --image-project debian-cloud --boot-disk-size 30GB --scopes cloud-platform \
#     --max-run-duration 9h --instance-termination-action DELETE \
#     --metadata bench-key=<random string> --metadata-from-file startup-script=benchmark/tpu-gke/controller_fp8.sh
#
# Output is served on port 80 to requests that carry the header "x-bench-key: <random string>".
set -uo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive
START_AT="2027-01-01 05:10 UTC"   # the speculative decoding job has the Spot TPU until about 05:05
STOP_AT="2027-01-01 11:20 UTC"    # sweep and cluster end here whatever happens
CLOSE_AT="2027-01-01 12:10 UTC"   # firewall rule removed, before the VM deletes itself
mkdir -p /tmp/bench/out /root/work
exec >> /tmp/bench/out/controller.log 2>&1
set -x
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
PROJECT=$(md project/project-id); export PROJECT
FIRST=""; [ -e /root/work/started ] || FIRST=1
touch /root/work/started

cat > /root/work/serve.py <<'PY'
import hmac, http.server, io, os, subprocess, sys
KEY, ROOT = sys.argv[1], "/tmp/bench"
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if not KEY or not hmac.compare_digest(self.headers.get("x-bench-key", "").encode(), KEY.encode()):
            return self.send_error(403)
        if self.path == "/log":
            data = b"".join(open(p, "rb").read()[-30000:] for p in (ROOT + "/out/controller.log", ROOT + "/orchestrate.log") if os.path.exists(p))
        elif self.path == "/out.tgz":
            data = subprocess.run(["tar", "-C", ROOT, "-czf", "-", "out"], capture_output=True).stdout
        else:
            return self.send_error(404)
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("", 80), H).serve_forever()
PY
{ set +x; } 2>/dev/null
nohup python3 -I /root/work/serve.py "$(md instance/attributes/bench-key)" > /dev/null 2>&1 &
set -x

if [ -n "$FIRST" ]; then
  echo "deb [signed-by=/usr/share/keyrings/cloud.google.asc] https://packages.cloud.google.com/apt cloud-sdk main" > /etc/apt/sources.list.d/google-cloud-sdk.list
  curl -s https://packages.cloud.google.com/apt/doc/apt-key.gpg > /usr/share/keyrings/cloud.google.asc
  for _ in 1 2 3 4 5; do
    apt-get update && apt-get install -y git procps python3-venv google-cloud-cli google-cloud-cli-gke-gcloud-auth-plugin kubectl && break
    sleep 15
  done
  for _ in 1 2 3 4 5; do
    git clone -b claude/project-thread-16o8yl https://github.com/ykirpichev/tpu-vs-h100-llm-bench /root/work/repo && break
    sleep 15
  done
fi
systemd-run --unit bench-guard -p Restart=on-failure -p RestartSec=30 -E HOME=/root -E "PROJECT=$PROJECT" \
  -E "STOP_AT=$STOP_AT" -E "CLOSE_AT=$CLOSE_AT" -E CLUSTER=bench-fp8 -E RULE=bench-fp8-http \
  -E OLD_VM=bench-controller -E OLD_RULE=bench-controller-http bash /root/work/repo/benchmark/tpu-gke/guard.sh
sleep 10
# No guard, no TPU.
systemctl is-active bench-guard || { echo CONTROLLER_FAILED; exit 1; }
[ -n "$FIRST" ] || exit 0

python3 -m venv /root/work/venv && /root/work/venv/bin/pip install -q awscli pillow || { echo CONTROLLER_FAILED; exit 1; }
export PATH=/root/work/venv/bin:$PATH
bash /root/work/repo/benchmark/stage.sh || { echo CONTROLLER_FAILED; exit 1; }
echo CONTROLLER_READY
{ set +x; } 2>/dev/null
# Wait for the start time, and until the other job's cluster and TPU are gone. Give up at 07:10.
while :; do
  now=$(date +%s)
  [ "$now" -gt "$(date -d "2027-01-01 07:10 UTC" +%s)" ] && { echo "CONTROLLER_FAILED: the other TPU job is still there"; exit 1; }
  if [ "$now" -ge "$(date -d "$START_AT" +%s)" ] \
     && c=$(gcloud container clusters list --project "$PROJECT" --filter name=cosmos-spot --format 'value(name)') && [ -z "$c" ] \
     && t=$(gcloud compute instances list --project "$PROJECT" --filter 'machineType~ct6e' --format 'value(name)') && [ -z "$t" ]; then break; fi
  sleep 60
done
set -x
# 3 h 10 min of TPU time is about $8.00 at $2.53/h, which leaves room in the $9 limit for the cluster and its deletion.
CLUSTER=bench-fp8 SWEEP=fp8 TPU_BUDGET_S=11400 STOCK_WAIT_S=7200 POOL_TIMEOUT_S=2400 ZONES="us-east1-d us-central1-b us-south1-a" \
  bash /root/work/repo/benchmark/tpu-gke/run_warm_sweeps.sh
echo CONTROLLER_DONE
