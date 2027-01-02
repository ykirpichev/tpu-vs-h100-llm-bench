#!/bin/bash
# Startup script for the small VM bench-prof, which runs SWEEP=profile inside Google Cloud without a laptop.
# On every boot it starts guard.sh, which deletes the cluster bench-prof whenever the sweep is not running, and retries
# until it is gone. After a restart the sweep does not run again, so the guard deletes the cluster at once.
#
#   gcloud compute instances create bench-prof --zone us-east1-c --machine-type e2-small --tags bench-prof \
#     --image-family debian-12 --image-project debian-cloud --boot-disk-size 30GB --scopes cloud-platform \
#     --max-run-duration 14h --instance-termination-action DELETE \
#     --metadata bench-key=<random string> --metadata-from-file startup-script=benchmark/tpu-gke/controller_profile.sh
#
# Output is served on port 80 to requests that carry the header "x-bench-key: <random string>".
set -uo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive
mkdir -p /tmp/bench/out /root/work
[ -s /root/work/boot ] || date +%s > /root/work/boot   # first boot; the limits below survive a restart
T0=$(cat /root/work/boot)
GIVE_UP=$((T0 + 7200))          # stop waiting for another TPU job in this project
STOP_AT="@$((T0 + 43200))"      # 12 h: sweep and cluster end here whatever happens
CLOSE_AT="@$((T0 + 46800))"     # 13 h: firewall rule removed, before the VM deletes itself
exec >> /tmp/bench/out/controller.log 2>&1
set -x
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
PROJECT=$(md project/project-id); export PROJECT
FIRST=""; [ -e /root/work/started ] || FIRST=1
touch /root/work/started

cat > /root/work/serve.py <<'PY'
# Key-protected, read-only: /log, /list (names, sizes), /f/<label>/<file> from the out folder.
import hmac, http.server, json, os, shutil, sys
KEY, ROOT = sys.argv[1], "/tmp/bench"
OUT = os.path.realpath(ROOT + "/out")
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if not KEY or not hmac.compare_digest(self.headers.get("x-bench-key", "").encode(), KEY.encode()):
            return self.send_error(403)
        if self.path == "/log":
            return self.data(b"".join(open(p, "rb").read()[-30000:] for p in (ROOT + "/out/controller.log", ROOT + "/out/guard.log", ROOT + "/orchestrate.log") if os.path.exists(p)))
        if self.path == "/list":
            return self.data(json.dumps({os.path.relpath(os.path.join(d, f), OUT): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs}).encode())
        p = os.path.realpath(os.path.join(OUT, self.path[3:])) if self.path.startswith("/f/") else ""
        if not p.startswith(OUT + "/") or not os.path.isfile(p):
            return self.send_error(404)
        with open(p, "rb") as f:
            self.send_response(200); self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size)); self.end_headers()
            shutil.copyfileobj(f, self.wfile, 1 << 20)
    def data(self, b):
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("", int(os.environ.get("PORT", 80))), H).serve_forever()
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
    git clone -b claude/project-thread-0mc7bm https://github.com/ykirpichev/tpu-vs-h100-llm-bench /root/work/repo && break
    sleep 15
  done
fi
systemd-run --unit bench-guard -p Restart=on-failure -p RestartSec=30 -E HOME=/root -E "PROJECT=$PROJECT" \
  -E "STOP_AT=$STOP_AT" -E "CLOSE_AT=$CLOSE_AT" -E CLUSTER=bench-prof -E RULE=bench-prof-http \
  bash /root/work/repo/benchmark/tpu-gke/guard.sh
sleep 10
# No guard, no TPU.
systemctl is-active bench-guard || { echo CONTROLLER_FAILED; exit 1; }
[ -n "$FIRST" ] || exit 0

python3 -m venv /root/work/venv && /root/work/venv/bin/pip install -q awscli pillow || { echo CONTROLLER_FAILED; exit 1; }
export PATH=/root/work/venv/bin:$PATH
bash /root/work/repo/benchmark/stage.sh || { echo CONTROLLER_FAILED; exit 1; }
echo CONTROLLER_READY
{ set +x; } 2>/dev/null
# Wait until no other job's cluster or TPU is left.
while :; do
  now=$(date +%s)
  [ "$now" -gt "$GIVE_UP" ] && { echo "CONTROLLER_FAILED: the other TPU job is still there"; exit 1; }
  if c=$(gcloud container clusters list --project "$PROJECT" --filter 'name:(cosmos-spot bench-fp8)' --format 'value(name)') && [ -z "$c" ] \
     && t=$(gcloud compute instances list --project "$PROJECT" --filter 'machineType~ct6e' --format 'value(name)') && [ -z "$t" ]; then break; fi
  sleep 60
done
set -x
# 2 h 15 min of TPU time is about $5.70 at $2.53/h. The rest of the $7 limit covers up to 8 h of looking for a Spot TPU
# with a small cluster (about $0.15/h). ct6e-standard-4t does not exist in us-south1, and us-east5 costs 2.6 times as much.
CLUSTER=bench-prof SWEEP=profile TPU_BUDGET_S=8100 STOCK_WAIT_S=28800 POOL_TIMEOUT_S=2400 ZONES="us-east1-d us-central1-b" \
  bash /root/work/repo/benchmark/tpu-gke/run_warm_sweeps.sh
echo CONTROLLER_DONE
