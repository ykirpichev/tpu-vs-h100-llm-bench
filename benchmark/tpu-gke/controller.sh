#!/bin/bash
# Startup script for a small VM that runs run_warm_sweeps.sh inside Google Cloud, so no laptop has to stay online.
# run_warm_sweeps.sh deletes the TPU cluster itself. If the VM restarts, this script only deletes the cluster.
#
#   gcloud compute instances create bench-controller --zone us-east1-c --machine-type e2-small \
#     --image-family debian-12 --image-project debian-cloud --boot-disk-size 30GB --scopes cloud-platform \
#     --max-run-duration 8h --instance-termination-action DELETE \
#     --metadata bench-key=<random string> --metadata-from-file startup-script=benchmark/tpu-gke/controller.sh
#
# Output is served on port 80 to requests that carry the header "x-bench-key: <random string>".
set -uo pipefail
export HOME=/root DEBIAN_FRONTEND=noninteractive
BRANCH=claude/project-thread-4ur26y
mkdir -p /tmp/bench/out /root/work
exec >> /tmp/bench/out/controller.log 2>&1
set -x
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
PROJECT=$(md project/project-id); export PROJECT
echo "deb [signed-by=/usr/share/keyrings/cloud.google.asc] https://packages.cloud.google.com/apt cloud-sdk main" > /etc/apt/sources.list.d/google-cloud-sdk.list
curl -s https://packages.cloud.google.com/apt/doc/apt-key.gpg > /usr/share/keyrings/cloud.google.asc
for _ in 1 2 3 4 5; do
  apt-get update && apt-get install -y git python3-venv google-cloud-cli google-cloud-cli-gke-gcloud-auth-plugin kubectl && break
  sleep 15
done

if [ -e /root/work/started ]; then  # restarted mid-run: nothing drives the TPU any more, so stop paying for it
  gcloud container clusters list --project "$PROJECT" --filter name=cosmos-spot --format 'value(name,location)' |
    while read -r n l; do gcloud container clusters delete "$n" --project "$PROJECT" --location "$l" --quiet; done
else
  touch /root/work/started
  FIRST=1
fi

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
[ -n "${FIRST:-}" ] || exit 0

python3 -m venv /root/work/venv && /root/work/venv/bin/pip install -q awscli pillow || { echo CONTROLLER_FAILED; exit 1; }
export PATH=/root/work/venv/bin:$PATH
git clone -b "$BRANCH" https://github.com/ykirpichev/tpu-vs-h100-llm-bench /root/work/repo || { echo CONTROLLER_FAILED; exit 1; }
bash /root/work/repo/benchmark/stage.sh || { echo CONTROLLER_FAILED; exit 1; }
# us-east5 and the other regions cost more than twice as much on Spot (Dec 31, 2026).
SWEEP=spec TPU_BUDGET_S=15300 STOCK_WAIT_S=10800 POOL_TIMEOUT_S=2400 ZONES="us-east1-d us-central1-b us-south1-a" \
  bash /root/work/repo/benchmark/tpu-gke/run_warm_sweeps.sh
echo CONTROLLER_DONE
