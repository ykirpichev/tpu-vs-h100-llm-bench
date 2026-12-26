#!/bin/bash
# One ring_front_center frame (middle of each log) from the first 64 Argoverse 2 sensor val logs,
# resized to 576x768. Public S3, no signup. Dataset license: CC BY-NC-SA 4.0.
set -euo pipefail
# Public S3 throttles bursts of listings ("SlowDown"); back off instead of failing.
export AWS_RETRY_MODE=${AWS_RETRY_MODE:-adaptive} AWS_MAX_ATTEMPTS=${AWS_MAX_ATTEMPTS:-15}
cd "$(dirname "$0")"
mkdir -p images img576
# awk picks the first 64 itself: "| head -64" closes the pipe early, and pipefail turns that into a silent exit.
aws s3 ls --no-sign-request s3://argoverse/datasets/av2/sensor/val/ | awk 'NR<=64{print $2}' > logs.txt
fetch_one() {
  set -euo pipefail
  local i=$1 l=${2%/} p f
  p="s3://argoverse/datasets/av2/sensor/val/$l/sensors/cameras/ring_front_center/"
  # Middle frame; no mapfile, so it also runs on macOS's bash 3.2.
  f=$(aws s3 ls --no-sign-request "$p" | awk '{print $4}' | grep '\.jpg$' | sort | awk '{a[NR]=$0} END{print a[int(NR/2)+1]}')
  aws s3 cp --no-sign-request --quiet "$p$f" "images/$(printf %03d "$i")_${l:0:8}_$f"
}
export -f fetch_one
awk '{print NR-1, $1}' logs.txt | xargs -P "${FETCH_JOBS:-8}" -n 2 bash -c 'fetch_one "$1" "$2"' _
python3 -c "
from PIL import Image;import glob,os
for f in sorted(glob.glob('images/*.jpg')):
    Image.open(f).convert('RGB').resize((576,768),Image.BICUBIC).save('img576/'+os.path.basename(f),quality=90)"
