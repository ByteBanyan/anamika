#!/bin/bash
# Merge, export and quantise the three browser builds. Runs on an HF Jobs CPU box.
#
#   ./export_onnx.sh            # print the job that would run
#   ./export_onnx.sh --run      # run it
#
# cpu-xl is 16 vCPU / 124 GB at $1.00/hr. The RAM is the reason this does not run on the
# VM: the fp32 export peaks near 7 GB and the VM has 3 GB free. Expect ~25 min, ~$0.40.
set -euo pipefail

REPO="kspviswaphd/anamika-0.6b-onnx"
HERE="$(cd "$(dirname "$0")" && pwd)"

INNER="
set -euo pipefail
# pip's resolver blew up on this set (ResolutionTooDeep: optimum[onnxruntime] pins an
# onnxruntime older than transformers 4.51 wants). uv resolves the same set in seconds.
pip install -q uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
# onnx_ir is required by ORT ≥1.22 MatMulNBitsQuantizer (import-time dep).
# optimum-onnx 0.1.x carries the native --dtype fp16 export; onnxconverter-common is
# no longer used (it rewrote Qwen3's rotary casts and produced an unloadable graph).
uv pip install --system -q 'transformers>=4.51' peft accelerate onnx onnxruntime onnx_ir 'optimum[onnxruntime]'
# Prefer the checkout-mounted exporter (fp16 external-data fix); fall back to the
# copy uploaded into the dataset under export/.
if [ -f /src/export/merge_export.py ]; then
  SRC=/src/export/merge_export.py
else
  SRC=/data/export/merge_export.py
fi
python \"\$SRC\" --out /tmp/out --merged /tmp/merged
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('$REPO', repo_type='model', private=True, exist_ok=True)
# Wipe stale onnx/* from the previous bad upload so a half-replaced repo cannot ship.
api.upload_folder(folder_path='/tmp/out', repo_id='$REPO', repo_type='model',
                  delete_patterns=['onnx/*.onnx*'],
                  commit_message='anamika-0.6b: fp16, int8 and int4 ONNX for transformers.js')
print('uploaded')
PY
"

if [ "${1:-}" != "--run" ]; then
  echo "would run on cpu-xl (~\$0.40):"
  echo "$INNER"
  exit 0
fi

hf jobs run \
  --flavor cpu-xl \
  --name anamika-onnx-export \
  --timeout 3h \
  --secrets HF_TOKEN \
  -v "hf://datasets/kspviswaphd/anamika-corpus:/data:ro" \
  -v "$HERE:/src/export:ro" \
  public.ecr.aws/docker/library/python:3.12-slim \
  -- bash -lc "$INNER"
