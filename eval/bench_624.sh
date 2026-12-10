#!/bin/bash
# Benchmark every shipped build of anamika-0.6b (checkpoint-624) on both held-out sets.
#
#   ./bench_624.sh          # print both job plans
#   ./bench_624.sh --run    # launch both jobs
#
# Five builds, two sets, one seed. Quality is what matters here; quantization damage is
# deterministic, so a second seed would only repeat the same numbers.
#
#   pt-fp16      merged PyTorch fp16        job A, h200        reference
#   gguf-q8_0    GGUF Q8_0                  job A, h200        near-lossless rung
#   gguf-q4_k_m  GGUF Q4_K_M                job A, h200        aggressive rung
#   onnx-fp16    ONNX fp16                  job B, a10g-small  isolates container damage
#   onnx-q4f16   ONNX q4f16                 job B, a10g-small  the browser build
#
# onnx-fp16 is in the matrix on purpose: without it, a drop on q4f16 could be blamed on
# 4-bit weights when it was really the ONNX export. Two builds, one variable.
#
# Predictions land in bytebanyan/anamika-corpus under eval/, one jsonl per build and set.
# Scoring happens locally afterwards, from those files.
set -euo pipefail

DATA_REPO="bytebanyan/anamika-corpus"
GGUF_REPO="bytebanyan/anamika-0.6b-gguf"
ONNX_REPO="bytebanyan/anamika-0.6b-onnx"
HERE="$(cd "$(dirname "$0")" && pwd)"
# Job A builds ggml-cuda from prebuilt binaries and needs nvcc-free runtime libs.
# Job B must be CUDA 12: onnxruntime-node only publishes a cuda12 provider build
# (package/script/install-metadata.js), so on a CUDA 13 image the EP registers and then
# falls back to CPU — measured 27.6 tok/s, which is exactly CPU speed.
CUDA_IMAGE="nvidia/cuda:13.0.1-cudnn-devel-ubuntu22.04"
ONNX_IMAGE="nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04"

# ---------------------------------------------------------------- job A: torch + gguf
build_a_inner() {
  cat <<EOF
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git cmake build-essential curl python3 python3-pip >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv || true

export LLAMA_SERVER=/opt/llama-bin/llama-server
pip install -q uv
uv pip install --system -q torch transformers peft accelerate huggingface_hub
uv pip install --system -q sentencepiece safetensors numpy

echo '===== llama.cpp: prebuilt CUDA binary ====='
# Upstream ships a CUDA 13.5 x64 tarball per release; building ggml-cuda from source
# costs ~20 minutes of nvcc for no benefit. The binary needs glibc <= 2.34 (checked)
# and libcudart/libcublas 13, which the devel image provides.
cd /opt
curl -sL -o llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13146/llama-b13146-bin-ubuntu-cuda-13.5-x64.tar.gz
tar xzf llama.tar.gz
mv llama-b13146 llama-bin
ls -la llama-bin/llama-server llama-bin/libggml-cuda.so

echo '===== fetch GGUF ====='
python3 - <<'PY'
from huggingface_hub import hf_hub_download
for f in ('anamika-Q8_0.gguf', 'anamika-Q4_K_M.gguf'):
    print('got', hf_hub_download('$GGUF_REPO', f, local_dir='/tmp'))
PY

for SET in heldout heldout_nonmedical; do
  echo "===== pt-fp16 on \$SET ====="
  DATA=/data/eval/\$SET.jsonl python3 /src/eval/run_predictions.py \\
    --out /tmp/pred_pt_fp16_\$SET.jsonl --batch 16 --seed 0

  echo "===== gguf-q8_0 on \$SET ====="
  DATA=/data/eval/\$SET.jsonl python3 /src/eval/eval_gguf.py \\
    /tmp/anamika-Q8_0.gguf /tmp/pred_gguf_q8_0_\$SET.jsonl 0 8

  echo "===== gguf-q4_k_m on \$SET ====="
  DATA=/data/eval/\$SET.jsonl python3 /src/eval/eval_gguf.py \\
    /tmp/anamika-Q4_K_M.gguf /tmp/pred_gguf_q4_k_m_\$SET.jsonl 0 8
done

echo '===== upload predictions ====='
python3 - <<'PY'
import glob, os
from huggingface_hub import HfApi
api = HfApi()
for f in sorted(glob.glob('/tmp/pred_*.jsonl')):
    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + os.path.basename(f),
                    repo_id='$DATA_REPO', repo_type='dataset',
                    commit_message='bench 624: ' + os.path.basename(f))
    print('uploaded', os.path.basename(f))
PY
echo '===== job A done ====='
EOF
}

# ------------------------------------------------------------------- job B: onnx only
build_b_inner() {
  cat <<EOF
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates python3 python3-pip >/dev/null
curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null
apt-get install -y -qq nodejs >/dev/null
node -v && npm -v
nvidia-smi --query-gpu=name,memory.total --format=csv || true

mkdir -p /work && cd /work
export ONNXRUNTIME_NODE_INSTALL=cuda12
npm install --silent @huggingface/transformers@4.3.2
ls -la node_modules/onnxruntime-node/bin/napi-v6/linux/x64/libonnxruntime_providers_cuda.so \\
  || { echo 'CUDA EP .so missing after npm install'; exit 1; }
cp /src/eval/predict_onnx.mjs /work/predict_onnx.mjs

export DEVICE=cuda
export MAX_NEW_TOKENS=200
export REQUIRE_CUDA=1

# The 300-row prose set runs first and doubles as the speed probe. If the CUDA EP is
# really executing, fp16 on an A10G lands well above 100 tok/s; CPU fallback lands near
# 27. A slow probe caps the clinical run at 800 rows instead of burning the timeout.
for DT in fp16 q4f16; do
  export DATA=/data/eval/heldout_nonmedical.jsonl
  echo "===== onnx-\$DT on heldout_nonmedical (probe) ====="
  node /work/predict_onnx.mjs $ONNX_REPO \$DT /work/pred_onnx_\${DT}_heldout_nonmedical.jsonl 0 8 \
    2>&1 | tee /tmp/probe_\$DT.log
  RATE=\$(grep -oE '[0-9]+\.[0-9]+ tok/s' /tmp/probe_\$DT.log | tail -1 | grep -oE '^[0-9.]+')
  echo "PROBE \$DT: \${RATE:-unknown} tok/s"
  LIMIT=0
  awk -v r="\${RATE:-0}" 'BEGIN{exit !(r<60)}' && LIMIT=800 && echo "PROBE SLOW: capping heldout at 800 rows"
  export DATA=/data/eval/heldout.jsonl
  echo "===== onnx-\$DT on heldout (limit=\$LIMIT) ====="
  node /work/predict_onnx.mjs $ONNX_REPO \$DT /work/pred_onnx_\${DT}_heldout.jsonl \$LIMIT 8
done

pip3 install -q huggingface_hub
python3 - <<'PY'
import glob, os
from huggingface_hub import HfApi
api = HfApi()
for f in sorted(glob.glob('/work/pred_onnx_*.jsonl')):
    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + os.path.basename(f),
                    repo_id='$DATA_REPO', repo_type='dataset',
                    commit_message='bench 624: ' + os.path.basename(f))
    print('uploaded', os.path.basename(f))
PY
echo '===== job B done ====='
EOF
}

A="$(build_a_inner)"
B="$(build_b_inner)"

if [ "${1:-}" != "--run" ]; then
  echo "job A: h200      torch fp16 + GGUF Q8_0 + Q4_K_M   ~\$2, ~40 min"
  echo "job B: a10g-small ONNX fp16 + q4f16               ~\$1, ~60 min"
  echo "--- job A inner (head) ---"
  echo "$A" | head -24
  echo "--- job B inner (head) ---"
  echo "$B" | head -20
  exit 0
fi

hf jobs run --detach --flavor h200 --name anamika-bench-a --timeout 6h \
  --secrets HF_TOKEN \
  -v "hf://datasets/$DATA_REPO:/data:ro" \
  -v "$HERE/..:/src:ro" \
  "$CUDA_IMAGE" -- bash -lc "$A"

hf jobs run --detach --flavor a10g-small --name anamika-bench-b --timeout 6h \
  --secrets HF_TOKEN \
  -v "hf://datasets/$DATA_REPO:/data:ro" \
  -v "$HERE/..:/src:ro" \
  "$ONNX_IMAGE" -- bash -lc "$B"
