#!/bin/bash
# Build every shipped artifact for checkpoint-624 in one pass, and publish them.
#
#   ./build_all.sh          # print the job
#   ./build_all.sh --run    # run it on HF Jobs
#
# One merge, then both formats off the same fp16 model, so the ONNX and GGUF builds are
# provably the same weights. No evaluation happens here: quality is measured in a single
# GPU job with one harness, so every build is scored identically.
#
# The ONNX half calls merge_export.py's own main() rather than re-implementing it. That is
# deliberate: the first version of this script hand-rolled the export and silently skipped
# the chat_template embedding, which broke every transformers.js load with
# "tokenizer.chat_template is not set". The entry point already does the rehoming, the
# sizes.json, the ORT load check and the coherence gate; call it.
#
# Produces and publishes:
#   bytebanyan/anamika-0.6b-onnx   model_fp16.onnx (+ sidecar), model_q4f16.onnx
#   bytebanyan/anamika-0.6b-gguf   anamika-Q8_0.gguf, anamika-Q4_K_M.gguf
#
# The fp16 GGUF is an intermediate for llama-quantize and is not published. ONNX int8 is
# out of scope for this round (see PLAN.md), so --skip-int8.
#
# cpu-xl is 16 vCPU / 124 GB at $1.00/hr. Expect ~45 min.
set -euo pipefail

ONNX_REPO="bytebanyan/anamika-0.6b-onnx"
GGUF_REPO="bytebanyan/anamika-0.6b-gguf"
HERE="$(cd "$(dirname "$0")" && pwd)"

INNER="
set -euo pipefail
apt-get update -qq && apt-get install -y -qq git cmake build-essential curl >/dev/null

pip install -q uv
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --system -q 'transformers>=4.51' peft accelerate onnx onnxruntime onnx_ir \
  'optimum[onnxruntime]' gguf sentencepiece safetensors numpy huggingface_hub

echo '===== llama.cpp (for llama-quantize) ====='
cd /opt
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git llama
cd /opt/llama
cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target llama-quantize -j \$(nproc) 2>&1 | tail -2
ls -la build/bin/llama-quantize

echo '===== merge + ONNX fp16 + q4f16, with the coherence gate ====='
python /src/export/merge_export.py --out /tmp/onnx_out --merged /tmp/merged --skip-int8

echo '===== confirm the template survived into the shipped tokenizer config ====='
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path('/tmp/onnx_out/tokenizer_config.json').read_text())
assert cfg.get('chat_template'), 'chat_template missing from tokenizer_config.json'
print('chat_template embedded, %d chars' % len(cfg['chat_template']))
print('onnx_out:', sorted(p.name for p in Path('/tmp/onnx_out').rglob('*') if p.is_file()))
PY

echo '===== GGUF: f16 convert, then Q8_0 and Q4_K_M ====='
python /opt/llama/convert_hf_to_gguf.py /tmp/merged --outfile /tmp/anamika-f16.gguf --outtype f16 2>&1 | tail -4
/opt/llama/build/bin/llama-quantize /tmp/anamika-f16.gguf /tmp/anamika-Q8_0.gguf Q8_0 2>&1 | tail -2
/opt/llama/build/bin/llama-quantize /tmp/anamika-f16.gguf /tmp/anamika-Q4_K_M.gguf Q4_K_M 2>&1 | tail -2
ls -la /tmp/*.gguf

echo '===== publish ONNX ====='
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('$ONNX_REPO', repo_type='model', private=False, exist_ok=True)
api.upload_folder(folder_path='/tmp/onnx_out', repo_id='$ONNX_REPO', repo_type='model',
                  delete_patterns=['onnx/*.onnx*'],
                  commit_message='anamika-0.6b from checkpoint-624: fp16 and q4f16 ONNX, chat template embedded')
print('onnx uploaded')
PY

echo '===== publish GGUF ====='
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('$GGUF_REPO', repo_type='model', private=False, exist_ok=True)
for f in ('/tmp/anamika-Q8_0.gguf', '/tmp/anamika-Q4_K_M.gguf'):
    api.upload_file(path_or_fileobj=f, path_in_repo=f.split('/')[-1],
                    repo_id='$GGUF_REPO', repo_type='model',
                    commit_message='anamika-0.6b from checkpoint-624: GGUF Q8_0 and Q4_K_M')
print('gguf uploaded')
PY
echo '===== done ====='
"

if [ "${1:-}" != "--run" ]; then
  echo "would run on cpu-xl (~\$0.75, ~45 min):"
  echo "$INNER" | head -30
  exit 0
fi

hf jobs run \
  --flavor cpu-xl \
  --name anamika-build-624 \
  --timeout 3h \
  --secrets HF_TOKEN \
  -v "$HERE/..:/src:ro" \
  public.ecr.aws/docker/library/python:3.12-slim \
  -- bash -lc "$INNER"
