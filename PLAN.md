# Plan — from the 624 adapter to a published, benchmarked, demoable model

The tracked state of the ByteBanyan path for Anamika. Each phase is a gate: nothing downstream
starts until the one above it is verified.

## Where we are

The submission adapter is `checkpoint-624` inside `bytebanyan/anamika-0.6b`, a rank-64 LoRA on
`Qwen/Qwen3-0.6B` (revision `c1899de2`), BF16, 40.4M trainable parameters. `checkpoint-551` is the
earlier clinical-only adapter and is kept only for the ablation table.

The ONNX and GGUF artifacts currently under `kspviswaphd/` were built from `checkpoint-551`, so they
are the clinical-only model, not the submission. They are superseded. Nothing is copied from them.

## Phase 0 — repoint the source

- `export/merge_export.py`: `SUB = "checkpoint-624"`, `ADAPTER` resolves to
  `bytebanyan/anamika-0.6b` with subfolder `checkpoint-624`.
- Confirm the merged model reproduces the checkpoint-624 scores before any export is trusted.

Gate: merged fp16 model scores within noise of the LoRA-on-base result on the clinical split.

## Phase 1 — ONNX, max precision

Merge the adapter into the fp16 base, export `model_fp16.onnx` (~1.6 GB). Publish to
`bytebanyan/anamika-0.6b-onnx`.

Gate: the fp16 ONNX reproduces the merged-model leak rate on a sample of rows.

## Phase 2 — GGUF, max precision

Convert the same merged model with `convert_hf_to_gguf.py --outtype f16` (~1.2 GB). Publish to
`bytebanyan/anamika-0.6b-gguf`.

Gate: the f16 GGUF reproduces the merged-model leak rate.

## Phase 3 — quantize

- ONNX: q4f16 (the safe quantized build) and int8 (known hazard — dynamic activation quantization
  destroyed this graph once; try static quantization with a calibration set, report honestly if it
  cannot be made to work).
- GGUF: Q8_0, Q6_K, Q5_K_M, Q4_K_M.

Gate: each quantized build scores within an agreed tolerance of fp16, or is documented as failing.

## Phase 4 — benchmark

Every build — base Qwen3-0.6B, fp16, and each quantized variant — across both runtimes. Two held-out
sets: 2,503 clinical rows and the 300 frozen general-prose rows, three seeds. Metrics: leak rate,
fidelity to the target, latency, peak memory. Output: a table and a chart.

Gate: results reproducible from a clean checkout with `train/fetch_data.py --all`.

## Phase 5 — paper

The full arc: target-free pair construction, 26,142 rows, seven minutes on one H200, the
75.51% → 0.11% clinical result and 81.00% → 1.12% general-prose result, then the quantization study
on top. `paper/main.tex` is the base.

Open: arXiv under ByteBanyan, or PDF in the repo and on the site.

## Phase 6 — demo

Gradio Space under `bytebanyan`, quantized ONNX through onnxruntime. Ships only if Phase 3 and
Phase 4 show the quantized build holds.

## Open decisions

| Question | Status |
|---|---|
| Compute budget for the GPU jobs | open — needs a number or a policy |
| Paper destination (arXiv vs repo PDF) | open |
| Whether `anamika-0.6b-mixed` should exist in the org at all, or be dropped in favour of the `checkpoint-624` subfolder | open |
| Tolerance for calling a quantized build "holds" | open — propose, do not assume |
