# Plan — from the 624 adapter to a published, benchmarked, demoable model

Scope decided 2026-12-10: four builds only. ONNX q4f16 for the browser, GGUF Q8_0 and Q4_K_M for
the quality curve, measured against the PyTorch merged fp16 baseline. One seed. No training.

## Where each step runs, and why

| # | Step | Runs on | Why there | Cost |
|---|---|---|---|---|
| 0 | Repoint export at `checkpoint-624` | local VM | text edit | $0 |
| 1 | Merge LoRA into fp16 base | HF Job `cpu-xl` | pure tensor arithmetic, 0.6B params, no GPU needed | ~$0.40 |
| 2 | Export ONNX, quantize to q4f16 | HF Job `cpu-xl` | `torch.onnx.export` traces on CPU, `MatMul4BitsQuantizer` is CPU work | ~$0.40 |
| 3 | Convert merged model to GGUF f16 | HF Job `cpu-xl` | llama.cpp is CPU-native by design | ~$0.50 |
| 4 | Quantize GGUF to Q8_0 and Q4_K_M | same job as 3 | `llama-quantize` is a CPU pass over the f16 file | (included) |
| 5 | Publish the three artifacts | local VM | `hf upload`, xet dedupe, no compute | $0 |
| 6 | Quality: 4 builds x 2 held-out sets, 1 seed | HF Job `h200` | 5M output tokens; GPU turns 20 hours into 20 minutes | ~$2 |
| 6b | Latency: q4f16 ONNX and both GGUFs | HF Job `a10g-small` | server latency, batched | ~$1 |
| 7 | Tabulate and chart | local VM | pandas and a plotting script | $0 |
| 8 | Paper | local VM | writing, plus a LaTeX build | $0 |
| 9 | Gradio Space on q4f16 ONNX | HF Spaces CPU | the demo target is CPU inference, so measure it where it ships | free tier |

**Total: about $4.30.** Everything but the benchmark is a few cents.

## Builds produced

| Build | Published to | Role |
|---|---|---|
| merged fp16 PyTorch | not published | baseline, already has scores |
| ONNX q4f16 | `bytebanyan/anamika-0.6b-onnx` | browser runtime, load-bearing for the demo |
| GGUF f16 | not published | intermediate for `llama-quantize` |
| GGUF Q8_0 | `bytebanyan/anamika-0.6b-gguf` | near-lossless rung |
| GGUF Q4_K_M | `bytebanyan/anamika-0.6b-gguf` | aggressive rung, the interesting one |

## Gates

1. Merged fp16 reproduces the 624 LoRA scores within noise before any export is trusted.
2. ONNX q4f16 and both GGUF builds load and generate coherent text on a smoke prompt.
3. A build "holds" if clinical leak stays under 1% and prose under 3%, with token F1 within 0.02
   of fp16. Anything outside that is reported as damage, not hidden.
4. The demo ships only if q4f16 passes gate 3.

## Out of scope, deliberately

ONNX int8 (dynamic activation quantization already destroyed this graph once), GGUF Q6_K and
Q5_K_M (Q8_0 and Q4_K_M bracket the curve), and every multi-seed run (quantization damage is
deterministic, so seeds would only add cost).

## Still open

- Paper destination: arXiv under ByteBanyan, or PDF in the repo and on the site.
- Whether `anamika-0.6b-mixed` should exist in the org, or be dropped in favour of the
  `checkpoint-624` subfolder already in `bytebanyan/anamika-0.6b`.
