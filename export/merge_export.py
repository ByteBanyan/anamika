"""Merge the LoRA adapter, export ONNX, and ship three precisions.

    python merge_export.py --out /tmp/out --merged /tmp/merged

Produces a repo-shaped directory:

    <out>/config.json, tokenizer*, chat_template.jinja     read from the repo root
    <out>/onnx/model_fp16.onnx     ~1.2 GB   the reference, no quantisation
    <out>/onnx/model_quantized.onnx ~620 MB  int8 weights, fp32 activations, WASM default
    <out>/onnx/model_q4f16.onnx     ~570 MB  int4 weights block 32, fp16 activations, WebGPU

The names are not arbitrary. transformers.js resolves a dtype to a filename suffix
(DEFAULT_DTYPE_SUFFIX_MAPPING in src/utils/dtypes.js): fp16 -> _fp16, q8 -> _quantized,
q4f16 -> _q4f16. Get one wrong and the loader silently misses the file and falls back.
Config and tokenizer live at the repo root, weights under onnx/, which is the layout every
onnx-community repo uses.

Two rules learned the hard way on Qwen3:

1. fp16 comes from a NATIVE fp16 export (`--dtype fp16`), never from converting an fp32
   graph. onnxconverter_common rewrites every float tensor and Cast to fp16, including the
   explicit float32 casts Qwen3's rotary embedding relies on, and ORT then refuses the graph:
   "Mul bound to different types (tensor(float) and tensor(float16)) in node
   (/model/rotary_emb/Mul_2)". Torch's own exporter gets the boundary casts right.

2. q4f16 is MatMulNBits applied to the fp16 graph, so activations stay fp16 and no
   conversion runs afterwards. Quantising the fp32 graph and converting the result hits
   the same rotary problem.
"""

import argparse
import json
import shutil
from pathlib import Path

BASE = "Qwen/Qwen3-0.6B"
ADAPTER = "bytebanyan/anamika-0.6b"
SUB = "checkpoint-624"

COPY = ("config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
        "merges.txt", "chat_template.jinja")


def merge(merged: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16)
    model = PeftModel.from_pretrained(model, ADAPTER, subfolder=SUB)
    model = model.merge_and_unload()
    # PEFT's merge_and_unload upcasts the merged result to fp32. Left alone, both the
    # "fp16" and "fp32" exports come out at 3.01 GB and --dtype fp16 changes nothing.
    # Cast back explicitly and verify before saving.
    model = model.half()
    weight = next(model.parameters())
    print(f"merged dtype: {weight.dtype}", flush=True)
    if weight.dtype != torch.float16:
        raise RuntimeError(f"merged checkpoint is {weight.dtype}, expected float16")
    model.save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(merged)

    # transformers ≥4.56 writes "dtype" into config.json and drops "torch_dtype". optimum's
    # loader still reads the old key, misses it, and quietly loads the model in fp32 — which
    # is why --dtype fp16 produced a 3.01 GB graph with FLOAT weights. Carry both keys.
    cfg_path = merged / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["dtype"] = "float16"
    cfg["torch_dtype"] = "float16"
    # transformers.js builds the KV cache from config["transformers.js_config"]["kv_cache_dtype"]
    # and defaults to float32 when it is absent. Against an fp16 graph that feed is rejected:
    # "Unexpected input data type. Actual: (tensor(float)), expected: (tensor(float16))".
    # The key must be nested — a top-level kv_cache_dtype is ignored.
    tjs = cfg.setdefault("transformers.js_config", {})
    tjs["kv_cache_dtype"] = "float16"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"merged -> {merged} (config dtype {cfg['dtype']}/{cfg['torch_dtype']}, kv cache {tjs['kv_cache_dtype']})", flush=True)

    embed_chat_template(merged)


def embed_chat_template(merged: Path) -> None:
    """Fold chat_template.jinja back into tokenizer_config.json.

    transformers >=4.44 writes the chat template to a sibling chat_template.jinja and keeps
    tokenizer_config.json free of it. transformers.js does not look at the sibling file: it
    reads tokenizer.chat_template from tokenizer_config.json, so without this every ONNX
    eval dies on apply_chat_template(). llama.cpp reads the same key, so fixing it here
    fixes both formats at once.
    """
    tok_cfg = merged / "tokenizer_config.json"
    jinja = merged / "chat_template.jinja"
    if not (tok_cfg.exists() and jinja.exists()):
        return
    cfg = json.loads(tok_cfg.read_text())
    if cfg.get("chat_template"):
        return
    cfg["chat_template"] = jinja.read_text()
    tok_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print("embedded chat_template into tokenizer_config.json", flush=True)


def largest_weight_dtype(path: Path) -> str:
    """ONNX dtype of the biggest initializer, read from the proto (no tensor data)."""
    import math

    import onnx

    m = onnx.load(str(path), load_external_data=False)
    def elems(t):
        return math.prod(t.dims) if t.dims else 0
    big = max(m.graph.initializer, key=elems)
    return onnx.TensorProto.DataType.Name(big.data_type)


def weight_dtype_histogram(path: Path) -> dict:
    """Total bytes per initializer dtype, read from the proto (no tensor data)."""
    import collections
    import math

    import onnx

    m = onnx.load(str(path), load_external_data=False)
    width = {1: 4, 2: 1, 3: 1, 10: 2, 11: 8, 12: 4, 13: 8}
    hist = collections.Counter()
    for t in m.graph.initializer:
        n = math.prod(t.dims) if t.dims else 0
        hist[onnx.TensorProto.DataType.Name(t.data_type)] += n * width.get(t.data_type, 4)
    return {k: round(v / 1e6, 1) for k, v in hist.most_common()}


def probe_load(merged: Path) -> None:
    """What dtype transformers actually gives us per kwarg. Cheap, decisive."""
    import torch
    from transformers import AutoModelForCausalLM

    for label, kw in (("torch_dtype", {"torch_dtype": torch.float16}),
                      ("dtype", {"dtype": torch.float16}),
                      ("none", {})):
        try:
            m = AutoModelForCausalLM.from_pretrained(merged, **kw)
            print(f"probe {label}: {next(m.parameters()).dtype}", flush=True)
            del m
        except Exception as e:  # noqa: BLE001 - diagnostic only
            print(f"probe {label}: failed {type(e).__name__}: {e}", flush=True)


def rehome_external_data(src: Path, dst: Path, data_name: str) -> None:
    """Copy a graph and its sidecar, renaming the reference to data_name.

    optimum writes model.onnx + model.onnx_data and stores that filename inside the
    protobuf. Renaming the .onnx alone leaves ORT looking for model.onnx_data next to a
    file called model_fp16.onnx: "External data path does not exist". The location has to
    be rewritten, which is what transformers.js expects (model_fp16.onnx +
    model_fp16.onnx_data).
    """
    import onnx

    model = onnx.load(str(src), load_external_data=True)
    save_onnx(model, dst, data_name=data_name)


def export_onnx(merged: Path, dest: Path, dtype: str) -> Path:
    """Export one precision straight from torch. Returns the graph path.

    Call main_export(..., dtype=) directly. `python -m optimum.exporters.onnx` parses
    --dtype but never forwards it to main_export (optimum-onnx __main__.py), so the flag
    is a no-op and the graph always lands as FLOAT — that is how a "fp16" export became
    3.01 GB. optimum-cli does pass dtype; the Python API is the same path without the CLI.

    no_post_process: the fp32 graph is 2.4 GB, over protobuf's 2 GB limit, and
    optimum's post-processing step fails to serialise it (EncodeError). The unoptimised
    graph is what we want anyway: quantisation rewrites the weights and ORT optimises at
    load time on the device that runs it. fp16 lands near 1.2 GB and saves inline.
    """
    from optimum.exporters.onnx import main_export

    dest.mkdir(parents=True, exist_ok=True)
    print(f"$ main_export({merged}, dtype={dtype}, opset=18, no_post_process)", flush=True)
    main_export(
        model_name_or_path=str(merged),
        output=str(dest),
        task="text-generation-with-past",
        opset=18,
        dtype=dtype,
        no_post_process=True,
    )
    main = dest / "model.onnx"
    if not main.exists():
        cands = sorted(dest.glob("*.onnx"))
        if not cands:
            raise RuntimeError(f"no .onnx produced in {dest}")
        main = cands[0]
    size = main.stat().st_size
    for side in dest.glob("*.onnx_data"):
        size += side.stat().st_size
    wdtype = largest_weight_dtype(main)
    print(f"{dtype} -> {main} ({size / 1e9:.2f} GB, weights {wdtype})", flush=True)
    print(f"  dtype bytes: {weight_dtype_histogram(main)}", flush=True)
    for f in sorted(dest.iterdir()):
        print(f"  {f.name} {f.stat().st_size / 1e6:.1f} MB", flush=True)
    # A dtype that silently fails to apply is the bug that produced a 3.01 GB "fp16"
    # graph twice. Refuse to continue rather than quantise the wrong precision.
    expect = {"fp16": "FLOAT16", "fp32": "FLOAT"}[dtype]
    if wdtype != expect:
        raise RuntimeError(f"{dtype} export produced {wdtype} weights, expected {expect}")
    return main


def save_onnx(model, dst: Path, data_name: str | None = None) -> None:
    """Save an ONNX model, spilling tensors to a sidecar when over protobuf's 2 GB."""
    import onnx

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        raw = model.SerializeToString()
    except Exception:
        raw = None
    if raw is not None and len(raw) < 1_800_000_000:
        onnx.save(model, str(dst))
        return
    name = data_name or (dst.name + "_data")
    onnx.save(
        model,
        str(dst),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=name,
        size_threshold=1024,
    )


def quantize_q8(src: Path, dst: Path) -> None:
    """fp16 graph -> MatMulNBits int8 (block 32), activations left as fp16.

    NOT onnxruntime's quantize_dynamic. That path quantises activations as well as
    weights, and on Qwen3-0.6B it destroys the model: the graph loads, produces finite
    logits, and emits one token forever ("人人人…"). Measured on 2026-12-08, four
    strategies, judged by the top-5 next tokens:

      dynamic QInt8 per-channel        ['企业','诱','理','星','split']   max logit 12.4  broken
      dynamic QInt8, lm_head excluded  identical to the above                            broken
      dynamic QUInt8 per-tensor        ['ог','닝', ...]                                  broken
      MatMulNBits 8-bit (this)         [' thinking','</think>','<|im_start|>', ...]   max 36.8  good

    Excluding the lm_head changed nothing, so the damage is inside the transformer blocks:
    per-tensor activation scales cannot absorb Qwen3's outlier channels. Weight-only
    quantisation sidesteps it, and it is the same code path q4f16 already uses, so both
    quantised builds now share one mechanism.

    Applying it to the fp16 graph rather than fp32 also keeps the embedding table in fp16
    (311 MB instead of 622 MB), which is why this lands at ~950 MB rather than ~1295 MB.
    """
    _matmul_nbits(src, dst, bits=8, data_name="model_quantized.onnx_data")
    size = dst.stat().st_size
    side = dst.with_name("model_quantized.onnx_data")
    if side.exists():
        size += side.stat().st_size
    print(f"q8 -> {dst} ({size / 1e6:.0f} MB)", flush=True)


def _matmul_nbits(src: Path, dst: Path, bits: int, data_name: str) -> None:
    """fp16 graph -> MatMulNBits weight-only quantisation, activations untouched."""
    import onnx

    # ORT ≥1.22 renamed MatMul4BitsQuantizer → MatMulNBitsQuantizer.
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            MatMulNBitsQuantizer as _MatMulNBits,
        )
    except ImportError:  # pragma: no cover - older ORT
        from onnxruntime.quantization.matmul_4bits_quantizer import (
            MatMul4BitsQuantizer as _MatMulNBits,
        )

    model = onnx.load(str(src), load_external_data=True)
    try:
        quantizer = _MatMulNBits(
            model=model, block_size=32, is_symmetric=True, accuracy_level=None, bits=bits,
        )
    except TypeError:  # older signature has no bits kwarg (4-bit only)
        if bits != 4:
            raise
        quantizer = _MatMulNBits(
            model=model, block_size=32, is_symmetric=True, accuracy_level=None,
        )
    quantizer.process()
    save_onnx(quantizer.model.model, dst, data_name=data_name)


def to_q4f16(src: Path, dst: Path) -> None:
    """fp16 graph -> MatMulNBits int4 (block 32), activations left as fp16.

    Matches transformers.js scripts/quantize.py for mode q4f16. Takes the fp16 graph so
    no float16 conversion runs after quantisation (see the module docstring).
    """
    _matmul_nbits(src, dst, bits=4, data_name="model_q4f16.onnx_data")
    size = dst.stat().st_size
    side = dst.with_name("model_q4f16.onnx_data")
    if side.exists():
        size += side.stat().st_size
    print(f"q4f16 -> {dst} ({size / 1e6:.0f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--merged", default="/tmp/merged")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--skip-int8", action="store_true",
                    help="do not build model_quantized.onnx (the int8 graph)")
    ap.add_argument("--also-fp32", action="store_true",
                    help="also export the fp32 graph (only needed for quantisation "
                         "experiments; the shipped builds all start from fp16)")
    args = ap.parse_args()

    merged, out = Path(args.merged), Path(args.out)
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_merge:
        merge(merged)

    import transformers
    print(f"versions: transformers {transformers.__version__}", flush=True)
    try:
        import optimum
        print(f"versions: optimum {optimum.__version__}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"versions: optimum unknown ({e})", flush=True)
    probe_load(merged)

    # Keep intermediates outside <out>: upload_folder ships the whole out tree, and the
    # Hub repo must not carry the fp32 graph or optimum's scratch model.onnx.
    work = Path(args.merged).parent
    fp16_src = export_onnx(merged, work / "fp16_export", "fp16")
    # The fp32 graph was only needed by the old dynamic-int8 path. Both quantised builds
    # now start from fp16, so exporting fp32 would burn ~10 min and ~$0.20 for nothing.
    # Keep it behind a flag for future experiments.
    if args.also_fp32:
        export_onnx(merged, work / "fp32_export", "fp32")

    # Rename the graph and its sidecar together, rewriting the internal reference.
    rehome_external_data(fp16_src, onnx_dir / "model_fp16.onnx", "model_fp16.onnx_data")
    side = (work / "fp16_export" / "model.onnx_data")
    if not (onnx_dir / "model_fp16.onnx_data").exists() and side.exists() and side.stat().st_size > 1e6:
        raise RuntimeError("fp16 sidecar was not rehomed")

    # q8 and q4f16 both quantise the fp16 graph: weight-only MatMulNBits, activations
    # untouched. See quantize_q8 for why dynamic int8 is not used.
    if not args.skip_int8:
        quantize_q8(fp16_src, onnx_dir / "model_quantized.onnx")
    to_q4f16(fp16_src, onnx_dir / "model_q4f16.onnx")

    # Root-level files: the loader reads config and tokenizer from the repo root and only
    # the graphs from onnx/.
    for f in COPY:
        if (merged / f).exists():
            shutil.copy(merged / f, out / f)

    # transformers.js reads tokenizer.chat_template from tokenizer_config.json;
    # a sibling chat_template.jinja alone is not enough.
    tok_cfg = out / "tokenizer_config.json"
    jinja = out / "chat_template.jinja"
    if tok_cfg.exists() and jinja.exists():
        cfg = json.loads(tok_cfg.read_text())
        if not cfg.get("chat_template"):
            cfg["chat_template"] = jinja.read_text()
            tok_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
            print("embedded chat_template into tokenizer_config.json", flush=True)

    # Include .onnx_data sidecars so the card can quote the real fp16 footprint.
    # Skip scratch files the q4 path may leave behind.
    sizes = {
        p.name: round(p.stat().st_size / 1e6, 1)
        for p in sorted(onnx_dir.iterdir())
        if (p.suffix == ".onnx" or p.name.endswith(".onnx_data"))
        and not p.name.startswith("_tmp")
    }
    (out / "sizes.json").write_text(json.dumps(sizes, indent=1))
    print(json.dumps(sizes, indent=1))

    # Fail the job before upload if ORT cannot load a graph (mixed-type Add etc.).
    import onnxruntime as ort
    check = ["model_fp16.onnx", "model_q4f16.onnx"]
    if not args.skip_int8:
        check.insert(1, "model_quantized.onnx")
    for name in check:
        path = onnx_dir / name
        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        print(f"ort-load ok {name}", flush=True)

    # One generation per dtype through ORT, so a graph that loads but computes wrong
    # nonsense fails here rather than in the browser.
    #
    # This gate exists because the previous version only checked np.isfinite(logits) and a
    # degenerate int8 graph sailed through to the Hub, where it emitted one token forever.
    # "Finite" is not "coherent". Greedy-decode 12 tokens per graph and require the
    # quantised builds to reproduce fp16's output. Any real quantisation damage shows up
    # as divergent text; a repeated glyph shows up immediately.
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(merged)
    enc = tok("Rewrite this so the city is redacted: I live in Toronto.",
              return_tensors="np")
    input_ids = enc["input_ids"].astype(np.int64)
    attention_mask = enc["attention_mask"].astype(np.int64)

    def greedy(name: str, feed_dtype, n_new: int = 12) -> str:
        sess = ort.InferenceSession(str(onnx_dir / name), providers=["CPUExecutionProvider"])
        specs = {i.name: i for i in sess.get_inputs()}
        ids = input_ids[0].tolist()
        produced = []
        for _ in range(n_new):
            arr = np.array([ids], dtype=np.int64)
            feeds = {"input_ids": arr, "attention_mask": np.ones_like(arr)}
            for iname, inp in specs.items():
                if iname in feeds:
                    continue
                if iname == "position_ids":
                    feeds[iname] = np.arange(len(ids), dtype=np.int64)[None, :]
                    continue
                shape = []
                for i, d in enumerate(inp.shape):
                    if i == 0:
                        shape.append(1)
                    elif i == 2:
                        shape.append(0)
                    else:
                        shape.append(d if isinstance(d, int) else 1)
                feeds[iname] = np.zeros(shape, dtype=feed_dtype)
            logits = sess.run(None, feeds)[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt in (151645, 151643):
                break
            ids.append(nxt)
            produced.append(nxt)
        text = tok.decode(produced, skip_special_tokens=True)
        print(f"smoke {name}: {text[:120]!r}", flush=True)
        return text

    ref = greedy("model_fp16.onnx", np.float16)
    gates = [("model_q4f16.onnx", np.float16, False)]
    if not args.skip_int8:
        gates.insert(0, ("model_quantized.onnx", np.float16, True))
    for name, feed_dtype, strict in gates:
        got = greedy(name, feed_dtype)
        if strict and got != ref:
            raise RuntimeError(
                f"{name} diverged from fp16: {got[:80]!r} != {ref[:80]!r}. "
                "A quantised graph that cannot reproduce the reference has been damaged; "
                "do not upload it."
            )
        if not strict and got != ref:
            print(f"note: {name} differs from fp16 (expected for int4): {got[:60]!r}",
                  flush=True)


if __name__ == "__main__":
    main()
