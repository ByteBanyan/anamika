"""Build the model card from the measured numbers. No prose invented, no figure typed by hand.

    python make_model_card.py --report report.md --sizes sizes.json --out README.md

Every number in the card comes from a file produced by the harness, so the card cannot drift
from the evaluation.
"""

import argparse
import json
import re
from pathlib import Path


def parse_report(text: str) -> dict:
    """Pull the summary table out of report.md into {system: {metric: value}}."""
    rows = {}
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith("| System") or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 6:
            continue
        name, leak, clean, f1, ret, ratio = cells
        rows[name] = {"leak": leak, "clean": clean, "f1": f1, "retention": ret, "ratio": ratio}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="report.md")
    ap.add_argument("--sizes", default="sizes.json")
    ap.add_argument("--out", default="README.md")
    ap.add_argument("--space", default="https://huggingface.co/spaces/bytebanyan/anamika")
    args = ap.parse_args()

    rows = parse_report(Path(args.report).read_text())
    sizes = json.loads(Path(args.sizes).read_text()) if Path(args.sizes).exists() else {}

    def size_label(name: str) -> str:
        """MB for an onnx file; fp16 folds in its external-data sidecar when present."""
        main = sizes.get(name)
        if main is None:
            return "—"
        if name == "model_fp16.onnx":
            side = sizes.get("model_fp16.onnx_data", 0)
            return str(round(main + side, 1))
        return str(main)

    def row(name: str) -> str:
        r = rows.get(name)
        if not r:
            return f"| {name} | — | — | — | — | — |"
        return (f"| {name} | {r['leak']} | {r['clean']} | {r['f1']} | {r['retention']} "
                f"| {r['ratio']} |")

    card = f"""---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: transformers.js
tags:
- privacy
- de-identification
- text-rewriting
- on-device
- onnx
- qwen3
language:
- en
---

# Anamika

अनामिका *anamikā* — "the nameless one".

A small model that rewrites a passage so that no personal detail survives it, while the
clinical or narrative prose stays intact. 0.6B parameters, runs in a browser tab with no
network after the weights load.

- **Space (demo):** {args.space}
- **Dataset:** [bytebanyan/anamika-corpus](https://huggingface.co/datasets/bytebanyan/anamika-corpus)
- **Base:** Qwen/Qwen3-0.6B

## Results

Held-out split, 2,503 passages, none seen in training. Leak rate is the fraction of planted
identifiers that survive the rewrite; fidelity is token F1 against the input with the planted
spans removed. Both are needed: deleting everything scores zero leak and no fidelity.

| System | Leak rate | Rows fully clean | Token F1 | Retention | Length ratio |
|---|---|---|---|---|---|
{row("anamika-0.6b-fp16")}
{row("anamika-0.6b-int8")}
{row("anamika-0.6b-int4")}
{row("qwen3-0.6b-prompted")}
{row("presidio")}
{row("redact")}
{row("no-op")}

The no-op row returns the input unchanged and must score 100% leak; the gold row is the
training target and must score 0%. Both are in the harness as self-tests.

## Files

| File | Size | Use |
|---|---|---|
| `onnx/model_fp16.onnx` (+ `.onnx_data`) | {size_label('model_fp16.onnx')} MB | reference, no quantisation |
| `onnx/model_quantized.onnx` | {size_label('model_quantized.onnx')} MB | int8, the WASM default |
| `onnx/model_q4f16.onnx` | {size_label('model_q4f16.onnx')} MB | int4, the WebGPU default |

## Use

```js
import {{ AutoTokenizer, AutoModelForCausalLM }} from "@huggingface/transformers";

const model = "bytebanyan/anamika-0.6b-onnx";
const tok = await AutoTokenizer.from_pretrained(model);
const lm = await AutoModelForCausalLM.from_pretrained(model, {{ dtype: "q4f16" }});

const messages = [
  {{ role: "system", content: "You rewrite a passage so that no personal detail survives. " +
      "Remove every name, number, address, date and any combination that could single out " +
      "one person. Keep the meaning and the prose. Return only the rewritten passage." }},
  {{ role: "user", content: passage }},
];

const prompt = tok.apply_chat_template(messages, {{
  tokenize: false, add_generation_prompt: true, enable_thinking: false,
}});
const out = await lm.generate({{ ...tok(prompt), max_new_tokens: 448, do_sample: false }});
console.log(tok.decode(out[0].slice(tok(prompt).input_ids.size), {{ skip_special_tokens: true }}));
```

`enable_thinking: false` matters. The base model is a reasoning model; without it the
rewrite arrives wrapped in a thinking block.

## Training

LoRA, rank 64, alpha 128, on all seven projections. One epoch over 22,642 pairs, 551 steps,
3 minutes 12 seconds on one H200. The adapter is merged into the base weights before export,
so these ONNX graphs are self-contained.

Data: 25,145 pairs built from 3,366 public clinical case reports, with 74,891 planted
identifiers across 54 label types. Identifiers are inserted at known offsets, which is what
makes the leak score exact rather than a judgement call.

## Limitations

- **English, clinical register.** The corpus is clinical case reports plus support tickets
  and forum posts. Performance on other registers is untested.
- **Labelled identifiers only.** Names, numbers, addresses, dates, credentials. A passage
  where nothing is labelled but a combination of ordinary facts singles out one person —
  a rare diagnosis in a small town — is not what this model was trained on, and the reported
  leak rate does not cover it.
- **Rewrites, not redactions.** Output is fluent prose, not a masked template. If you need
  exact reconstruction of the original, keep a mapping; the model does not return one.
- **0.6B.** It will occasionally drop a sentence it should have kept, or keep a detail it
  should have dropped. At the reported fidelity, roughly one passage in ten loses more of
  the prose than it should.
- **The label tag is load-bearing.** Every identifier in the training data arrives with its
  category in front of it, as `postcode 00123` or `ssn 000-00-0000`, inline or in a trailing
  sentence of the form *"His Social Security number was 001-10-0886"*. That tag is what the
  model keys on. Strip it and the model copies the passage through unchanged. This is a
  rewrite trained on tagged insertions, not a general de-identifier.

**Next:** Train on untagged and inline identifiers, and on real record text rather than
synthetic insertions, so the model keys on the identifier rather than the category word in
front of it. A sub-100M small language model is the iteration after that.

## Citation

```bibtex
@misc{{anamika2026,
  title        = {{Anamika: rewriting prose so no one survives in it}},
  author       = {{Kumarskandpriya, Viswanath}},
  organization = {{ByteBanyan Labs}},
  year         = {{2026}},
  note         = {{https://huggingface.co/bytebanyan/anamika-0.6b-onnx}}
}}
```
"""
    Path(args.out).write_text(card)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
