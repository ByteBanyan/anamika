---
base_model: Qwen/Qwen3-0.6B
license: apache-2.0
language:
- en
model_creator: Viswa Kumar
model_name: anamika-0.6b-gguf
model_type: qwen3
pipeline_tag: text-generation
library_name: llama.cpp
tags:
- gguf
- llama.cpp
- privacy
- pii-removal
- de-identification
- text-rewriting
- halo
- bytebanyan
datasets:
- bytebanyan/anamika-corpus
---

# anamika-0.6b — GGUF

GGUF builds of [bytebanyan/anamika-0.6b](https://huggingface.co/bytebanyan/anamika-0.6b), a 0.6B
model that removes personal identifiers from a passage and returns the remaining prose intact. It
handles clinical text and general prose, and covers 55 categories of personal information: names,
addresses, phone and fax numbers, email, government and tax identifiers, bank accounts, card
numbers, credentials, cookies, IP and MAC addresses, and sensitive attributes such as religion,
political view, ethnicity and sexuality.

Base model [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with a LoRA adapter,
`checkpoint-624`, merged to fp16 and quantized. Apache-2.0.

## Files

| file | size | quant |
|---|---|---|
| `anamika-Q8_0.gguf` | 639 MB | Q8_0 |
| `anamika-Q4_K_M.gguf` | 397 MB | Q4_K_M |

Both are converted from the same merged fp16 weights, so the only difference between them is the
quantization.

## Results

These are the two shipped files, measured on the shipped bytes. Greedy decoding (temperature 0,
top_k 1), 200 new tokens, stop at `<|im_end|>`, raw chat template with `enable_thinking=False` —
the same prompts and the same cap as the ONNX and PyTorch evals.

**Harness.** llama.cpp build 13112, commit `0a59041a3`, Apple Metal on an M2 Pro (16-core GPU,
16 GB unified memory), macOS 26.6.2. Server flags `-ngl 99 -np 8 -c 32768 -t 10 --no-webui`.
These are a Metal harness; a CUDA run is a separate harness and its numbers are not
interchangeable with these.

### Clinical held-out, 2,503 rows, 7,066 planted spans

| quant | leak rate | rows fully clean | leaked/spans | token F1 | retention |
|---|---|---|---|---|---|
| Q8_0 | 0.10% | 99.7% | 7/7066 | 0.9223 | 85.54% |
| Q4_K_M | 0.17% | 99.6% | 12/7066 | 0.9222 | 85.54% |

### General-prose held-out, 300 rows, 893 planted spans

| quant | leak rate | rows fully clean | leaked/spans | token F1 | retention |
|---|---|---|---|---|---|
| Q8_0 | 1.46% | 95.7% | 13/893 | 0.9506 | 91.31% |
| Q4_K_M | 1.57% | 95.7% | 14/893 | 0.9489 | 91.04% |

Leak rate is the share of planted spans that survive verbatim. On its own it rewards a model that
deletes everything, so token F1 against a gold rewrite and retention are reported beside it.
Quantization costs 5 leaked spans on the clinical set and 1 on the prose set, going from Q8_0 to
Q4_K_M. On 300 prose rows a single leaked value moves the rate by 0.11 points, so that column is
coarse.

For the unquantized reference, the base model, and the earlier clinical-only adapter, see the
[main model card](https://huggingface.co/bytebanyan/anamika-0.6b).

## Usage

llama.cpp:

```bash
llama-server -m anamika-Q8_0.gguf --host 127.0.0.1 --port 8080 -ngl 99 -c 4096
```

The system prompt is part of the model's contract. Use it verbatim:

```
You rewrite a passage so that no personal detail survives. Remove every name, number, address,
date and any combination that could single out one person. Keep the meaning and the prose. Return
only the rewritten passage.
```

A request against the server:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [
    {"role": "system", "content": "You rewrite a passage so that no personal detail survives. Remove every name, number, address, date and any combination that could single out one person. Keep the meaning and the prose. Return only the rewritten passage."},
    {"role": "user", "content": "The charge came out twice. I closed that account, device identifier 2C9E83E6-A12B-478C-B04A-876E225C923A, well before the move."}
  ],
  "temperature": 0,
  "max_tokens": 200,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

Ollama:

```bash
ollama run hf.co/bytebanyan/anamika-0.6b-gguf:Q8_0
```

Keep `enable_thinking` off where your runtime exposes chat-template kwargs. The adapter was
trained with thinking disabled, and leaving it on changes the output distribution.

## What it does and does not do

The clinical half of the training data was built by appending identifiers as whole sentences, so
in 99.1% of clinical held-out cases the correct output is the passage with that sentence removed.
The general-prose half was built with the identifier inside an existing sentence, and teaches the
second move: remove the value, keep the sentence. Both of those figures come from the unquantized
adapter and are reported in the [main model card](https://huggingface.co/bytebanyan/anamika-0.6b);
the tables above are what the shipped GGUF bytes do.

It does not remove inference risk. A passage can lose every planted value and still identify a
person through the details that remain. Nothing here measures that.

The weakest general-prose class is card numbers, 4 of 53 at 7.5%. Everything else is under 5%.

## Limits

Measured on clinical case reports and on model-written general prose. Nothing here touches real
email, chat logs, tickets or forms. The general-prose eval is 300 rows and 893 spans.

The training passages carry exactly three identifiers each. Real text has many more, unevenly
spread.

English only. Every number here counts planted values; identifying information that was never
planted is not measured. The gold rewrite used for token F1 is a program output, not a human edit.

**The label tag is load-bearing:** Every identifier in the training data arrives with its category
in front of it, as `postcode 00123` or `ssn 000-00-0000`, inline or in a trailing sentence of the
form *"His Social Security number was 001-10-0886"*. That tag is what the model keys on. Strip it
and the model copies the passage through unchanged. This is a rewrite trained on tagged insertions,
not a general de-identifier.

**Next:** Train on untagged and inline identifiers, and on real record text rather than synthetic
insertions, so the model keys on the identifier rather than the category word in front of it. A
sub-100M small language model is the iteration after that.

## Licence

Apache-2.0, inherited from Qwen3-0.6B. The training data derives from MultiCaRe and Nemotron-PII,
both CC-BY-4.0.

## Citation

```bibtex
@misc{anamika06b,
  title        = {anamika-0.6b: personal information removal by small-model rewrite},
  author       = {Viswa Kumar},
  organization = {ByteBanyan},
  year         = {2026},
  url          = {https://huggingface.co/bytebanyan/anamika-0.6b}
}
```
