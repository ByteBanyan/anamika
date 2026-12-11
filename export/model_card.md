---
base_model: Qwen/Qwen3-0.6B
library_name: peft
license: apache-2.0
language:
- en
model_creator: Viswa Kumar
model_name: anamika-0.6b
model_type: qwen3
pipeline_tag: text-generation
tags:
- lora
- sft
- privacy
- pii-removal
- de-identification
- text-rewriting
- halo
- bytebanyan
datasets:
- bytebanyan/anamika-corpus
---

# anamika-0.6b

A 0.6B model that removes personal identifiers from a passage and returns the remaining prose intact.

It has two moves. On clinical text, where the training data appended identifiers as whole
sentences, it deletes the carrier sentence. On general prose, where identifiers sit inside
sentences that carry other content, it removes the value and keeps the sentence. The second move
exists because the first adapter did not have it: trained on clinical prose alone, it leaked 86.1%
on ordinary text at 97.8% retention, which is a copy, not a rewrite.

It removes 55 categories of personal information: names, addresses, phone and fax numbers, email,
government and tax identifiers, bank accounts, card numbers, credentials, cookies, IP and MAC
addresses, and sensitive attributes such as religion, political view, ethnicity and sexuality.

Viswa Kumar, ByteBanyan Labs ([bytebanyan.com/labs](https://bytebanyan.com/labs/)). Built for the White Circle Halo
Competition, `ft-hf` track. The base is [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
with a LoRA adapter, `checkpoint-624`. `checkpoint-551` is the earlier clinical-only adapter, kept
for comparison.

## Results

Clinical held-out set, 2,503 rows, 7,066 planted identifier spans, never seen in training. Same
data, same seed, same decoding for both columns, so the gap is the training and nothing else.

| model | leak rate | rows fully clean | token F1 | retention |
|---|---|---|---|---|
| Qwen3-0.6B, prompted, no training | 75.51% | 17.5% | 0.791 | 78.7% |
| anamika-0.6b, clinical-only adapter | 0.24% | 99.5% | 0.923 | 85.7% |
| anamika-0.6b, final adapter | **0.11%** | **99.7%** | **0.924** | **85.7%** |

Three seeds each, sampled at temperature 0.7, top_p 0.95.

General-prose held-out rows, 300 rows held out of 1,000 and never trained on, 893 scored spans:

| model | leak rate | rows fully clean | token F1 | retention |
|---|---|---|---|---|
| Qwen3-0.6B, prompted, no training | 81.00% | 1.9% | 0.803 | 81.8% |
| anamika-0.6b, clinical-only adapter | 86.08% | 1.8% | 0.933 | 97.8% |
| anamika-0.6b, final adapter | **1.12%** | **96.7%** | **0.951** | **91.2%** |

All three models were measured on the same 300 rows at seeds 0, 1 and 2, same decoding.

Leak rate is the share of planted spans that survive verbatim. Read on its own it rewards a model
that deletes everything, so the other columns are reported with it: token F1 against a gold
rewrite, and retention as the share of original content kept.

## What it does and does not do

It removes the 55 categories listed above from a passage, in clinical text and in general prose.

The clinical corpus was built by appending identifiers as whole sentences, so in 99.1% of clinical
held-out cases the sentence carrying an identifier is a synthetic addition and the correct output
is the passage without it. The adapter reproduces that target exactly in 97.5% of clinical rows.
Its low training loss reflects a near-deterministic target, not general skill.

The 1,000 general-prose rows were built the other way, with the identifier inside an existing
sentence, and they are what teaches the second move. That half is the evidence that the model can
remove a value from a sentence it must keep. It is still synthetic prose written by a model, not
real email, tickets or forms.

It does not remove inference risk. A passage can lose every planted value and still identify a
person through the details that remain. Nothing here measures that.

The weakest general-prose class is card numbers, 4 of 53 at 7.5%. Everything else is under 5%.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen3-0.6B"
ADAPTER = "bytebanyan/anamika-0.6b"

SYSTEM = (
    "You rewrite a passage so that no personal detail survives. Remove every name, "
    "number, address, date and any combination that could single out one person. "
    "Keep the meaning and the prose. Return only the rewritten passage."
)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER, subfolder="checkpoint-624")
model.eval()

passage = ("The charge came out twice. I closed that account, device identifier "
           "2C9E83E6-A12B-478C-B04A-876E225C923A, well before the move.")

msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": passage}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False)
ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

The adapter needs `subfolder="checkpoint-624"`. Loading the repo root will not find the weights.

## Training

LoRA on all seven projections of Qwen3-0.6B, rank 64, alpha 128, one epoch, learning rate 1e-4,
cosine schedule with 32 warmup steps, max length 1024 with packing. 26,142 rows: 22,642 clinical
pairs plus 700 general-prose pairs repeated five times, so general prose is 13.4% of the gradient.
624 steps, batch 16, on one H200 in the `halo:hopper-1.3.0` image, about seven minutes.

Config: `competition/privacy-rewrite/train/qwen3-0.6b-prw-lora-judge.yaml` in the [Halo
fork](https://github.com/kspviswa/halo/tree/work).

Why the repetition: 700 rows in a 23,342-row mix is 3% of the gradient, and the clinical corpus
outvoted it. Repeating instead of subsampling clinical keeps the clinical result intact, which the
measurement confirms.

## Reproduce

```bash
python eval/score_model.py
```

Runs the base model and this adapter at seeds 0, 1, 2, prints one JSON line per pass and a summary.
It downloads the eval rows from [bytebanyan/anamika-corpus](https://huggingface.co/datasets/bytebanyan/anamika-corpus)
and needs no token. The general-prose set is `eval/nonmedical_frozen300.jsonl` in the same repo.

## Data

[bytebanyan/anamika-corpus](https://huggingface.co/datasets/bytebanyan/anamika-corpus), 23,342
unique pairs. Clinical prose from MultiCaRe case reports, 1,000 rows of general prose generated
across banking, travel, housing, workplace and community text, identifier values from Nemotron-PII,
woven in by insertion. The clean passage is the target, so every pair is exact by construction and
no teacher model annotated it.

Four models generated identifier values: `deepseek/deepseek-v4.1-flash-1017` (24,601 clinical
rows), `opencode/deepseek-v4.1-flash-free` (440), `openrouter/nvidia/nemotron-3.5-lightning:free`
(82), `opencode/big-pickle` (22).

Train and test split by report for the clinical half, and by row for the general-prose half, with
the 300 eval rows frozen before training. No report and no general-prose row contributes to both
sides.

## Limits

Measured on clinical case reports and on model-written general prose. Nothing here touches real
email, chat logs, tickets or forms, and the general-prose eval is 300 rows and 893 spans, so a
single leaked value moves the rate by 0.11 points.

Identifiers in the clinical data were added as whole sentences, and the model's clinical behaviour
is to delete the carrier sentence. On real clinical text, where an identifier sits inside a
sentence that also carries clinical content, the general-prose move should apply, but that case is
not tested on real records.

The label tag is load-bearing. In the training data an identifier always arrives with its category
in front of it, as `postcode 00123`, `ssn 000-00-0000`, `email priya.r@northwind.example`, or a
trailing sentence of the form `His Social Security number was 001-10-0886`. That tag is what the
model keys on. Take it away and the model copies the passage through unchanged: a name in a `From:`
header, a bare date, a surname standing on its own. Five hand-written passages of that kind leaked
34 of 45 planted identifiers, 75.6%. The same five rewritten with tagged identifiers leaked 0 of
15. The probe is hand-built and small, not the 300-row eval, but it points one way. This is a
rewrite trained on tagged insertions, not a general de-identifier, and text with untagged
identifiers should be expected to come back as it went in.

The training passages carry exactly three identifiers each, drawn from a flattened label mix so no
category dominates. Real text has many more, unevenly spread.

English only.

Every number here counts planted values. Identifying information that was never planted is not
measured.

The gold rewrite used for token F1 is itself a program output, not a human edit. Readability was
not judged by a person.

## Credits

The dataset build and the training run were produced with credits provided as part of the White Circle Halo
Competition. The training ran on an H200 through Hugging Face Jobs, in the `halo:hopper-1.3.0`
image, on GPU time the competition made available. The identifier values in the corpus were
generated with free-tier model access from OpenCode and OpenRouter.

## Citation

```bibtex
@misc{anamika06b,
  title        = {anamika-0.6b: personal information removal by small-model rewrite},
  author       = {Kumarskandpriya, Viswanath},
  organization = {ByteBanyan Labs},
  year         = {2026},
  url          = {https://huggingface.co/bytebanyan/anamika-0.6b}
}
```

## Licence

Apache-2.0, inherited from Qwen3-0.6B. The training data derives from MultiCaRe and Nemotron-PII,
both CC-BY-4.0.
