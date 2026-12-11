---
license: cc-by-4.0
language:
- en
task_categories:
- text-generation
tags:
- privacy
- de-identification
- pii-removal
- sft
- halo
- bytebanyan
size_categories:
- 10K<n<100K
---

# anamika-corpus

Training and evaluation data for [anamika-0.6b](https://huggingface.co/bytebanyan/anamika-0.6b), a 0.6B model that rewrites text so no personal detail survives.

The prose is clinical case reports plus 1,000 rows of generated general prose. The identifiers are general: 55 categories covering contact details, credentials, financial records, government IDs and sensitive attributes. Only three of the 55 are medical.

Viswa Kumar, ByteBanyan Labs ([bytebanyan.com/labs](https://bytebanyan.com/labs/)).

## What one pair is

A passage with fake identifiers inserted, and the same passage with them gone. Nothing else differs between the two.

The identifiers are added as new sentences at sentence boundaries, never by editing an existing sentence. The generator prompt forbids touching any existing token. So in 99.1% of held-out cases the sentence that carries an identifier is wholly synthetic, and the target is the passage without it.

That construction is what makes the pair exact, and it also fixes what a model trained here can learn: delete the carrier sentence. A model trained on text where identifiers sit inside original sentences would face a harder task, and this dataset does not pose it.

Real row, `PMC10331252_01_p462_766`:

```
input:  Informed consent form was obtained from the parent of the patient.
        The record was filed under tax ID 987-51-2410 at 1825 by user Nikolay85.
target: Informed consent form was obtained from the parent of the patient.
```

Insertions recorded for that row: `tax_id` = 987-51-2410, `time` = 1825, `user_name` = Nikolay85.

## How it is built

Prose comes from [MultiCaRe](https://huggingface.co/datasets/mauro-nievoff/MultiCaRe_Dataset) clinical case reports, chosen because they are long, clean and public. Identifier values come from [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII). The pipeline picks a clean passage, inserts values into it, and keeps the clean passage as the target.

Each passage carries three identifiers, drawn from three distinct labels. The label mix is flattened so no category dominates: the top 34 labels sit at roughly 2.5% of insertions each. That is a deliberate choice, not the natural distribution.

The pair is exact by construction. No annotator decided what the right answer was, and no model rewrote the prose.

Four models generated identifier values:

| model | rows |
|---|---|
| `deepseek/deepseek-v4.1-flash-1017` | 24,601 |
| `opencode/deepseek-v4.1-flash-free` | 440 |
| `openrouter/nvidia/nemotron-3.5-lightning:free` | 82 |
| `opencode/big-pickle` | 22 |

## Files

| file | rows | format |
|---|---|---|
| `train.jsonl` | 22,642 | chat, `messages` |
| `test.jsonl` | 2,503 | chat, `messages` |
| `eval/heldout.jsonl` | 2,503 | raw, `input`/`target`/`insertions` |
| `sft/train`, `sft/test` | same | Hugging Face `datasets` arrow |
| `sft_mixed/train` | 26,142 | arrow, the final mix: clinical + 700 general-prose x5 |
| `sft_mixed/test` | 2,503 | arrow, clinical val |
| `eval/heldout_nonmedical.jsonl` | 1,000 | raw, general prose |
| `eval/nonmedical_frozen300.jsonl` | 300 | raw, held out of the 1,000 before training |
| `nonmedical/nonmedical_train700.jsonl` | 700 | raw, the general-prose training rows |

`test.jsonl` and `eval/heldout.jsonl` hold the same 2,503 rows in different shapes. The chat form is what training reads. The raw form is what the scorer reads, because it needs the insertion offsets.

## Splits

Split by report, not by row. A report contributes to one side only, so no eval passage has a near-twin in training. `reports_straddling_splits` is 0 in `manifest.json`.

3,027 reports in train, 339 in eval.

## Usage

Chat format, for training:

```python
from datasets import load_dataset

ds = load_dataset("bytebanyan/anamika-corpus", data_files="train.jsonl", split="train")
print(ds[0]["messages"][1]["content"])
```

Raw format, for scoring:

```python
from huggingface_hub import hf_hub_download
import json

path = hf_hub_download("bytebanyan/anamika-corpus", "eval/heldout.jsonl", repo_type="dataset")
rows = [json.loads(line) for line in open(path)]
print(rows[0]["insertions"])   # [{"label": "tax_id", "offset": 339, "value": "987-51-2410"}, ...]
```

No token is needed. This is the download the competition rerun performs.

## Labels

55 categories. The list, with insertion counts over the training split:

`email`, `fax_number`, `employee_id`, `ipv4`, `http_cookie`, `ipv6`, `swift_bic`, `phone_number`, `health_plan_beneficiary_number`, `pin`, `postcode`, `account_number`, `time`, `license_plate`, `device_identifier`, `api_key`, `mac_address`, `ssn`, `street_address`, `biometric_identifier`, `bank_routing_number`, `last_name`, `password`, `customer_id`, `medical_record_number`, `certificate_license_number`, `vehicle_identifier`, `national_id`, `user_name`, `occupation`, `tax_id`, `first_name`, `credit_debit_card`, `company_name`, `city`, `unique_id`, `date`, `date_of_birth`, `date_time`, `county`, `cvv`, `state`, `race_ethnicity`, `education_level`, `political_view`, `coordinate`, `religious_belief`, `language`, `country`, `age`, `employment_status`, `sexuality`, `blood_type`, `url`, `gender`.

Three are medical: `medical_record_number`, `health_plan_beneficiary_number`, `blood_type`. 15% of rows contain at least one of them.

## Counts

25,145 clinical pairs, 74,891 identifier insertions, plus 1,000 general-prose rows split 700
train / 300 eval. The clinical eval file records 7,435 insertions; the scorer counts 7,066 of them,
the rest falling outside the target span. The general-prose eval rows carry 893 scored insertions
after the boilerplate filter.

## The general-prose rows

These are built differently on purpose. The identifier is inserted inside an existing sentence
rather than appended as a new one, so the target keeps the sentence and removes the value from it.
That is the move a clinical-only corpus does not teach, and the measurement that motivated these
rows is in the model card: the clinical-only adapter leaked 86.1% on general prose at 97.8%
retention, i.e. it returned the input unchanged.

18 label types, median 86 words per row, three insertions per row. The rows were generated in two
model calls, one for the clean prose and one for the insertion, with a mechanical check that each
value landed inside a sentence. The prose is model-written, not collected from real tickets or
email.

## Provenance

MultiCaRe at `20bb86190831686862fd9433bb417c5f1a2506d6`, Nemotron-PII at `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`. Built 2026-12-08.

Generation code: `competition/privacy-rewrite/datasets/` in the [Halo fork](https://github.com/kspviswa/halo/tree/work).

## Limits

The general-prose half is 1,000 model-written rows, not real email, tickets or forms. It shows the
model has a second move; it does not show that move survives real text. The eval half is 300 rows
and 893 spans, so one leaked value moves the rate by 0.11 points.

The identifiers are synthetic. A model trained here learns the shapes Nemotron-PII contains, which is not every name a real record holds.

The prose is English only. The label set is general, so the model is not a medical tool. The
non-medical evidence is 1,000 generated rows, which is thin.

Three identifiers per passage is far fewer than real text carries, and the flattened label mix means rare categories appear as often as common ones.

Passages were chosen for being clean before insertion. Real records carry identifiers tangled into the prose, and this data does not show that.

Some rows lose a whole sentence when the identifier is removed, as the example above does. That teaches deletion, which is not always the right rewrite.

**The label tag is load-bearing:** Every identifier in the training data arrives with its category
in front of it, as `postcode 00123` or `ssn 000-00-0000`, inline or in a trailing sentence of the
form *"His Social Security number was 001-10-0886"*. That tag is what the model keys on. Strip it
and the model copies the passage through unchanged. This is a rewrite trained on tagged insertions,
not a general de-identifier.

## Credits

The corpus was built and the model trained with credits provided as part of the White Circle Halo Competition. Identifier values were generated through free-tier model access from OpenCode and OpenRouter; the source datasets were pulled from the Hugging Face Hub.

## Citation

```bibtex
@misc{anamikacorpus,
  title        = {anamika-corpus: paired passages with synthetic identifiers},
  author       = {Kumarskandpriya, Viswanath},
  organization = {ByteBanyan Labs},
  year         = {2026},
  url          = {https://huggingface.co/datasets/bytebanyan/anamika-corpus}
}
```

## Licence

CC-BY-4.0, inherited from both source datasets. Attribution to MultiCaRe and Nemotron-PII travels with any reuse.
