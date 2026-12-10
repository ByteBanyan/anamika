# Where the data comes from

The corpus in [bytebanyan/anamika-corpus](https://huggingface.co/datasets/bytebanyan/anamika-corpus)
is built from two public source datasets. Both are pinned by commit SHA in
`datasets/data/raw/commit_shas.json`, so a rebuild reads the same bytes the shipped corpus did.

| Source | Role | Pinned commit |
|---|---|---|
| [`mauro-nievoff/MultiCaRe_Dataset`](https://huggingface.co/datasets/mauro-nievoff/MultiCaRe_Dataset) | clinical passages | `20bb86190831686862fd9433bb417c5f1a2506d6` |
| [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) | general-prose passages | `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed` |

No source text is redistributed in this repository. Neither source is redistributed in the corpus
either: the shipped rows are the source passages with synthetic identifiers woven in, and the
targets are those same passages untouched.

## Splits

| Split | Rows | Where |
|---|---|---|
| `sft_mixed/` | 26,142 | training mix, fetched by `train/fetch_data.py` |
| `eval/heldout.jsonl` | 2,503 clinical rows, 7,066 planted spans | clinical scoring |
| `eval/nonmedical_frozen300.jsonl` | 300 rows, 893 spans | general-prose scoring |

Training rows and evaluation rows are split by report: no report contributes to both.

## Rebuilding

The build scripts are in `datasets/`. Building the full corpus makes paid model calls to generate
identifier values; the shipped corpus is the result of one such run. `datasets/README.md` describes
the pipeline, and `datasets/tests/` covers the insertion rules and the split logic.
