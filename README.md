# Anamika

A 0.6B student model that rewrites prose with the personal identifiers removed and the sentence intact.

Qwen3-0.6B post-trained with a LoRA adapter, one epoch on 26,142 rows, about seven minutes on one H200.

| Held-out set | Rows | Seeds | Base leak rate | Anamika leak rate |
|---|---|---|---|---|
| Clinical | 2,503 | 3 | 75.51% | 0.11% |
| General prose | 300 | 3 | 81.00% | 1.12% |

Leak rate is the fraction of planted identifier spans that survive verbatim in the rewrite. Lower is better.

## Weights and data

| What | Where |
|---|---|
| Model | [bytebanyan/anamika-0.6b](https://huggingface.co/bytebanyan/anamika-0.6b) |
| Dataset | [bytebanyan/anamika-corpus](https://huggingface.co/datasets/bytebanyan/anamika-corpus) |
| Writeup | [bytebanyan/anamika](https://huggingface.co/spaces/bytebanyan/anamika) |

Nothing large lives in this repo. The corpus is fetched from Hugging Face, so a clean checkout
with no token can train and score the model.

## Layout

```
datasets/   builds the training pairs from the source corpora
train/      training configs, the data fetcher, launch scripts
eval/       scoring, ONNX and GGUF probes
export/     ONNX export, model card and dataset card sources
paper/      the writeup source
prw/        the identifier-injection package the dataset build imports
tests/      tests for the export filenames
```

## Why the target is free

The clean passage is the target. Identifiers are inserted into it, so the pair is exact by
construction: no annotation, no teacher model, no judge.

Two public corpora supply the passages — `mauro-nievoff/MultiCaRe_Dataset` for clinical text and
`nvidia/Nemotron-PII` for general prose. Both are pinned by commit SHA in
`datasets/data/raw/commit_shas.json`. `SOURCES.md` lists them.

## Requirements

- Python 3.12
- [Halo](https://github.com/whitecircle/halo) 1.3.0, for `scripts/training/sft.py`. Install from
  PyPI (`pip install halo==1.3.0`), clone the repo, or use the public image
  `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Halo is White Circle's framework and is not
  vendored here.
- A GPU. The reference run used one H200 in bf16.

## Reproduce

Fetch the training split, then train.

```
python train/fetch_data.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py train/qwen3-0.6b-prw-lora-judge.yaml
```

`fetch_data.py` pulls `sft_mixed/` into `/tmp/anamika`. Pass `--repo` to use a different mirror,
`--all` to also fetch the `eval/` splits.

Score a checkpoint, base model included for comparison:

```
python eval/score_model.py --model base
python eval/score_model.py --model /path/to/checkpoint-624
```

Full numbers, every run, and the measurement history are in `RESULTS.md`.

## Rebuilding the dataset

The corpus in the Hugging Face repo is the shipped one. Rebuilding it from scratch is optional and
takes paid model calls; the build scripts are in `datasets/` and the two source corpora are named
above.

## License

Apache-2.0. See `LICENSE`.

Built by [ByteBanyan Labs](https://bytebanyan.com/labs/). The model was produced for the White
Circle Halo Competition, `ft-hf` track.
