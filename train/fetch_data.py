#!/usr/bin/env python3
"""Fetch the dataset splits this repo trains and evaluates on.

    python train/fetch_data.py                    # default source, the ByteBanyan copy
    python train/fetch_data.py --repo <id>        # any mirror of the same corpus
    python train/fetch_data.py --dest /tmp/anamika --all

Nothing large lives in this repo. The corpus is on Hugging Face and this script pulls
it down, so a clean checkout with no token can train and score a model.

Default source is `bytebanyan/anamika-corpus`. `kspviswaphd/anamika-corpus` is the
original publication and holds the same files; pass it with `--repo` if you prefer it.

By default only `sft_mixed/*` is fetched — the 26,142-row training mix that
`qwen3-0.6b-prw-lora-*.yaml` names. `--all` also fetches `eval/*`, which the scoring
scripts in `eval/` read.
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "bytebanyan/anamika-corpus"
DEFAULT_DEST = Path("/tmp/anamika")
SFT_PATTERNS = ["sft_mixed/*"]
EVAL_PATTERNS = ["eval/*"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"dataset repo id (default {DEFAULT_REPO})")
    ap.add_argument("--dest", default=str(DEFAULT_DEST), help=f"local dir (default {DEFAULT_DEST})")
    ap.add_argument("--all", action="store_true", help="also fetch eval/* for scoring")
    args = ap.parse_args()

    dest = Path(args.dest)
    patterns = SFT_PATTERNS + (EVAL_PATTERNS if args.all else [])

    path = snapshot_download(
        args.repo,
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=patterns,
    )

    sft = dest / "sft_mixed"
    for split in ("train", "test"):
        if not (sft / split).is_dir():
            raise SystemExit(f"missing split after download: {sft / split}")
    print(f"dataset ready at {sft} (from {args.repo} via {path})")

    if args.all:
        ev = dest / "eval"
        if not (ev / "heldout.jsonl").is_file():
            raise SystemExit(f"missing eval split after download: {ev / 'heldout.jsonl'}")
        print(f"eval splits ready at {ev}")


if __name__ == "__main__":
    main()
