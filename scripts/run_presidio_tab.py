"""Run the Presidio baseline on a TAB split and score it with the official metrics.

Usage:
    uv run python scripts/run_presidio_tab.py --split test --variant default
    uv run python scripts/run_presidio_tab.py --split test --variant with_org --no-bert
"""

from __future__ import annotations

import argparse
import json
import time

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.data.tab import load_tab
from anon.detectors.base import merge_overlapping
from anon.detectors.presidio_detector import PresidioDetector
from anon.eval.tab_eval import evaluate_masks, summary

# Presidio rows reported on the TAB test set (Pilan et al., 2022).
PAPER = {
    "default": {"ER_di": 0.460, "ER_qi": 0.758, "token_P": 0.761, "WP": 0.790},
    "with_org": {"ER_di": 0.463, "ER_qi": 0.802, "token_P": 0.542, "WP": 0.609},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--variant", default="default", choices=["default", "with_org"])
    parser.add_argument("--no-bert", action="store_true", help="skip BERT-weighted precision (WP)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    args = parser.parse_args()

    docs = load_tab(args.split)[: args.limit]
    detector = PresidioDetector(args.variant)

    started = time.perf_counter()
    masked = {}
    for doc in tqdm(docs, desc=detector.name):
        masked[doc.doc_id] = merge_overlapping(detector.detect(doc.text))
    seconds_per_doc = (time.perf_counter() - started) / len(docs)

    measures = evaluate_masks(args.split, masked, use_bert=not args.no_bert)
    result = summary(measures)

    out_dir = RESULTS_DIR / "runs" / f"tab_{args.split}_{detector.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "masks.json").write_text(json.dumps(masked))
    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": result, "all": measures, "seconds_per_doc": seconds_per_doc,
                    "n_docs": len(docs)}, indent=2)
    )

    print(f"\n{detector.name} on TAB {args.split} ({len(docs)} docs, "
          f"{seconds_per_doc:.2f} s/doc); outputs in {out_dir}")
    reference = PAPER[args.variant] if args.split == "test" and args.limit is None else {}
    print(f"{'metric':<10}{'ours':>8}{'paper':>8}")
    for key, value in result.items():
        paper = reference.get(key)
        print(f"{key:<10}{value:>8.3f}{(f'{paper:.3f}' if paper is not None else '-'):>8}")


if __name__ == "__main__":
    main()
