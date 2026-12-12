"""Run a baseline detector on a TAB split and score it with the official metrics.

Usage:
    uv run python scripts/run_baseline_tab.py presidio_default --split test
    uv run python scripts/run_baseline_tab.py presidio_with_org
    uv run python scripts/run_baseline_tab.py spacy_trf          # TAB's "Neural NER" row
    uv run python scripts/run_baseline_tab.py spacy_lg
    uv run python scripts/run_baseline_tab.py gliner --threshold 0.3       # dev-selected
--split is dev, test, or dev_tune / dev_calib (the fixed halves of TAB dev).
Add --no-bert to skip the BERT-weighted precision (WP), --limit N for a quick check.
"""

from __future__ import annotations

import argparse
import json
import time

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.data.tab import load_tab, load_tab_dev_part
from anon.detectors.base import merge_overlapping
from anon.eval.tab_eval import evaluate_masks, summary

# Baseline rows on the TAB test set, Pilan et al. (2022), Table 7.
PAPER = {
    "presidio_default": {"ER_di": 0.460, "ER_qi": 0.758, "token_P": 0.761, "WP": 0.790},
    "presidio_with_org": {"ER_di": 0.463, "ER_qi": 0.802, "token_P": 0.542, "WP": 0.609},
    "spacy_trf": {"ER_di": 0.940, "ER_qi": 0.874, "token_P": 0.441, "WP": 0.515},
}

DETECTORS = ["presidio_default", "presidio_with_org", "spacy_trf", "spacy_lg", "gliner"]


def build_detector(name: str, threshold: float):
    if name.startswith("presidio_"):
        from anon.detectors.presidio_detector import PresidioDetector

        return PresidioDetector(name.removeprefix("presidio_"))
    if name.startswith("spacy_"):
        from anon.detectors.spacy_detector import SpacyNerDetector

        return SpacyNerDetector("en_core_web_" + name.removeprefix("spacy_"))
    if name == "gliner":
        from anon.detectors.gliner_detector import GlinerDetector

        return GlinerDetector(threshold=threshold)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("detector", choices=DETECTORS)
    parser.add_argument("--split", default="test", choices=["dev", "test", "dev_tune", "dev_calib"])
    parser.add_argument("--threshold", type=float, default=0.5, help="GLiNER score threshold")
    parser.add_argument("--no-bert", action="store_true", help="skip BERT-weighted precision (WP)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    args = parser.parse_args()

    parts = ("dev_tune", "dev_calib")
    docs = (load_tab_dev_part(args.split) if args.split in parts else load_tab(args.split))
    docs = docs[: args.limit]
    gold_split = "dev" if args.split in parts else args.split
    detector = build_detector(args.detector, args.threshold)

    started = time.perf_counter()
    spans, masked = {}, {}
    for doc in tqdm(docs, desc=detector.name):
        found = detector.detect(doc.text)
        spans[doc.doc_id] = [[s.start, s.end, s.label, round(s.score, 4)] for s in found]
        masked[doc.doc_id] = merge_overlapping(found)
    seconds_per_doc = (time.perf_counter() - started) / len(docs)

    measures = evaluate_masks(gold_split, masked, use_bert=not args.no_bert)
    result = summary(measures)

    out_dir = RESULTS_DIR / "runs" / f"tab_{args.split}_{detector.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spans.json").write_text(json.dumps(spans), encoding="utf-8", newline="\n")
    (out_dir / "masks.json").write_text(json.dumps(masked), encoding="utf-8", newline="\n")
    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": result, "all": measures, "seconds_per_doc": seconds_per_doc,
                    "n_docs": len(docs)}, indent=2), encoding="utf-8", newline="\n"
    )

    print(f"\n{detector.name} on TAB {args.split} ({len(docs)} docs, "
          f"{seconds_per_doc:.2f} s/doc); outputs in {out_dir}")
    full_test = args.split == "test" and args.limit is None
    reference = PAPER.get(args.detector, {}) if full_test else {}
    print(f"{'metric':<10}{'ours':>8}{'paper':>8}")
    for key, value in result.items():
        paper = reference.get(key)
        print(f"{key:<10}{value:>8.3f}{(f'{paper:.3f}' if paper is not None else '-'):>8}")


if __name__ == "__main__":
    main()
