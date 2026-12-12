"""Draw a random sample of L2 generalisations (gold spans, both dev halves) for a hand check.

Each row is one distinct detail that L2 generalised: the detail, its sentence, and the
model's vaguer description. Raters fill in the empty columns (see results/handcheck/README.md).

    uv run python scripts/sample_l2_handcheck.py --n 100
"""

from __future__ import annotations

import argparse
import csv
import json
import random

from anon import RESULTS_DIR
from anon.anonymise.levels import context
from anon.data.tab import load_tab_dev_part

RATER_COLUMNS = ["true", "vaguer", "fits_sentence", "still_identifying", "note"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = []
    for part in ("dev_tune", "dev_calib"):
        texts = {d.doc_id: d.text for d in load_tab_dev_part(part)}
        seen = set()
        log_path = RESULTS_DIR / "levels" / f"tab_{part}_gold" / "L2" / "log.jsonl"
        with open(log_path, encoding="utf-8") as f:
            for e in map(json.loads, f):
                if e["action"] != "generalise" or (e["doc_id"], e["group"]) in seen:
                    continue
                seen.add((e["doc_id"], e["group"]))
                rows.append({"split": part, "doc_id": e["doc_id"], "label": e["label"],
                             "detail": e["text"],
                             "context": context(texts[e["doc_id"]], e["start"], e["end"]),
                             "answer": e["replacement"]})
    sample = random.Random(args.seed).sample(rows, args.n)
    out = RESULTS_DIR / "handcheck" / "l2_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["id", *sample[0], *RATER_COLUMNS])
        writer.writeheader()
        for i, row in enumerate(sample, 1):
            writer.writerow({"id": i, **row, **dict.fromkeys(RATER_COLUMNS, "")})
    print(f"{args.n} of {len(rows)} generalised details -> {out}")


if __name__ == "__main__":
    main()
