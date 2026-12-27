"""Merge two or more detector runs on one corpus into a single union run.

On RAT-Bench no single detector is enough. Measured against the planted values, GLiNER
recovers every full name, phone number, email and address but misses 93% of social
security numbers and 100% of credit card numbers, because `gliner_multi_pii-v1` does not
fire on those formats. Presidio catches both with pattern rules and is the better detector
on that corpus overall (ER_di 0.854 against GLiNER's 0.730), while being the worst of the
five on TAB. Masking from either alone leaves identifiers in the text.

    uv run python scripts/union_spans.py --corpus ratbench \
        --runs gliner_t0.3 presidio_default --name gliner_presidio_union

Overlapping spans are merged into one: the interval is the union of the group and the
label is taken from its highest-scoring member, because the label decides DIRECT or QUASI
downstream and a pattern recogniser that fires at 1.0 on an SSN should not lose to a
0.31 PERSON guess that happens to touch it. Non-overlapping spans are kept as they are.

The result is written as a new run beside the originals, so both inputs stay intact and
the merge is visible in the results tree rather than folded into a detector.
"""

from __future__ import annotations

import argparse
import collections
import json

from anon import RESULTS_DIR


def merge_doc(spans: list[list]) -> list[list]:
    """One span per overlapping group: widest interval, label of the best-scoring member."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s[0], s[1]))
    groups: list[list[list]] = [[ordered[0]]]
    for span in ordered[1:]:
        # Touching is not overlapping: "Oregon" and "/OR" stay apart, as in build_units.
        if span[0] < max(s[1] for s in groups[-1]):
            groups[-1].append(span)
        else:
            groups.append([span])
    out = []
    for group in groups:
        best = max(group, key=lambda s: (s[3] if len(s) > 3 and s[3] is not None else 0.0))
        out.append([min(s[0] for s in group), max(s[1] for s in group),
                    best[2], best[3] if len(best) > 3 else 1.0])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="detector run names to merge, e.g. gliner_t0.3 presidio_default")
    parser.add_argument("--name", default=None, help="name for the merged run")
    args = parser.parse_args()

    runs = {}
    for run in args.runs:
        path = RESULTS_DIR / "runs" / f"{args.corpus}_{run}" / "spans.json"
        if not path.exists():
            raise SystemExit(f"no run at {path}. Run that detector on {args.corpus} first.")
        runs[run] = json.loads(path.read_text(encoding="utf-8"))

    doc_ids = sorted({d for spans in runs.values() for d in spans})
    merged: dict[str, list] = {}
    before = collections.Counter()
    labels = collections.Counter()
    for doc_id in doc_ids:
        pooled = []
        for run, spans in runs.items():
            rows = spans.get(doc_id, [])
            before[run] += len(rows)
            pooled.extend(rows)
        merged[doc_id] = merge_doc(pooled)
        for row in merged[doc_id]:
            labels[row[2]] += 1

    name = args.name or "_".join(args.runs) + "_union"
    out = RESULTS_DIR / "runs" / f"{args.corpus}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "spans.json").write_text(json.dumps(merged), encoding="utf-8", newline="\n")
    total_in = sum(before.values())
    total_out = sum(len(v) for v in merged.values())
    (out / "metrics.json").write_text(
        json.dumps({"merged_from": args.runs, "corpus": args.corpus,
                    "spans_in": dict(before), "spans_out": total_out,
                    "n_docs": len(doc_ids)}, indent=1),
        encoding="utf-8", newline="\n")

    print(f"{args.corpus}: merged {len(args.runs)} runs over {len(doc_ids)} documents")
    for run in args.runs:
        print(f"  {run:<24}{before[run]:>8} spans in")
    print(f"  {'union':<24}{total_out:>8} spans out"
          f"  ({total_in - total_out} overlapping spans collapsed)")
    print("\n  label distribution of the union:")
    for label, count in labels.most_common(10):
        print(f"      {count:>7}  {label}")
    print(f"\nwrote {out}\n  use it as --spans {name}")


if __name__ == "__main__":
    main()
