"""Write a copy of a detector run with its role and pronoun spans removed.

The detector run itself is never edited: this writes a new run alongside it, so the
raw output stays available and the filtering step is visible in the results tree.

    uv run python scripts/filter_generic_spans.py --corpus ratbench --spans gliner_t0.3

That produces results/runs/ratbench_gliner_t0.3_nogen/, which apply_levels_corpus.py
then takes as `--spans gliner_t0.3_nogen`.

For RAT-Bench the script also checks what it dropped against the identifier values the
benchmark planted, and refuses to write if it dropped any of them. See
anon.detectors.generic_mentions for why this is needed at all.
"""

from __future__ import annotations

import argparse
import collections
import json

from anon import RESULTS_DIR
from anon.data.ratbench import load_ratbench
from anon.detectors.generic_mentions import is_generic_mention


def planted_values(corpus: str) -> dict[str, set[str]]:
    """doc id -> the identifier values this corpus planted, for the safety check."""
    if not corpus.startswith("ratbench"):
        return {}
    planted: dict[str, set[str]] = {}
    for item in load_ratbench("english"):
        values = {str(v).strip().lower()
                  for v in item.direct_identifiers.values() if str(v).strip()}
        planted[item.item_id] = values
    return planted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--spans", required=True, help="detector run name, e.g. gliner_t0.3")
    parser.add_argument("--suffix", default="_nogen", help="suffix for the new run")
    args = parser.parse_args()

    src = RESULTS_DIR / "runs" / f"{args.corpus}_{args.spans}"
    spans = json.loads((src / "spans.json").read_text(encoding="utf-8"))

    texts = {}
    if args.corpus.startswith("ratbench"):
        texts = {i.item_id: i.text for i in load_ratbench("english")}
    planted = planted_values(args.corpus)

    out: dict[str, list] = {}
    dropped = collections.Counter()
    unsafe: list[tuple[str, str]] = []
    kept_n = dropped_n = 0
    for doc_id, rows in spans.items():
        text = texts.get(doc_id, "")
        keep = []
        for row in rows:
            start, end, label = row[0], row[1], row[2]
            mention = text[start:end] if text else ""
            if mention and is_generic_mention(label, mention):
                dropped_n += 1
                dropped[(label, mention.lower()[:24])] += 1
                if mention.strip().lower() in planted.get(doc_id, ()):
                    unsafe.append((doc_id, mention))
            else:
                kept_n += 1
                keep.append(row)
        out[doc_id] = keep

    total = kept_n + dropped_n
    print(f"{args.corpus}_{args.spans}: {total} spans over {len(spans)} documents")
    print(f"  kept    {kept_n:>7} ({kept_n / total:.0%}), {kept_n / len(spans):.0f} per document")
    print(f"  dropped {dropped_n:>7} ({dropped_n / total:.0%})")
    for (label, mention), count in dropped.most_common(10):
        print(f"      {count:>6}  {label:<10} {mention!r}")

    if unsafe:
        raise SystemExit(f"\nREFUSING TO WRITE: dropped {len(unsafe)} spans that hold a"
                         f" planted identifier, e.g. {unsafe[:3]}")
    if planted:
        print(f"  safety check: no planted identifier was dropped"
              f" ({sum(len(v) for v in planted.values())} values over {len(planted)} docs)")

    dst = RESULTS_DIR / "runs" / f"{args.corpus}_{args.spans}{args.suffix}"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "spans.json").write_text(json.dumps(out), encoding="utf-8", newline="\n")
    (dst / "metrics.json").write_text(
        json.dumps({"source_run": f"{args.corpus}_{args.spans}", "filter": "generic_mentions",
                    "spans_in": total, "spans_kept": kept_n, "spans_dropped": dropped_n},
                   indent=1), encoding="utf-8", newline="\n")
    print(f"\nwrote {dst}\n  use it as --spans {args.spans}{args.suffix}")


if __name__ == "__main__":
    main()
