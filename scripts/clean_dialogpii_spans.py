"""Prepare a DialogPII detector run for the anonymisation levels.

    uv run python scripts/clean_dialogpii_spans.py --spans gliner_presidio_union
    # -> results/runs/dialogpii_gliner_presidio_union_clean/   use as --spans ..._clean

`filter_generic_spans.py` must not be used on DialogPII: its gold annotates professions
and relations ("consultant", "my wife"), and that filter deletes them (DECISIONS,
2026-12-24). This script instead does three things, and refuses to write if a span it
drops touches a gold mention:

* spans inside the "Person1:" labels our loader adds are dropped, and a span that starts in
  a label and runs on keeps only the part after it;
* pronouns and words such as "work" or "home" are dropped;
* a bare role or an unnamed relation is kept but labelled DEM, the type DialogPII's
  PROFESSION and PERSON_SOCIAL_RELATION map to. Detectors call them PERSON, which counts
  as a direct identifier, so L1 would turn "my wife" into "[PERSON_4]".

It is for making the levels only. Detector scores and the routing use the raw runs.
"""

from __future__ import annotations

import argparse
import collections
import json

from anon import RESULTS_DIR
from anon.data.dialogpii import load_dialogpii, speaker_prefix_spans
from anon.detectors.generic_mentions import is_generic_mention, is_role_or_relation


def clean(text: str, rows: list[list]) -> tuple[list[list], list[list], collections.Counter]:
    """(rows to keep, rows dropped from the text itself, counts per action)."""
    labels = speaker_prefix_spans(text)
    kept, dropped, counts = [], [], collections.Counter()
    for start, end, label, score in rows:
        for lo, hi in labels:
            if lo <= start < hi:
                start = hi + 1  # the label, its colon and the space after it
        if start >= end:
            counts["speaker label"] += 1
            continue
        mention = text[start:end]
        if is_role_or_relation(mention):
            counts["role or relation, kept as DEM" if label == "PERSON" else "kept"] += 1
            kept.append([start, end, "DEM" if label == "PERSON" else label, score])
        elif is_generic_mention(label, mention):
            counts["pronoun or generic word"] += 1
            dropped.append([start, end, label, score])
        else:
            counts["kept"] += 1
            kept.append([start, end, label, score])
    return kept, dropped, counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spans", required=True, help="detector run, e.g. gliner_presidio_union")
    args = parser.parse_args()

    src = RESULTS_DIR / "runs" / f"dialogpii_{args.spans}"
    spans = json.loads((src / "spans.json").read_text(encoding="utf-8"))
    out, counts, unsafe = {}, collections.Counter(), []
    for doc in load_dialogpii("EN"):
        out[doc.doc_id], dropped, n = clean(doc.text, spans[doc.doc_id])
        counts.update(n)
        gold = doc.annotations["construction"]["entity_mentions"]
        unsafe += [(doc.doc_id, doc.text[a:b]) for a, b, *_ in dropped
                   if any(m["start_offset"] < b and a < m["end_offset"] for m in gold)]
    for action, count in counts.most_common():
        print(f"{count:>6}  {action}")
    if unsafe:
        raise SystemExit(f"REFUSING TO WRITE: {len(unsafe)} dropped spans touch a gold "
                         f"mention, e.g. {unsafe[:3]}")

    dst = RESULTS_DIR / "runs" / f"dialogpii_{args.spans}_clean"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "spans.json").write_text(json.dumps(out), encoding="utf-8", newline="\n")
    (dst / "metrics.json").write_text(
        json.dumps({"source_run": src.name, "actions": dict(counts)}, indent=1),
        encoding="utf-8", newline="\n")
    print(f"wrote {dst}\n  use it as --spans {args.spans}_clean")


if __name__ == "__main__":
    main()
