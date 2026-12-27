"""Make the coding sheets for the thematic coding of DialogPII (RQ2, usefulness).

    uv run python scripts/make_coding_sheets.py --pilot
    uv run python scripts/make_coding_sheets.py --sample
    uv run python scripts/make_coding_sheets.py

`--sample` writes data/coding/sample/<coder>.xlsx: the human check on the AI coders, the same
six transcripts for everyone, each at L2 for one coder and as original for the other two. It
needs the levels under results/levels (copy L2 from the cluster, docs/HPC.md), and a frozen codebook before anyone starts.

The first writes data/coding/pilot/<coder>.xlsx: the four pilot transcripts, the same for
everyone. The last is the earlier all-human design, no longer used
(DECISIONS 2026-12-27). It writes data/coding/<coder>.xlsx, thirty transcripts per coder in
their own order, and needs L1, L2 and L3 of DialogPII under results/levels. Beside the
sheets goes manifest.json, the key to which transcript and form each "T01" is; the analysis
needs it and coders should not open it. The selection and assignment are written to
data/splits/dialogpii_coding.json.

Make the sheets once, on one computer, and commit them, so that everyone codes the same
files. A sheet that is started is not overwritten, but only on the computer it is on.
"""

from __future__ import annotations

import argparse
import json
import random

from anon import DATA_DIR, RESULTS_DIR
from anon.coding import (
    CODERS,
    DRAFTING,
    LEVELS,
    PILOT,
    SCENARIOS,
    SEED,
    codebook_codes,
    human_sample,
    is_started,
    make_design,
    reading_order,
    turns,
    write_sheet,
)
from anon.data.dialogpii import load_dialogpii

CODEBOOK = DATA_DIR.parent / "docs" / "codebook.md"
SPLIT = DATA_DIR / "splits" / "dialogpii_coding.json"
SAMPLE = DATA_DIR / "splits" / "dialogpii_human_sample.json"
SHEETS = DATA_DIR / "coding"


def load_levels(folder, design, originals) -> dict[tuple[str, str], str]:
    """{(doc_id, level): text} for the assigned versions, with their turns checked."""
    texts = {}
    for level in LEVELS:
        path = folder / level / "docs.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} not found; make the levels first (docs/HPC.md for L2)")
        with path.open(encoding="utf-8") as f:
            saved = {r["doc_id"]: r["text"] for r in map(json.loads, f)}
        for doc_id in (d["doc_id"] for d in design if d["level"] == level):
            if doc_id not in saved:
                raise SystemExit(f"{doc_id} is missing from {path}")
            before = [s for s, _ in turns(originals[doc_id])]
            after = [line.split(": ", 1)[0] for line in saved[doc_id].split("\n")]
            if before != after:
                raise SystemExit(f"{doc_id} at {level}: the turns no longer match the original")
            texts[doc_id, level] = saved[doc_id]
    return texts


def main() -> None:
    parser = argparse.ArgumentParser()
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--pilot", action="store_true", help="only the pilot sheets")
    part.add_argument("--sample", action="store_true", help="the human check on the AI coders")
    parser.add_argument("--levels", default="dialogpii_gliner_presidio_union_clean",
                        help="folder under results/levels")
    args = parser.parse_args()

    codes = codebook_codes(CODEBOOK)
    originals = {d.doc_id: d.text for d in load_dialogpii("EN", SCENARIOS)}
    design = make_design(list(originals))
    if args.pilot:
        folder = SHEETS / "pilot"
        sheets = {c: [(d, "original", originals[d]) for d in PILOT] for c in CODERS}
    elif args.sample:
        folder = SHEETS / "sample"
        sample = human_sample(list(originals))
        texts = load_levels(RESULTS_DIR / "levels" / args.levels, sample, originals)
        texts |= {(d, "original"): t for d, t in originals.items()}
        sheets = {}
        for c in CODERS:
            order = random.Random(f"{SEED}-sample-{c}").sample(sample, len(sample))
            forms = [(d["doc_id"], d["level"] if d["anonymised"] == c else "original")
                     for d in order]
            sheets[c] = [(*key, texts[key]) for key in forms]
    else:
        folder = SHEETS
        texts = load_levels(RESULTS_DIR / "levels" / args.levels, design, originals)
        texts |= {(d, "original"): t for d, t in originals.items()}
        sheets = {c: [(d, form, texts[d, form]) for d, form in reading_order(design, c)]
                  for c in CODERS}

    started = [c for c in CODERS
               if (folder / f"{c}.xlsx").exists() and is_started(folder / f"{c}.xlsx")]
    if started:
        raise SystemExit(f"{folder}: {', '.join(started)} already started; nothing written")

    if args.sample:
        SAMPLE.write_text(json.dumps({"seed": SEED, "sample": sample}, indent=1) + "\n",
                          encoding="utf-8", newline="\n")
    SPLIT.write_text(json.dumps({
        "source": "DialogPII English, original dialogs; docs/codebook.md",
        "seed": SEED, "drafting": DRAFTING, "pilot": PILOT, "coding": design}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    keys = {}
    for coder, transcripts in sheets.items():
        keys[coder] = write_sheet(folder / f"{coder}.xlsx", transcripts, codes)
        n = sum(s == "Person2" for *_, text in transcripts for s, _ in turns(text))
        print(f"{folder / f'{coder}.xlsx'}: {len(transcripts)} transcripts, {n} turns to code")
    (folder / "manifest.json").write_text(
        json.dumps({"codes": codes, "sheets": keys}) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
