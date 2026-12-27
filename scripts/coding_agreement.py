"""Agreement between the thematic codings (RQ2, usefulness; H2b).

    uv run python scripts/coding_agreement.py --pilot
    uv run python scripts/coding_agreement.py

The pilot gives kappa per code for each pair of coders, to improve the codebook. The main
run compares, for every level, the anonymised coding with the original coding on the same
ten transcripts, next to the ceiling: two people coding those ten originals. Levels hold
different transcripts, so read "minus ceiling", not kappa alone. H2b is read from two
things fixed before the coding (DECISIONS 2026-12-27): the differences L1 - L2 and L2 - L3
in "minus ceiling", and whether L2 is within CLOSE of its ceiling.

The main number is Cohen's kappa pooled over every turn-and-code decision. Intervals are
95% bootstrap intervals over transcripts.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations, pairwise

import numpy as np

from anon import DATA_DIR, RESULTS_DIR
from anon.coding import (
    CODERS,
    LEVELS,
    PILOT,
    SEED,
    bootstrap,
    decisions,
    kappa,
    pooled_kappa,
    read_sheet,
)

SPLIT = DATA_DIR / "splits" / "dialogpii_coding.json"
SHEETS = DATA_DIR / "coding"
CLOSE = 0.10  # "L2 stays close to the ceiling": the interval lies above -CLOSE


def number(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:.2f}"


def interval(samples: np.ndarray) -> str:
    """Resamples in which kappa is undefined are left out."""
    if np.isnan(samples).all():
        return "n/a"
    low, high = np.nanpercentile(samples, [2.5, 97.5])
    return f"{low:.2f} to {high:.2f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]]
    return "\n".join(lines)


def load(folder) -> tuple[list[str], dict[str, dict]]:
    """(the codes the sheets were made with, each coder's codings)"""
    if not (folder / "manifest.json").exists():
        raise SystemExit(f"{folder / 'manifest.json'} not found; run make_coding_sheets.py")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    codes = manifest["codes"]
    coded, problems = {}, []
    for coder in CODERS:
        path = folder / f"{coder}.xlsx"
        if not path.exists():
            raise SystemExit(f"{path} not found")
        coded[coder], found = read_sheet(path, codes, manifest["sheets"][coder])
        problems += [f"{coder}: {p}" for p in found]
    if problems:
        print("\n".join(problems[:40]))
        raise SystemExit(f"{len(problems)} problems in the sheets; fix them first")
    return codes, coded


def pilot() -> str:
    codes, coded = load(SHEETS / "pilot")
    pairs = {f"{a}, {b}": np.stack([decisions(coded[a][d, "original"], coded[b][d, "original"],
                                             codes) for d in PILOT])
             for a, b in combinations(CODERS, 2)}
    rows = [[code, *(number(kappa(c.sum(axis=0))[i]) for c in pairs.values()),
             " / ".join(str(sum(code in t for d in PILOT for t in coded[c][d, "original"].values()))
                        for c in CODERS)]
            for i, code in enumerate(codes)]
    rows.append(["**all**", *(number(pooled_kappa(c)) for c in pairs.values()), ""])
    return table(["Code", *pairs, f"times used ({' / '.join(CODERS)})"], rows)


def main_study() -> str:
    codes, coded = load(SHEETS)
    design = json.loads(SPLIT.read_text(encoding="utf-8"))["coding"]
    summary, per_code, drop, drops = [], {}, {}, {}
    everything = []
    for i, level in enumerate(LEVELS):
        docs = [d for d in design if d["level"] == level]
        original = [coded[d["original"]][d["doc_id"], "original"] for d in docs]
        second = [coded[d["second"]][d["doc_id"], "original"] for d in docs]
        anonymised = [coded[d["anonymised"]][d["doc_id"], level] for d in docs]
        at = {"level": np.stack([decisions(o, x, codes)
                                 for o, x in zip(original, anonymised, strict=True)]),
              "ceiling": np.stack([decisions(o, x, codes)
                                   for o, x in zip(original, second, strict=True)])}
        everything.append(at["ceiling"])
        k = {name: float(pooled_kappa(v)) for name, v in at.items()}
        # Its own seed: the levels hold different transcripts, so they are drawn separately.
        b = bootstrap(at, seed=SEED + i)
        drop[level], drops[level] = k["level"] - k["ceiling"], b["level"] - b["ceiling"]
        summary.append([level, str(len(docs)), str(sum(map(len, original))),
                        number(k["level"]), interval(b["level"]),
                        number(k["ceiling"]), interval(b["ceiling"]),
                        f"{drop[level]:+.2f}", interval(drops[level])])
        per_code[level] = [kappa(at[name].sum(axis=0)) for name in ("level", "ceiling")]
    ceiling = np.concatenate(everything)
    overall = bootstrap({"ceiling": ceiling})["ceiling"]
    order = [[f"{a} - {b}", f"{drop[a] - drop[b]:+.2f}", interval(drops[a] - drops[b])]
             for a, b in pairwise(LEVELS)]
    low = np.nanpercentile(drops["L2"], 2.5)
    rows = [[code, *(number(k[i]) for level in LEVELS for k in per_code[level])]
            for i, code in enumerate(codes)]
    return "\n".join([
        "# Coding agreement per level (RQ2, usefulness)", "",
        "Cohen's kappa, pooled over every turn and code, between the coding of the original",
        "and the coding of the anonymised version. The ceiling is two people coding the same",
        "originals. Intervals are 95% bootstrap intervals over transcripts.", "",
        table(["Level", "Transcripts", "Turns", "Kappa", "95% interval", "Ceiling",
               "95% interval", "Minus ceiling", "95% interval"], summary), "",
        (f"Ceiling over all {len(ceiling)} transcripts: {number(float(pooled_kappa(ceiling)))} "
         f"({interval(overall)})."), "",
        "## H2b: does agreement fall from level to level?", "",
        "Difference in \"minus ceiling\". Above zero: the first level keeps more agreement.", "",
        table(["Levels", "Difference", "95% interval"], order), "",
        (f"L2 {'stays' if low > -CLOSE else 'is not shown to stay'} close to the ceiling: its "
         f"interval {'lies' if low > -CLOSE else 'does not lie'} above -{CLOSE:.2f}."), "",
        "With ten transcripts per level the intervals tend to be too narrow, and they do not",
        "cover that there are only three coders. Pooled kappa also gives some credit for",
        "knowing which codes are common, so the usual labels (\"substantial\") do not apply.", "",
        "## Per code", "",
        "Each level next to the ceiling on its own ten transcripts.",
        "n/a: neither coder, or both in every turn, used the code. Codes used rarely give an",
        "unstable kappa.", "",
        table(["Code", *(h for level in LEVELS for h in (level, f"{level} ceiling"))], rows), ""])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="the pilot sheets, per pair")
    args = parser.parse_args()
    if args.pilot:
        print(pilot())
        return
    text = main_study()
    out = RESULTS_DIR / "tables" / "coding_agreement.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text + f"\nwrote {out}")


if __name__ == "__main__":
    main()
