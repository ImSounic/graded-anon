"""H2b with AI coders: does a text keep its themes when it is anonymised?

    uv run python scripts/ai_coding_agreement.py results/coding/practice_* --practice
    uv run python scripts/ai_coding_agreement.py results/coding/main_*
    uv run python scripts/ai_coding_agreement.py results/coding/main_* --human

`--practice` decides which models take part. The main run compares the levels. `--human`
checks the models against the three people on the six sample transcripts. All the limits
below were fixed before any AI coding (DECISIONS 2026-12-27).

Main number: kappa between one model on the original and another model on the anonymised
text, averaged over the ordered pairs of models, minus the ceiling: the same models, both
on the original. Every level holds the same transcripts, so one bootstrap over transcripts
serves all of them.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations, pairwise, permutations
from pathlib import Path

import numpy as np

from anon import DATA_DIR, RESULTS_DIR
from anon.coding import CODERS, LEVELS, bootstrap, decisions, kappa, pooled_kappa, read_sheet

CLOSE = 0.10  # for "L2 stays close to the ceiling" and for a model as a stand-in
MIN_CEILING = 0.40  # below this, coders agree too little for "minus ceiling" to mean anything
MIN_MODEL = 0.30  # practice: a model's mean kappa with the others
MAX_UNREADABLE = 0.05  # share of a model's answers, at any form
SHEETS = DATA_DIR / "coding" / "sample"

Coding = dict[tuple[str, str], dict[int, set[str] | None]]  # (doc, form) -> turn -> codes


def outcome_file() -> Path:
    return RESULTS_DIR / "coding" / "models.json"


def load_runs(folders: list[Path], part: str) -> list[dict]:
    """The runs, checked to be different models with one codebook and the same texts.

    For the main run, also that they are the models that practice let through.
    """
    runs = [json.loads((f / "codings.json").read_text(encoding="utf-8")) for f in folders]
    for what in ("codes", "instructions_sha1", "digests", "part"):
        if len({json.dumps(r[what], sort_keys=True) for r in runs}) != 1:
            raise SystemExit(f"the runs differ in {what}; compare runs of one codebook and corpus")
    if len({r["model"] for r in runs}) != len(runs) or len(runs) < 2:
        raise SystemExit("give one folder each for two or more different models")
    if runs[0]["part"] != part:
        raise SystemExit(f"these are {runs[0]['part']} runs, expected {part}")
    if part == "main":
        if not outcome_file().exists():
            raise SystemExit("run this with --practice first: it decides which models take part")
        outcome = json.loads(outcome_file().read_text(encoding="utf-8"))
        if outcome["instructions_sha1"] != runs[0]["instructions_sha1"]:
            raise SystemExit("practice was run with another codebook or prompt; run it again")
        if {r["model"] for r in runs} != set(outcome["take_part"]):
            raise SystemExit("give the runs of exactly the models that passed practice: "
                             + ", ".join(outcome["take_part"]))
    return runs


def as_codings(runs: list[dict]) -> dict[str, Coding]:
    return {r["coder"]: {(d, form): {int(n): None if c is None else set(c) for n, c in t.items()}
                         for form, docs in r["codings"].items() for d, t in docs.items()}
            for r in runs}


def unreadable(coded: dict[str, Coding]) -> dict[tuple[str, str], float]:
    """(coder, form) -> share of turns without a usable answer."""
    out = {}
    for name, c in coded.items():
        for form in dict.fromkeys(f for _, f in c):
            found = [t for (_, f), doc in c.items() if f == form for t in doc.values()]
            out[name, form] = sum(t is None for t in found) / len(found)
    return out


def check_readable(coded: dict[str, Coding]) -> None:
    failed = unreadable(coded)
    if max(failed.values()) > MAX_UNREADABLE:
        raise SystemExit("too many answers are missing or unreadable:\n" + "\n".join(
            f"  {name} at {form}: {share:.1%}" for (name, form), share in failed.items() if share))


def drop_unreadable(coded: dict[str, Coding]) -> int:
    """Leave a turn out for everyone, in every form, if any answer to it was unreadable."""
    bad = {(d, n) for c in coded.values() for (d, _), t in c.items()
           for n, found in t.items() if found is None}
    for c in coded.values():
        for (d, _), t in c.items():
            for n in [n for n in t if (d, n) in bad]:
                del t[n]
    return len(bad)


def counts(a: Coding, b: Coding, form_a: str, form_b: str, docs: list[str], codes: list[str],
           only: dict[str, list[int]] | None = None) -> np.ndarray:
    """Decision counts per transcript; `only` keeps the given turns of each."""
    def rows(c: Coding, d: str, form: str) -> dict:
        return {n: t for n, t in c[d, form].items() if only is None or n in only[d]}
    return np.stack([decisions(rows(a, d, form_a), rows(b, d, form_b), codes) for d in docs])


def mean_kappa(rows: list[np.ndarray]) -> tuple[float, np.ndarray]:
    """Mean over coder pairs of the pooled kappa, and its bootstrap samples."""
    samples = bootstrap(dict(enumerate(rows)))  # one resample of transcripts for all pairs
    return float(np.mean([pooled_kappa(r) for r in rows])), np.mean(list(samples.values()), axis=0)


def number(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:.2f}"


def interval(samples: np.ndarray) -> str:
    if np.isnan(samples).all():
        return "n/a"
    low, high = np.nanpercentile(samples, [2.5, 97.5])
    return f"{low:.2f} to {high:.2f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])


def drops(coded: dict[str, Coding], docs: list[str], codes: list[str], levels=LEVELS,
          only: dict[str, list[int]] | None = None) -> dict:
    """The ceiling, and per level: kappa between different models, and that minus the ceiling."""
    ceiling, ceiling_b = mean_kappa([counts(a, b, "original", "original", docs, codes, only)
                                     for a, b in combinations(coded.values(), 2)])
    out = {"ceiling": (ceiling, ceiling_b)}
    for level in levels:
        k, b = mean_kappa([counts(x, y, "original", level, docs, codes, only)
                           for x, y in permutations(coded.values(), 2)])
        out[level] = (k, b, k - ceiling, b - ceiling_b)
    return out


def level_rows(result: dict) -> list[list[str]]:
    return [[level, number(k), interval(b), f"{d:+.2f}", interval(db),
             f"{k / result['ceiling'][0]:.0%}" if result["ceiling"][0] > 0 else "n/a"]
            for level, (k, b, d, db) in ((x, result[x]) for x in LEVELS)]


def verdict(result: dict) -> str:
    """The sentence about L2, which is only drawn when the ceiling allows it."""
    if not result["ceiling"][0] >= MIN_CEILING:
        return (f"**Not testable:** the ceiling is {number(result['ceiling'][0])}, below the "
                f"{MIN_CEILING:.2f} fixed beforehand. The AI coders agree too little on the "
                "originals for a drop to show.")
    low = np.nanpercentile(result["L2"][3], 2.5)
    near = low > -CLOSE
    return (f"L2 {'stays' if near else 'is not shown to stay'} close to the ceiling: its "
            f"interval {'lies' if near else 'does not lie'} above -{CLOSE:.2f}.")


def used(coded: dict[str, Coding], code: str) -> str:
    return " / ".join(str(sum(code in (t or ()) for (_, f), doc in c.items() if f == "original"
                              for t in doc.values())) for c in coded.values())


def select(readable: list[str], pair: dict[frozenset, float]) -> tuple[list[str], dict[str, float]]:
    """(the models that take part, the mean kappa on which each was judged).

    The weakest model goes first and the rest are judged again without it, so that one bad
    model cannot take the good ones down with it.
    """
    left, judged = list(readable), {}
    while len(left) > 1:
        # An undefined kappa (neither model marked anything) is no sign of agreement: 0.
        mean = {m: float(np.mean([np.nan_to_num(pair[frozenset((m, o))]) for o in left if o != m]))
                for m in left}
        judged |= mean
        worst = min(left, key=mean.get)
        if mean[worst] >= MIN_MODEL:
            return left, judged
        left.remove(worst)
    return [], judged  # one model alone has nobody to agree with


def practice(folders: list[Path]) -> str:
    runs = load_runs(folders, "practice")
    codes, coded = runs[0]["codes"], as_codings(runs)
    failed = {name: share for (name, _), share in unreadable(coded).items()}
    marks = {name: [t for doc in c.values() for t in doc.values() if t is not None]
             for name, c in coded.items()}
    readable = [name for name in coded if failed[name] <= MAX_UNREADABLE]
    good = {name: coded[name] for name in readable}
    drop_unreadable(good)  # only now, so that a broken model costs the others no turns
    docs = sorted(d for d, _ in next(iter(coded.values())))
    pair = {frozenset(p): float(pooled_kappa(counts(good[p[0]], good[p[1]], "original", "original",
                                                    docs, codes))) for p in combinations(good, 2)}
    chosen, judged = select(readable, pair)
    outcome_file().parent.mkdir(parents=True, exist_ok=True)
    outcome_file().write_text(json.dumps({
        "instructions_sha1": runs[0]["instructions_sha1"],
        "take_part": [r["model"] for r in runs if r["coder"] in chosen]}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    rows = [[name, f"{failed[name]:.1%}",
             f"{sum(map(len, m)) / len(m):.2f}" if m else "n/a",
             f"{sum(not t for t in m) / len(m):.0%}" if m else "n/a",
             number(judged.get(name, np.nan)), "yes" if name in chosen else "**no**"]
            for name, m in marks.items()]
    return "\n".join([
        "# AI coders on the practice transcripts", "",
        (f"{len(docs)} drafting transcripts, originals only. A model with more than "
         f"{MAX_UNREADABLE:.0%} unreadable answers is left out. Then, as long as the weakest "
         f"model's mean kappa with the others is below {MIN_MODEL:.2f}, that model is left out and "
         "the rest are judged again."), "",
        *([] if chosen else ["**Fewer than two models are left, so H2b is not testable.**", ""]),
        table(["Coder", "Unreadable", "Codes per turn", "Turns without a code",
               "Kappa with the others", "Takes part"], rows), "",
        table(["Pair", "Kappa"], [[", ".join(sorted(p)), number(k)] for p, k in pair.items()]), "",
        table(["Code", f"Times used ({' / '.join(coded)})"], [[c, used(coded, c)] for c in codes]), ""])


def main_study(folders: list[Path]) -> str:
    runs = load_runs(folders, "main")
    codes, coded = runs[0]["codes"], as_codings(runs)
    check_readable(coded)
    left_out = drop_unreadable(coded)
    first = next(iter(coded.values()))
    docs = sorted({d for d, _ in first})
    n = sum(len(first[d, "original"]) for d in docs)
    result = drops(coded, docs, codes)
    ceiling, ceiling_b = result["ceiling"]
    header = ["Level", "Kappa", "95% interval", "Minus ceiling", "95% interval", "Share of ceiling"]
    lines = [
        "# Coding agreement per level, AI coders (RQ2, usefulness)", "",
        (f"AI coders: {', '.join(coded)}. {len(docs)} transcripts, {n} participant turns, all at "
        f"every level; {left_out} turns left out because an answer was unreadable."), "",
        ("These numbers are about AI coders. Whether they say anything about people is decided by "
        "the check in `ai_coding_human_check.md`."), "",
        ("Kappa between one model on the original and another on the anonymised text, averaged "
        "over the pairs. Ceiling: the same models, both on the original. Intervals are 95% "
        "bootstrap intervals over transcripts; they do not cover the choice of models."), "",
        f"Ceiling: {number(ceiling)} ({interval(ceiling_b)}).", "",
        table(header, level_rows(result)), "",
        ("With a lower ceiling the same loss gives a smaller \"minus ceiling\", so read it next to the "
         "share of the ceiling that is left."), "",
        "## H2b: does agreement fall from level to level?", "", verdict(result), "",
        table(["Levels", "Difference", "95% interval"],
              [[f"{a} - {b}", f"{result[a][2] - result[b][2]:+.2f}",
                interval(result[a][3] - result[b][3])] for a, b in pairwise(LEVELS)]), "",
        "## Changed turns only", "",
        ("Turns whose own words are the same as in the original dilute the drop. Here each level is "
        "compared with the ceiling on the turns it changed."), ""]
    rows = []
    for level in LEVELS:
        only = {d: runs[0]["changed"][f"{d} {level}"] for d in docs}
        some = drops(coded, docs, codes, [level], only)
        m = sum(t in only[d] for d in docs for t in first[d, "original"])
        rows.append([level, f"{m} ({m / n:.0%})", number(some["ceiling"][0]),
                     f"{some[level][2]:+.2f}", interval(some[level][3])])
    lines += [table(["Level", "Changed turns", "Ceiling", "Minus ceiling", "95% interval"], rows), "",
              "## Per pair of models", "",
              table(["Original by", "Anonymised by", "Ceiling", *LEVELS],
                    [[a, b, *(number(float(pooled_kappa(counts(coded[a], coded[b], "original", form,
                                                               docs, codes))))
                              for form in ("original", *LEVELS))]
                     for a, b in permutations(coded, 2)]), "",
              "## Each model against itself", "",
              ("The same model on the original and on the anonymised text; 1.00 means that no code "
              "changed. A request also holds the conversation so far, so an unchanged turn can "
              "still get other codes."), "",
              table(["Coder", *LEVELS],
                    [[name, *(f"{number(k)} ({interval(b)})" for k, b in
                              (mean_kappa([counts(c, c, "original", level, docs, codes)])
                               for level in LEVELS))] for name, c in coded.items()]), ""]
    others = {name: c for name, c in coded.items() if "qwen" not in name.lower()}
    if 2 <= len(others) < len(coded):
        without = drops(others, docs, codes)
        lines += ["## Without Qwen", "",
                  "Qwen also wrote the L2 texts. This rests on fewer pairs of models.", "",
                  f"Ceiling: {number(without['ceiling'][0])}. {verdict(without)}", "",
                  table(header, level_rows(without)), ""]

    def per_code(form: str, pairs) -> np.ndarray:
        return np.mean([kappa(counts(a, b, "original", form, docs, codes).sum(axis=0))
                        for a, b in pairs(coded.values(), 2)], axis=0)
    columns = [per_code("original", combinations), *(per_code(x, permutations) for x in LEVELS)]
    lines += ["## Per code", "",
              "n/a: for some pair neither model used the code. Rare codes give an unstable kappa.", "",
              table(["Code", "Ceiling", *LEVELS, f"Times used on originals ({' / '.join(coded)})"],
                    [[c, *(number(k[i]) for k in columns), used(coded, c)]
                     for i, c in enumerate(codes)]), ""]
    return "\n".join(lines)


def human_check(folders: list[Path]) -> str:
    runs = load_runs(folders, "main")
    codes, coded = runs[0]["codes"], as_codings(runs)
    check_readable(coded)
    manifest = json.loads((SHEETS / "manifest.json").read_text(encoding="utf-8"))
    if manifest["codes"] != codes:
        raise SystemExit("people and models used different codes")
    people, problems = {}, []
    for coder in CODERS:
        key = manifest["sheets"][coder]
        problems += [f"{k['doc_id']} {k['form']}: people and models had different texts"
                     for k in key if runs[0]["digests"].get(f"{k['doc_id']} {k['form']}") != k["digest"]]
        people[coder], found = read_sheet(SHEETS / f"{coder}.xlsx", codes, key)
        problems += [f"{coder}: {p}" for p in found]
    if problems:
        raise SystemExit("\n".join(problems[:40]) + f"\n{len(problems)} problems; fix them first")
    docs = sorted({d for c in people.values() for d, _ in c})
    # The two people on the original of a transcript, and the one on L2.
    first, second = ({(d, "original"): [c[d, "original"] for c in people.values()
                                        if (d, "original") in c][i] for d in docs} for i in (0, 1))
    at_l2 = {(d, "L2"): next(c[d, "L2"] for c in people.values() if (d, "L2") in c) for d in docs}
    models = {m: {k: t for k, t in c.items() if k[0] in docs} for m, c in coded.items()}
    left_out = drop_unreadable({"1": first, "2": second, "3": at_l2, **models})

    def both(other: Coding, form: str) -> np.ndarray:
        """The two people on the originals, each against `other`, counted together."""
        return sum(counts(p, other, "original", form, docs, codes) for p in (first, second))
    # Counted in both directions, because who comes first is only the order of the names.
    ours, ours_b = mean_kappa([counts(first, second, "original", "original", docs, codes)
                               + counts(second, first, "original", "original", docs, codes)])
    rows = []
    for name, c in models.items():
        k, b = mean_kappa([both(c, "original")])
        ok = ours >= MIN_CEILING and k - ours >= -CLOSE
        rows.append([name, number(k), f"{k - ours:+.2f}", interval(b - ours_b), "yes" if ok else "**no**"])
    people_l2, people_l2_b = mean_kappa([both(at_l2, "L2")])
    ai = drops(models, docs, codes, ["L2"])
    return "\n".join([
        "# AI coders against people (RQ2, usefulness)", "",
        (f"{len(docs)} transcripts, each coded as original by two people and at L2 by the third; "
        f"{left_out} turns left out. Six transcripts are a check, not proof. Intervals are 95% "
        "bootstrap intervals over transcripts and tend to be too narrow with so few."), "",
        "## Do the models code like people?", "",
        f"Kappa between two people on the originals: {number(ours)} ({interval(ours_b)})."
        + ("" if ours >= MIN_CEILING else f" That is below {MIN_CEILING:.2f}, so no model can "
           "count as a stand-in: people agree too little to compare with."), "",
        table(["Coder", "Kappa with people", "Minus people's own", "95% interval",
               f"Stand-in (limit -{CLOSE:.2f})"], rows), "",
        ("If a model is not a stand-in, H2b is a finding about models only. In simulations with six "
        "transcripts, a model slightly over the limit still passed about one time in three."), "",
        "## Does L2 cost agreement?", "",
        table(["Coders", "Original", "Original against L2", "Difference", "95% interval"],
              [["people", number(ours), number(people_l2), f"{people_l2 - ours:+.2f}",
                interval(people_l2_b - ours_b)],
               ["AI coders", number(ai["ceiling"][0]), number(ai["L2"][0]), f"{ai['L2'][2]:+.2f}",
                interval(ai["L2"][3])]]), ""])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+", help="results/coding/<part>_<model>")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--practice", action="store_true", help="which models take part")
    what.add_argument("--human", action="store_true", help="the check against people")
    args = parser.parse_args()
    make, name = ((practice, "practice") if args.practice else
                  (human_check, "human_check") if args.human else (main_study, "agreement"))
    text = make(args.folders)
    out = RESULTS_DIR / "tables" / f"ai_coding_{name}.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text + f"\nwrote {out}")


if __name__ == "__main__":
    main()
