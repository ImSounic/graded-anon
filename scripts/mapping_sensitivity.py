"""How far do DialogPII's numbers move under defensible changes to its annotation choices?

DialogPII ships 19 fine entity types, no DIRECT/QUASI split and no statement of which
types are identifying. `anon.data.dialogpii` makes three choices that TAB's metrics need
and DialogPII does not provide, and every DialogPII number in this project rests on them:

1. which fine types count as an identifier at all,
2. which of those are DIRECT rather than QUASI,
3. how the 19 fine types fold into TAB's 8 coarse types.

(3) only moves the per-type recall breakdown, so it is not varied here. (2) moves ER_di and
ER_qi but not the routing base risk, because the routing loss counts every annotated
mention whichever side of the split it is on -- which is worth showing rather than
asserting, so it is reported below. (1) moves everything, and it is the one with no
obviously right answer: DialogPII annotates PROFESSION ("consultant") and
PERSON_SOCIAL_RELATION ("friend"), which TAB would mostly mark NO_MASK.

    uv run python scripts/mapping_sensitivity.py

Reports, per variant, the gold count, the routing base risk, and the share of gold each
detector proposes. A result that survives every variant can be stated plainly; one that
does not has to be reported with the choice attached.
"""

from __future__ import annotations

import json

from anon import RESULTS_DIR
from anon.data.dialogpii import DIRECT_TYPES, load_dialogpii
from anon.data.tab import load_tab_dev_part
from anon.routing.candidates import BASELINES, candidates_from
from anon.routing.evaluate import detector_floor, doc_arrays
from anon.routing.scoring import apply_scores

# Which fine types count as an identifier at all. The first is what the project uses now.
GOLD_VARIANTS = {
    "as-published": set(),
    "no-roles": {"PROFESSION", "PERSON_SOCIAL_RELATION"},
    "no-roles-no-misc": {"PROFESSION", "PERSON_SOCIAL_RELATION", "MISC", "PRODUCT",
                         "QUANTITY"},
    "names-and-codes": {"PROFESSION", "PERSON_SOCIAL_RELATION", "MISC", "PRODUCT",
                        "QUANTITY", "DATETIME", "DATETIME_AGE", "ORG", "LOC_CITY",
                        "LOC_COUNTRY", "LOC_OTHER"},
}

# Which gold types are DIRECT. Should move ER_di / ER_qi and leave the base risk alone.
SPLIT_VARIANTS = {
    "as-published": set(DIRECT_TYPES),
    "narrow (no address parts)": {"PERSON", "PERSON_EMAIL", "CODE", "CODE_PHONE",
                                  "CODE_URL"},
    "wide (add city and org)": set(DIRECT_TYPES) | {"LOC_CITY", "ORG"},
    "person only": {"PERSON"},
}


# TAB makes the same decision explicitly and ships it: 4,495 of the 14,594 annotated
# mentions in dev_calib are NO_MASK, which its own annotators judged not to need masking,
# and 428 QUASI mentions are DEM (profession, nationality) -- the category DialogPII's
# PROFESSION and PERSON_SOCIAL_RELATION fall into. Moving those in and out of gold is the
# same manipulation as on DialogPII, but using the benchmark's labels rather than ours, so
# nobody can object that the variants are of our own making.
TAB_VARIANTS = {
    # (coarse entity types dropped from gold, whether NO_MASK counts as gold)
    "as-published": (set(), False),
    "no-dem": ({"DEM"}, False),
    "no-dem-no-misc": ({"DEM", "MISC", "QUANTITY"}, False),
    "names-and-codes": ({"DEM", "MISC", "QUANTITY", "DATETIME", "ORG", "LOC"}, False),
    "risk-averse (+NO_MASK)": (set(), True),
}


def agreement_over_baselines(unit) -> float:
    return len(unit.detectors & set(BASELINES)) / len(BASELINES)


def prepared(drop: set[str], direct: set[str] | None = None):
    """DialogPII candidates with `drop` removed from gold, and an optional new split."""
    docs = load_dialogpii()
    for doc in docs:
        for ann in doc.annotations.values():
            kept = [m for m in ann["entity_mentions"]
                    if m.get("dialogpii_type") not in drop]
            if direct is not None:
                for m in kept:
                    m["identifier_type"] = ("DIRECT" if m.get("dialogpii_type") in direct
                                            else "QUASI")
            ann["entity_mentions"] = kept
    cands = candidates_from(docs, "dialogpii", detectors=BASELINES)
    apply_scores(cands, agreement_over_baselines)
    return docs, cands


def coverage(cands, n_gold: int) -> dict[str, float]:
    """Share of gold mentions each detector proposes any part of, on its own."""
    out = {}
    for d in BASELINES:
        hit = 0
        for c in cands:
            spans = [u for u in c.units if d in u.detectors]
            hit += sum(any(u.start < g.end and g.start < u.end for u in spans)
                       for g in c.gold)
        out[d] = hit / n_gold if n_gold else 0.0
    return out


def prepared_tab(drop_types: set[str], keep_no_mask: bool):
    """TAB dev_calib candidates with coarse types dropped and NO_MASK optionally gold."""
    docs = load_tab_dev_part("dev_calib")
    for doc in docs:
        for ann in doc.annotations.values():
            kept = []
            for m in ann["entity_mentions"]:
                if m["entity_type"] in drop_types:
                    continue
                if m["identifier_type"] == "NO_MASK":
                    if not keep_no_mask:
                        continue
                    # gold_mentions() only reads DIRECT/QUASI, so promote it to be counted
                    m = {**m, "identifier_type": "QUASI"}
                kept.append(m)
            ann["entity_mentions"] = kept
    cands = candidates_from(docs, "tab_dev_calib", detectors=BASELINES)
    apply_scores(cands, agreement_over_baselines)
    return cands


def report(title, variants, build, rows):
    print(title)
    head = (f"{'variant':<24}{'gold':>7}{'base risk':>11}"
            + "".join(f"{d.split('_')[0][:9]:>11}" for d in BASELINES))
    print(head)
    print("-" * len(head))
    for name, arg in variants.items():
        cands = build(arg)
        n_gold = sum(len(c.gold) for c in cands)
        mu = detector_floor([doc_arrays(c) for c in cands])
        cov = coverage(cands, n_gold)
        best = max(cov, key=cov.get)
        rows.append({"kind": title.split(".")[0], "variant": name, "n_gold": n_gold,
                     "base_risk": mu, "coverage": cov, "best_detector": best})
        print(f"{name:<24}{n_gold:>7}{mu:>11.3f}"
              + "".join(f"{cov[d]:>11.3f}" for d in BASELINES))
    print()


def main() -> None:
    rows = []
    print("1. WHICH FINE TYPES COUNT AS GOLD")
    head = (f"{'variant':<20}{'gold':>7}{'base risk':>11}"
            + "".join(f"{d.split('_')[0][:9]:>11}" for d in BASELINES))
    print(head)
    print("-" * len(head))
    for name, drop in GOLD_VARIANTS.items():
        _, cands = prepared(drop)
        n_gold = sum(len(c.gold) for c in cands)
        mu = detector_floor([doc_arrays(c) for c in cands])
        cov = coverage(cands, n_gold)
        rows.append({"kind": "gold", "variant": name, "dropped": sorted(drop),
                     "n_gold": n_gold, "base_risk": mu, "coverage": cov})
        print(f"{name:<20}{n_gold:>7}{mu:>11.3f}"
              + "".join(f"{cov[d]:>11.3f}" for d in BASELINES))
    print("\n  base risk = share of gold mentions no detector proposed. An alpha below it")
    print("  cannot be certified at any review budget, so this number decides which")
    print("  privacy guarantees are purchasable on this corpus at all.")

    print("\n\n2. WHICH GOLD TYPES ARE DIRECT")
    head2 = f"{'variant':<28}{'direct':>8}{'quasi':>8}{'base risk':>11}"
    print(head2)
    print("-" * len(head2))
    for name, direct in SPLIT_VARIANTS.items():
        docs, cands = prepared(set(), direct)
        n_direct = sum(1 for doc in docs for ann in doc.annotations.values()
                       for m in ann["entity_mentions"]
                       if m["identifier_type"] == "DIRECT")
        n_quasi = sum(1 for doc in docs for ann in doc.annotations.values()
                      for m in ann["entity_mentions"]
                      if m["identifier_type"] == "QUASI")
        mu = detector_floor([doc_arrays(c) for c in cands])
        rows.append({"kind": "split", "variant": name, "direct_types": sorted(direct),
                     "n_direct": n_direct, "n_quasi": n_quasi, "base_risk": mu})
        print(f"{name:<28}{n_direct:>8}{n_quasi:>8}{mu:>11.3f}")
    print("\n  The split moves what counts as ER_di rather than ER_qi; it does not move the")
    print("  base risk, because routing must catch every annotated mention either way.")

    print("\n\n3. THE SAME MANIPULATION ON TAB, USING TAB'S OWN LABELS")
    report("3. TAB dev_calib", TAB_VARIANTS,
           lambda arg: prepared_tab(arg[0], arg[1]), rows)
    print("  no-dem drops TAB's demographic entities (profession, nationality): the same")
    print("  category as DialogPII's PROFESSION. risk-averse counts NO_MASK as gold too,")
    print("  which is what a reviewer unwilling to trust the annotators would do.")

    out = RESULTS_DIR / "routing" / "mapping_sensitivity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"detectors": list(BASELINES), "rows": rows}, indent=1),
                   encoding="utf-8", newline="\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
