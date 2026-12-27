"""Does agreement with other detectors tell which LLM spans are right?

For every span of an LLM run, records its confidence score and whether each baseline
detector also marked an overlapping span, then reports how well each signal ranks
correct spans above wrong ones (AUROC). A span is correct when it overlaps a gold DIRECT
or QUASI mention of any annotator, so some "wrong" spans may be identifiers the annotators
left out. A combined score is fitted on dev_tune and evaluated on dev_calib.

Also counts the gold mentions no LLM span touches and how many of them each baseline
finds, with the number of extra spans that baseline would add for review.

    uv run python scripts/span_agreement.py
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from anon import RESULTS_DIR
from anon.data.tab import load_tab_dev_part

BASELINES = ["gliner_t0.3", "spacy_trf", "spacy_lg", "presidio_default"]
LLM_RUN = "llm_Qwen3.5-9B_v3_doc_filt"


def load_spans(part: str, run: str) -> dict[str, list[tuple[int, int]]]:
    path = RESULTS_DIR / "runs" / f"tab_{part}_{run}" / "spans.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw


def overlaps(s: int, e: int, spans) -> bool:
    return any(a < e and s < b for a, b, *_ in spans)


def auroc(scores, labels) -> float:
    """Probability that a random correct span outranks a random wrong one (ties count half)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = labels.sum(), (~labels).sum()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def features(part: str):
    docs = {d.doc_id: d for d in load_tab_dev_part(part)}
    llm = load_spans(part, LLM_RUN)
    base = {b: load_spans(part, b) for b in BASELINES}
    rows, missed = [], []
    for doc_id, doc in docs.items():
        gold = [(m["start_offset"], m["end_offset"], m["identifier_type"])
                for ann in doc.annotations.values() for m in ann["entity_mentions"]
                if m["identifier_type"] in ("DIRECT", "QUASI")]
        spans = llm[doc_id]
        for s, e, label, ident, score, doc_wide in spans:
            rows.append({
                "score": float("nan") if score is None else score,
                "doc_wide": bool(doc_wide),
                "agree": [overlaps(s, e, base[b][doc_id]) for b in BASELINES],
                "correct": overlaps(s, e, gold),
            })
        # gold mentions (unique offsets over annotators) that no LLM span touches
        for gs, ge, ident in {(a, b, c) for a, b, c in gold}:
            if not overlaps(gs, ge, spans):
                missed.append({"ident": ident, "text": doc.text[gs:ge],
                               "found": [overlaps(gs, ge, base[b][doc_id]) for b in BASELINES]})
    extra = {b: sum(not overlaps(s, e, llm[d]) for d in docs for s, e, *_ in base[b][d])
             for b in BASELINES}
    return rows, missed, extra


def design(rows) -> np.ndarray:
    def logit(p):
        p = min(max(p if not math.isnan(p) else 0.5, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))
    return np.array([[1.0, logit(r["score"]), float(r["doc_wide"]), *map(float, r["agree"])]
                     for r in rows])


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, steps: int = 3000) -> np.ndarray:
    w = np.zeros(x.shape[1])
    for _ in range(steps):  # plain gradient descent; few features, convex
        p = 1 / (1 + np.exp(-x @ w))
        w -= 0.5 * (x.T @ (p - y) / len(y) + l2 * w)
    return w


def report(name: str, rows, w) -> None:
    y = np.array([r["correct"] for r in rows])
    n_agree = np.array([sum(r["agree"]) for r in rows])
    p = np.array([r["score"] for r in rows])
    print(f"\n== {name}: {len(rows)} LLM spans, {y.mean():.1%} correct")
    print(f"  AUROC p_first                  {auroc(np.nan_to_num(p, nan=0.5), y):.3f}")
    for b, col in zip(BASELINES, np.array([r["agree"] for r in rows]).T):
        print(f"  AUROC agrees with {b:<16} {auroc(col, y):.3f}   "
              f"(agree: {y[col].mean():.1%} correct of {col.mean():.0%}; "
              f"not: {y[~col].mean():.1%})")
    print(f"  AUROC number of baselines      {auroc(n_agree, y):.3f}")
    print(f"  AUROC baselines, then p_first  {auroc(n_agree + np.nan_to_num(p, nan=0.5) / 2, y):.3f}")
    print(f"  AUROC logistic (fit dev_tune)  {auroc(design(rows) @ w, y):.3f}")
    for k in range(len(BASELINES) + 1):
        m = n_agree == k
        if m.any():
            print(f"    {k} baselines agree: {m.mean():5.1%} of spans, {y[m].mean():.1%} correct")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    tune_rows, _, _ = features("dev_tune")
    calib_rows, missed, extra = features("dev_calib")
    x, y = design(tune_rows), np.array([r["correct"] for r in tune_rows], float)
    w = fit_logistic(x, y)
    print("logistic weights (bias, logit p_first, doc-wide, " + ", ".join(BASELINES) + "):")
    print("  " + " ".join(f"{v:+.2f}" for v in w))
    report("dev_tune (fitted here)", tune_rows, w)
    report("dev_calib (held out)", calib_rows, w)

    print("\n== dev_calib gold mentions no LLM span touches (unique offsets)")
    for ident in ("DIRECT", "QUASI"):
        ms = [m for m in missed if m["ident"] == ident]
        print(f"  {ident}: {len(ms)}")
        for b, col in zip(BASELINES, np.array([m["found"] for m in ms]).T if ms else []):
            print(f"    found by {b:<16} {int(col.sum()):4d}   (adds {extra[b]} spans the LLM "
                  "did not mark)")
    direct = [m for m in missed if m["ident"] == "DIRECT"]
    print("  DIRECT examples:", sorted({m["text"] for m in direct})[:15])


if __name__ == "__main__":
    main()
