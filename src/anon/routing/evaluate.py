"""Calibration and routing measures for RQ1 (H1a–H1c)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anon.routing.candidates import DocCandidates, catch_scores
from anon.routing.crc import MissItem, OvermaskItem

# Which gold mentions the miss loss counts, and how much each weighs. A mention weighs the
# number of annotators who marked it with that identifier type, so the loss is the share of
# all annotators' identifier mentions that stay unmasked.
TARGETS = {
    "all": lambda g: g.n_direct + g.n_quasi,
    "direct": lambda g: g.n_direct,
}


@dataclass(frozen=True)
class DocArrays:
    """What routing needs from one scored document, as arrays."""

    miss: dict[str, MissItem]  # per target
    over: OvermaskItem
    scores: np.ndarray  # every unit's score
    correct: np.ndarray  # every unit: overlaps a gold mention


def doc_arrays(doc: DocCandidates) -> DocArrays:
    catch = np.array(catch_scores(doc), float)
    miss = {t: MissItem(catch, np.array([w(g) for g in doc.gold], float))
            for t, w in TARGETS.items()}
    scores = np.array([u.score for u in doc.units], float)
    correct = np.array([u.correct for u in doc.units], bool)
    return DocArrays(miss, OvermaskItem(scores[~correct]), scores, correct)


@dataclass(frozen=True)
class RoutingResult:
    miss_rate: float  # mean over documents of the weighted share of gold mentions missed
    miss_rate_pooled: float  # missed weight / total weight over all documents
    overmask_rate: float  # mean over documents of the share of wrong units auto-masked
    review_per_doc: float
    mask_per_doc: float
    keep_per_doc: float
    review_share: float  # reviewed units / all units


def evaluate_routing(docs: list[DocArrays], t_keep: float, t_mask: float,
                     target: str = "all") -> RoutingResult:
    """Route every unit (see `crc.route`) and measure the outcome with an ideal reviewer."""
    t_mask_eff = max(t_mask, t_keep)
    miss = np.array([d.miss[target].loss(t_keep) for d in docs])
    weight = np.array([d.miss[target].weight.sum() for d in docs])
    over = np.array([d.over.loss(t_mask_eff) for d in docs])
    s = np.concatenate([d.scores for d in docs]) if docs else np.zeros(0)
    keep = int((s < t_keep).sum())
    mask = int((s >= t_mask_eff).sum())
    review = len(s) - keep - mask
    n = len(docs)
    return RoutingResult(
        float(miss.mean()), float((miss * weight).sum() / weight.sum()) if weight.sum() else 0.0,
        float(over.mean()), review / n, mask / n, keep / n,
        review / len(s) if len(s) else 0.0)


def detector_floor(docs: list[DocArrays], target: str = "all") -> float:
    """Miss rate when every unit is reviewed: what no detector covers fully."""
    return float(np.mean([d.miss[target].loss(0.0) for d in docs]))


def auroc(scores, labels) -> float:
    """Probability that a random correct unit outranks a random wrong one (ties count half)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    order = scores.argsort(kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = labels.sum(), (~labels).sum()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def reliability(scores, labels, bins: int = 10) -> list[tuple[float, float, int, float, float]]:
    """Equal-width bins: (low, high, count, mean score, share correct); empty bins left out."""
    p, y = np.asarray(scores, float), np.asarray(labels, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [(b / bins, (b + 1) / bins, int(m.sum()), float(p[m].mean()), float(y[m].mean()))
            for b in range(bins) if (m := idx == b).any()]


def ece(scores, labels, bins: int = 10) -> float:
    """Expected calibration error: bin-weighted gap between mean score and share correct."""
    n = len(scores)
    return float(sum(c / n * abs(ms - acc)
                     for _, _, c, ms, acc in reliability(scores, labels, bins)))
