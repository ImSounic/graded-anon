"""Conformal risk control (Angelopoulos et al., 2024) for the two routing thresholds.

Routing a unit with score s, given a keep threshold `t_keep` and a mask threshold `t_mask`:

- s < t_keep: auto-keep (the text stays as it is, nobody looks at it);
- s >= max(t_keep, t_mask): auto-mask;
- otherwise: sent to the reviewer.

The reviewer is simulated as ideal: a reviewed unit is masked exactly when it overlaps a gold
identifier, and masked as it is (boundaries are not corrected). Then a gold mention ends up
masked exactly when every required character lies in a unit scored at least `t_keep`, so the
miss loss depends on `t_keep` alone, whatever `t_mask` is.

Each document is one exchangeable calibration item. With n calibration documents, losses in
[0, B] and a loss that is monotone in the threshold, choosing the threshold by

    (n / (n + 1)) * mean_loss(t) + B / (n + 1) <= alpha

bounds the expected loss on a new document by alpha (Theorem 1 of the paper). B = 1 here,
since both losses are shares. The theorem also assumes the loss can reach alpha on every
document (the most permissive threshold has loss at most alpha). For the miss loss that fails
on any document whose floor (mentions no unit covers) is above alpha, and a feasible
threshold on the calibration documents does not rule that out. Strictly, the guarantee is
then alpha plus the expected excess of the mean floor of n + 1 documents over alpha; on TAB
dev that excess is about zero (mean floor 0.035). The bound is claimed only when calibration
finds a feasible threshold (`KeepThreshold.feasible`).

- Miss loss of a document: share of its gold identifier mentions left unmasked, each mention
  weighted (for example by how many annotators marked it). It rises with `t_keep`, so we take
  the largest `t_keep` that passes.
- Over-masking loss of a document: share of its wrong units (overlapping no gold mention)
  that are auto-masked. It falls as `t_mask` rises, so we take the smallest `t_mask` that
  passes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

INF = math.inf


@dataclass(frozen=True)
class MissItem:
    """One calibration document for the miss loss."""

    catch: np.ndarray  # per gold mention: highest t_keep at which it is still masked (0: never)
    weight: np.ndarray  # per gold mention

    def loss(self, t_keep: float) -> float:
        return float(self.losses(np.array([t_keep]))[0])

    def losses(self, ts: np.ndarray) -> np.ndarray:
        """Loss at every threshold in `ts`. A catch score of 0 is missed at any threshold."""
        total = self.weight.sum()
        if not total:
            return np.zeros(len(ts))
        order = np.argsort(self.catch, kind="mergesort")
        cum = np.concatenate([[0.0], np.cumsum(self.weight[order])])
        below = np.searchsorted(self.catch[order], ts, side="left")  # mentions with catch < t
        never = np.searchsorted(self.catch[order], 0.0, side="right")  # catch <= 0
        return cum[np.maximum(below, never)] / total


@dataclass(frozen=True)
class OvermaskItem:
    """One calibration document for the over-masking loss."""

    wrong_scores: np.ndarray  # scores of units that overlap no gold mention

    def loss(self, t_mask: float) -> float:
        return float(self.losses(np.array([t_mask]))[0])

    def losses(self, ts: np.ndarray) -> np.ndarray:
        n = len(self.wrong_scores)
        if not n:
            return np.zeros(len(ts))
        s = np.sort(self.wrong_scores)
        return (n - np.searchsorted(s, ts, side="left")) / n  # units with score >= t


def adjusted_risk(mean_loss, n: int, bound: float = 1.0):
    """CRC's inflated risk: (n * mean loss + B) / (n + 1)."""
    return (n * np.asarray(mean_loss) + bound) / (n + 1)


@dataclass(frozen=True)
class KeepThreshold:
    t_keep: float
    feasible: bool  # False: even routing every unit cannot meet alpha
    calib_risk: float  # mean miss loss on the calibration documents at t_keep


def calibrate_keep(items: list[MissItem], alpha: float) -> KeepThreshold:
    """Largest `t_keep` whose adjusted miss risk is at most `alpha`.

    The mean loss only changes at catch scores, and a mention with catch score c is still
    masked at t_keep = c, so the candidates are the positive catch scores (and INF, keep
    everything, which passes only when nothing needs masking). When none passes, no keep
    threshold meets alpha: everything any detector proposed is routed (t_keep = 0, nothing
    auto-kept), and the result is marked infeasible.
    """
    cand = np.unique(np.concatenate([it.catch[it.catch > 0] for it in items] + [[INF]]))[::-1]
    mean = np.mean([it.losses(cand) for it in items], axis=0)
    ok = np.flatnonzero(adjusted_risk(mean, len(items)) <= alpha)
    if len(ok):  # the loss rises with t, so the first passing candidate is the largest
        return KeepThreshold(float(cand[ok[0]]), True, float(mean[ok[0]]))
    floor = float(np.mean([it.loss(0.0) for it in items]))
    return KeepThreshold(0.0, False, floor)


def calibrate_mask(items: list[OvermaskItem], beta: float) -> float:
    """Smallest `t_mask` whose adjusted over-masking risk is at most `beta`.

    `beta` = 0 means never auto-mask (every unit above the keep threshold is reviewed).
    The loss only changes at unit scores; with t_mask = INF nothing is auto-masked (loss 0).
    """
    if beta <= 0:
        return INF
    cand = np.unique(np.concatenate([it.wrong_scores for it in items] + [[INF]]))
    mean = np.mean([it.losses(cand) for it in items], axis=0)
    ok = np.flatnonzero(adjusted_risk(mean, len(items)) <= beta)
    return float(cand[ok[0]]) if len(ok) else INF


def route(score: float, t_keep: float, t_mask: float) -> str:
    """'keep', 'review' or 'mask' for one unit."""
    if score < t_keep:
        return "keep"
    if score >= t_mask:
        return "mask"
    return "review"
