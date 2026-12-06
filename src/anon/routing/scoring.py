"""Per-unit confidence scores: how likely a candidate unit is an identifier.

Three scorers, one per scoring source compared in RQ1:

- `llm`: the LLM's own token probability (`p_first`) of its spans; only LLM units count as
  candidates, so this is routing on the LLM detector alone.
- `agreement`: the share of the five detectors that proposed the unit.
- `combined`: a logistic regression on the LLM probability and the detectors that agree,
  fitted on dev_tune (never on dev_calib) to predict whether a unit overlaps a gold mention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from anon.routing.candidates import DETECTORS, DocCandidates, Unit

SCORERS = ("llm", "agreement", "combined")
EPS = 1e-6  # scores stay in (0, 1]: 0 is reserved for gold mentions no unit covers


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def unit_features(u: Unit) -> list[float]:
    """Bias, detector flags, LLM probability (logit, 0 without an LLM span), LLM DIRECT label,
    LLM span found only document-wide."""
    has_llm = "llm" in u.detectors
    p = u.llm_p if has_llm and not math.isnan(u.llm_p) else 0.5
    return [1.0, *(float(d in u.detectors) for d in DETECTORS),
            _logit(p) if has_llm else 0.0, float(u.llm_direct), float(u.llm_doc_wide)]


FEATURE_NAMES = ("bias", *(f"proposed_by_{d}" for d in DETECTORS), "logit_llm_p",
                 "llm_direct", "llm_doc_wide")


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3,
                 steps: int = 5000) -> np.ndarray:
    """Plain gradient descent on the L2-penalised log loss (convex, few features)."""
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        w -= 0.5 * (x.T @ (p - y) / len(y) + l2 * w)
    return w


@dataclass
class CombinedScorer:
    weights: np.ndarray

    @classmethod
    def fit(cls, docs: list[DocCandidates]) -> CombinedScorer:
        units = [u for d in docs for u in d.units]
        x = np.array([unit_features(u) for u in units])
        y = np.array([u.correct for u in units], float)
        return cls(fit_logistic(x, y))

    def __call__(self, u: Unit) -> float:
        z = float(np.dot(unit_features(u), self.weights))
        return 1 / (1 + math.exp(-z))


def llm_score(u: Unit) -> float:
    return u.llm_p if not math.isnan(u.llm_p) else 0.5


def agreement_score(u: Unit) -> float:
    return len(u.detectors & set(DETECTORS)) / len(DETECTORS)


def apply_scores(docs: list[DocCandidates], scorer) -> None:
    """Write `scorer(unit)` into every unit, clipped to (0, 1]."""
    for d in docs:
        for u in d.units:
            u.score = min(max(float(scorer(u)), EPS), 1.0)
