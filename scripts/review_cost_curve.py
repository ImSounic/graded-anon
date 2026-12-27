"""What each privacy guarantee costs in human review, per corpus.

Review routing keeps a span automatically below the keep threshold, masks it automatically
at or above the mask threshold, and sends everything between to a person. Tightening alpha
lowers the keep threshold, so fewer spans are decided automatically and more land in front
of a reviewer. This sweeps alpha and records that price.

    uv run python scripts/review_cost_curve.py
    uv run python scripts/review_cost_curve.py --corpus dialogpii --splits 40

Each point is calibrated on half the corpus and measured on the other half, averaged over
repeated random halves, so the review share is what an unseen document would cost rather
than what the calibration set happened to give. An alpha at or below the base risk is
marked infeasible and not calibrated: no distribution-free method certifies it at any
review budget (arXiv 2606.29054).

The output is the cost curve in units reviewed. Turning units into reviewer minutes needs
a timing study; this is the half of it that needs no people.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from anon import RESULTS_DIR
from anon.data.dialogpii import load_dialogpii
from anon.data.ratbench import load_ratbench
from anon.data.tab import load_tab_dev_part
from anon.routing.candidates import BASELINES, candidates_from
from anon.routing.crc import calibrate_keep, calibrate_mask
from anon.routing.evaluate import detector_floor, doc_arrays
from anon.routing.scoring import apply_scores

ALPHAS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.125, 0.15,
          0.20, 0.25, 0.30, 0.40, 0.50)
BETA = 0.10

CORPORA = {
    "tab": (lambda: load_tab_dev_part("dev_calib"), "tab_dev_calib"),
    "dialogpii": (load_dialogpii, "dialogpii"),
    "ratbench_d1": (lambda: [i.document(direct_only=True)
                             for i in load_ratbench("english", difficulties=(1,))],
                    "ratbench_d1"),
}


def agreement_over_baselines(unit) -> float:
    return len(unit.detectors & set(BASELINES)) / len(BASELINES)


def prepare(name: str):
    loader, prefix = CORPORA[name]
    cands = candidates_from(loader(), prefix, detectors=BASELINES)
    apply_scores(cands, agreement_over_baselines)
    return [doc_arrays(c) for c in cands]


def sweep(arrays, splits: int, seed: int):
    """Mean review share and realised miss per alpha, over random half splits."""
    mu = detector_floor(arrays)
    rng = np.random.default_rng(seed)
    out = []
    for alpha in ALPHAS:
        if alpha <= mu:
            out.append({"alpha": alpha, "feasible": False, "base_risk": mu})
            continue
        reviews, misses, kept, masked, held = [], [], [], [], 0
        for _ in range(splits):
            order = rng.permutation(len(arrays))
            half = len(arrays) // 2
            cal = [arrays[i] for i in order[:half]]
            test = [arrays[i] for i in order[half:]]
            keep = calibrate_keep([a.miss["all"] for a in cal], alpha)
            mask = calibrate_mask([a.over for a in cal], BETA)
            from anon.routing.evaluate import evaluate_routing
            r = evaluate_routing(test, keep.t_keep, mask)
            reviews.append(r.review_share)
            misses.append(r.miss_rate)
            kept.append(r.keep_per_doc)
            masked.append(r.mask_per_doc)
            held += r.miss_rate <= alpha
        out.append({"alpha": alpha, "feasible": True, "base_risk": mu,
                    "review_share": float(np.mean(reviews)),
                    "review_sd": float(np.std(reviews)),
                    "miss_rate": float(np.mean(misses)),
                    "held_fraction": held / splits,
                    "auto_keep_per_doc": float(np.mean(kept)),
                    "auto_mask_per_doc": float(np.mean(masked))})
    return mu, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", nargs="+", default=sorted(CORPORA),
                        choices=sorted(CORPORA))
    parser.add_argument("--splits", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = {}
    for name in args.corpus:
        arrays = prepare(name)
        mu, points = sweep(arrays, args.splits, args.seed)
        results[name] = {"base_risk": mu, "n_docs": len(arrays), "points": points}
        print(f"\n{name}: {len(arrays)} documents, base risk {mu:.3f}"
              f"  (nothing below this is reachable)")
        print(f"{'alpha':>7}{'review':>10}{'+-':>7}{'miss':>8}{'held':>7}"
              f"{'auto-keep':>11}{'auto-mask':>11}")
        for p in points:
            if not p["feasible"]:
                print(f"{p['alpha']:>7.3f}{'infeasible':>10}"
                      f"   (alpha below the base risk)")
                continue
            print(f"{p['alpha']:>7.3f}{p['review_share']:>10.1%}{p['review_sd']:>7.1%}"
                  f"{p['miss_rate']:>8.3f}{p['held_fraction']:>7.0%}"
                  f"{p['auto_keep_per_doc']:>11.1f}{p['auto_mask_per_doc']:>11.1f}")

    out = RESULTS_DIR / "routing" / "review_cost_curve.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"beta": BETA, "splits": args.splits,
                               "detectors": list(BASELINES), "corpora": results}, indent=1),
                   encoding="utf-8", newline="\n")
    print("\n  review = share of candidate units a person must decide on, held-out half.")
    print("  held   = share of splits whose realised miss rate stayed within alpha.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
