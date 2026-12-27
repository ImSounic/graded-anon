"""Does a conformal review guarantee survive a change of genre, and what does it cost?

Conformal risk control promises that at most a share alpha of gold identifier mentions per
document is missed. The promise holds when the calibration documents and the new documents
look alike. TAB is European Court of Human Rights judgments; DialogPII is service dialogue.
They do not look alike, and the detectors already say so: spaCy RoBERTa recalls 0.970 of
direct identifiers on TAB and 0.548 on DialogPII. This script asks what that does to the
guarantee, and separately what each guarantee costs in review.

    uv run python scripts/route_transfer.py
    uv run python scripts/route_transfer.py --target ratbench_d1

Feasibility is decided before any calibration, by the test in "When Can Conformal Risk
Control Certify LLM Outputs? Bounds, Impossibility, and Adaptation for Structured
Generation" (arXiv 2606.29054): when the base risk mu exceeds alpha, no distribution-free
method can certify alpha without abstaining on at least (mu - alpha) / (1 - alpha) of the
units. Here the base risk is the detector floor: the share of gold mentions no detector
proposed, which stays missed however much a reviewer is shown. So an alpha below the floor
is unreachable at any review budget, and the table says "impossible" rather than "failed".

Three rows per alpha:

* in-domain     - calibrated on TAB, measured on TAB. The promise should hold.
* transferred   - calibrated on TAB, measured on the target. The promise is not guaranteed.
* recalibrated  - calibrated on half the target, measured on the other half. It should hold
                  again, and the review load it costs is the honest price on that corpus.

Only the four baseline detectors are used, on both corpora. The agreement score is the share
of detectors proposing a unit, so running it over five detectors on one corpus and four on
the other would silently change what every threshold means.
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
from anon.routing.evaluate import detector_floor, doc_arrays, evaluate_routing
from anon.routing.scoring import apply_scores

ALPHAS = (0.01, 0.05, 0.10, 0.20)
BETA = 0.10

TARGETS = {
    "dialogpii": (lambda: load_dialogpii(), "dialogpii"),
    # Only difficulty 1: at difficulty 2 just 14% of the planted identifiers appear in the
    # text and at difficulty 3 none do, so there is nothing for a span detector to find.
    "ratbench_d1": (lambda: [i.document(direct_only=True)
                             for i in load_ratbench("english", difficulties=(1,))],
                    "ratbench_d1"),
}


def agreement_over_baselines(unit) -> float:
    """Share of the four baselines proposing this unit."""
    return len(unit.detectors & set(BASELINES)) / len(BASELINES)


def prepare(docs, run_prefix):
    cands = candidates_from(docs, run_prefix, detectors=BASELINES)
    apply_scores(cands, agreement_over_baselines)
    return [doc_arrays(c) for c in cands]


def calibrate(arrays, alpha, beta=BETA):
    keep = calibrate_keep([a.miss["all"] for a in arrays], alpha)
    mask = calibrate_mask([a.over for a in arrays], beta)
    return keep, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="dialogpii", choices=sorted(TARGETS))
    parser.add_argument("--splits", type=int, default=20,
                        help="random halves for the recalibrated row")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = prepare(load_tab_dev_part("dev_calib"), "tab_dev_calib")
    loader, prefix = TARGETS[args.target]
    target = prepare(loader(), prefix)
    print(f"source: TAB dev_calib, {len(source)} documents")
    print(f"target: {args.target}, {len(target)} documents")
    print(f"detectors: {', '.join(BASELINES)}")
    mu_source, mu_target = detector_floor(source), detector_floor(target)
    print(f"\nbase risk (miss rate when a reviewer sees every unit):"
          f"  TAB {mu_source:.3f}   {args.target} {mu_target:.3f}")
    print("  Mentions no detector proposed. An alpha below this cannot be certified at any")
    print("  review budget (arXiv 2606.29054, impossibility bound).")
    print(f"  smallest certifiable alpha:  TAB > {mu_source:.3f}   "
          f"{args.target} > {mu_target:.3f}\n")

    rng = np.random.default_rng(args.seed)
    rows = []
    header = (f"{'alpha':>6}  {'setting':<14}{'t_keep':>8}{'miss':>8}{'held?':>7}"
              f"{'review':>9}{'auto-keep':>11}{'auto-mask':>11}")
    print(header)
    print("-" * len(header))
    for alpha in ALPHAS:
        keep, mask = calibrate(source, alpha)
        for name, arrays, mu in (("in-domain", source, mu_source),
                                 ("transferred", target, mu_target)):
            r = evaluate_routing(arrays, keep.t_keep, mask)
            if mu > alpha:
                # Not a failure of this calibration: no method can certify this alpha here.
                verdict = "n/a"
            else:
                verdict = "yes" if r.miss_rate <= alpha else "NO"
            rows.append({"alpha": alpha, "setting": name, "t_keep": keep.t_keep,
                         "base_risk": mu, "feasible": mu <= alpha,
                         "miss_rate": r.miss_rate, "held": verdict,
                         "review_share": r.review_share, "auto_keep": r.keep_per_doc,
                         "auto_mask": r.mask_per_doc})
            print(f"{alpha:>6.2f}  {name:<14}{keep.t_keep:>8.3f}{r.miss_rate:>8.3f}{verdict:>7}"
                  f"{r.review_share:>9.1%}{r.keep_per_doc:>11.1f}{r.mask_per_doc:>11.1f}")

        # Recalibrated: calibrate on half the target, measure on the other half, repeated.
        misses, reviews, holds = [], [], 0
        for _ in range(args.splits):
            order = rng.permutation(len(target))
            half = len(target) // 2
            cal = [target[i] for i in order[:half]]
            test = [target[i] for i in order[half:]]
            k, m = calibrate(cal, alpha)
            r = evaluate_routing(test, k.t_keep, m)
            misses.append(r.miss_rate)
            reviews.append(r.review_share)
            holds += r.miss_rate <= alpha
        held = "n/a" if mu_target > alpha else f"{holds}/{args.splits}"
        rows.append({"alpha": alpha, "setting": "recalibrated", "t_keep": None,
                     "base_risk": mu_target, "feasible": mu_target <= alpha,
                     "miss_rate": float(np.mean(misses)), "held": holds / args.splits,
                     "review_share": float(np.mean(reviews))})
        print(f"{alpha:>6.2f}  {'recalibrated':<14}{'-':>8}{np.mean(misses):>8.3f}{held:>7}"
              f"{np.mean(reviews):>9.1%}{'-':>11}{'-':>11}")
        if mu_target > alpha:
            print(f"        -> IMPOSSIBLE on {args.target}: base risk {mu_target:.3f}"
                  f" > alpha {alpha:.2f}. No review budget reaches it.")
        print()

    out = RESULTS_DIR / "routing" / f"transfer_tab_to_{args.target}.json"
    out.write_text(json.dumps({"source": "tab_dev_calib", "target": args.target,
                               "base_risk_source": mu_source, "base_risk_target": mu_target,
                               "detectors": list(BASELINES), "beta": BETA,
                               "n_source": len(source), "n_target": len(target),
                               "floor_source": detector_floor(source),
                               "floor_target": detector_floor(target),
                               "rows": rows}, indent=1),
                   encoding="utf-8", newline="\n")
    print("  miss   = share of gold identifier mentions left unmasked, averaged per document.")
    print("  held?  = whether that stayed within alpha. n/a means alpha is below the base")
    print("           risk, so no method could certify it here, whatever the calibration.")
    print("  review = share of units a human has to look at: the price of the guarantee.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
