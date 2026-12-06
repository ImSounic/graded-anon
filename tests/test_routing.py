import math

import numpy as np
import pytest

from anon.data.tab import TabDocument
from anon.routing.candidates import (
    DocCandidates,
    GoldMention,
    Unit,
    build_units,
    catch_scores,
    gold_mentions,
    required_offsets,
)
from anon.routing.crc import (
    INF,
    MissItem,
    OvermaskItem,
    adjusted_risk,
    calibrate_keep,
    calibrate_mask,
    route,
)
from anon.routing.evaluate import auroc, doc_arrays, ece, evaluate_routing, reliability
from anon.routing.scoring import CombinedScorer, agreement_score, apply_scores


def gold(start, end, text, n_direct=1, n_quasi=0):
    return GoldMention(start, end, n_direct, n_quasi, required_offsets(text, start, end))


def test_required_offsets_skip_titles_punctuation_and_function_words():
    text = "Mr Aziz Canpolat of the Siverek court."
    req = required_offsets(text, 0, len(text))
    covered = "".join(text[i] for i in req)
    assert covered == "AzizCanpolatSiverekcourt"


def test_required_offsets_skip_possessive_s():
    text = "the Prosecutor’s Office and the Court's registry"
    covered = "".join(text[i] for i in required_offsets(text, 0, len(text)))
    assert covered == "ProsecutorOfficeCourtregistry"


def test_gold_mentions_count_annotators_once_and_skip_no_mask():
    m = lambda s, e, t: {"start_offset": s, "end_offset": e, "identifier_type": t}
    doc = TabDocument("d", "John Smith went to Paris", "", {
        "a1": {"entity_mentions": [m(0, 10, "DIRECT"), m(0, 10, "DIRECT"), m(19, 24, "QUASI")]},
        "a2": {"entity_mentions": [m(0, 10, "DIRECT"), m(19, 24, "NO_MASK")]},
        "a3": {"entity_mentions": [m(19, 24, "QUASI")]},
    })
    got = {(g.start, g.end): (g.n_direct, g.n_quasi) for g in gold_mentions(doc)}
    assert got == {(0, 10): (2, 0), (19, 24): (0, 2)}


def test_build_units_merges_overlaps_across_detectors_but_not_touching_spans():
    text = "Mr Aziz Canpolat was born in 1950 in Hilvan."
    spans = {
        "llm": [[3, 16, "PERSON", "DIRECT", 0.4, False], [0, 16, "PERSON", "QUASI", 0.9, True],
                [37, 43, "LOC", "QUASI", None, True]],
        "spacy_lg": [[8, 16, "PERSON", 1.0], [29, 33, "DATE", 1.0], [33, 37, "X", 1.0]],
    }
    units = build_units(spans, [gold(3, 16, text), gold(29, 33, text, 0, 1)])
    assert [(u.start, u.end) for u in units] == [(0, 16), (29, 33), (33, 37), (37, 43)]
    first, date, other, loc = units
    assert first.detectors == {"llm", "spacy_lg"}
    assert first.llm_p == 0.9 and first.llm_direct and not first.llm_doc_wide
    assert date.detectors == {"spacy_lg"} and math.isnan(date.llm_p) and date.correct
    assert not other.correct
    assert loc.llm_doc_wide and math.isnan(loc.llm_p)  # missing score stays missing


def test_catch_score_is_lowest_unit_over_required_characters():
    text = "Mr Aziz Canpolat and Hilvan prison and Ankara"
    g_full, g_split, g_none = gold(0, 16, text), gold(21, 34, text), gold(39, 45, text)
    units = [Unit(3, 16, score=0.8), Unit(21, 27, score=0.7), Unit(28, 34, score=0.3)]
    doc = DocCandidates("d", units, [g_full, g_split, g_none])
    # "Mr " may stay uncovered; the split mention needs both units; Ankara has no unit
    assert catch_scores(doc) == [0.8, 0.3, 0.0]
    doc.units = [Unit(21, 27, score=0.7)]
    assert catch_scores(doc)[1] == 0.0  # partly covered counts as not covered
    only_ignorable = DocCandidates("d", [], [gold(0, 2, "no 5")])
    assert catch_scores(only_ignorable) == [1.0]  # TAB counts a bare "no" as masked


def test_unit_scored_exactly_at_keep_threshold_is_reviewed_and_its_mention_masked():
    text = "Anna Berg"
    doc = DocCandidates("d", [Unit(0, 9, score=0.4, correct=True)], [gold(0, 9, text)])
    arr = doc_arrays(doc)
    assert route(0.4, 0.4, 0.9) == "review"
    assert evaluate_routing([arr], 0.4, 0.9).miss_rate == 0.0
    assert evaluate_routing([arr], 0.4 + 1e-9, 0.9).miss_rate == 1.0
    assert calibrate_keep([arr.miss["all"]] * 20, 0.1).t_keep == 0.4


def test_miss_item_losses_match_brute_force_and_zero_catch_is_always_missed():
    rng = np.random.default_rng(0)
    catch = np.round(rng.random(30), 1)  # ties on purpose, including exact zeros
    weight = rng.integers(0, 4, 30).astype(float)
    item = MissItem(catch, weight)
    for t in (0.0, 0.05, 0.3, 0.5, 1.0, INF):
        missed = (catch < t) | (catch <= 0)
        assert item.loss(t) == pytest.approx((weight * missed).sum() / weight.sum())
    assert MissItem(np.array([0.5]), np.array([0.0])).loss(1.0) == 0.0


def test_overmask_item_counts_wrong_units_at_or_above_threshold():
    item = OvermaskItem(np.array([0.2, 0.5, 0.5, 0.9]))
    assert [item.loss(t) for t in (0.1, 0.5, 0.6, INF)] == [1.0, 0.75, 0.25, 0.0]
    assert OvermaskItem(np.array([])).loss(0.1) == 0.0


def _random_items(rng, n):
    return [MissItem(np.where(rng.random(8) < 0.1, 0.0, rng.random(8)), np.ones(8))
            for _ in range(n)]


def test_calibrate_keep_picks_largest_threshold_that_passes():
    rng = np.random.default_rng(1)
    items = _random_items(rng, 40)
    for alpha in (0.15, 0.3, 0.6):
        res = calibrate_keep(items, alpha)
        assert res.feasible
        risk = lambda t: adjusted_risk(np.mean([it.loss(t) for it in items]), len(items))
        assert risk(res.t_keep) <= alpha
        larger = sorted({c for it in items for c in it.catch if c > res.t_keep})
        assert all(risk(t) > alpha for t in larger)


def test_calibrate_keep_reports_infeasible_alpha_and_routes_everything():
    items = [MissItem(np.array([0.0, 0.9]), np.ones(2)) for _ in range(10)]  # floor 0.5
    res = calibrate_keep(items, 0.2)
    assert not res.feasible and res.t_keep == 0.0 and res.calib_risk == 0.5


def test_calibrate_mask_picks_smallest_threshold_and_beta_zero_never_masks():
    items = [OvermaskItem(np.array([0.1, 0.4, 0.8])) for _ in range(30)]
    assert calibrate_mask(items, 0.0) == INF
    t = calibrate_mask(items, 0.4)  # needs loss <= (0.4*31 - 1)/30 = 0.38: only 0.8 masked
    assert t == 0.8
    assert calibrate_mask(items[:2], 0.1) == INF  # too few documents to allow any masking


def test_crc_bound_holds_on_average_over_random_splits():
    """Exchangeable synthetic documents: the mean held-out loss stays at or below alpha."""
    rng = np.random.default_rng(2)
    pool = _random_items(rng, 2000)
    alpha, losses = 0.25, []
    for _ in range(300):
        idx = rng.choice(len(pool), 31, replace=False)
        cal, test = [pool[i] for i in idx[:30]], pool[idx[30]]
        losses.append(test.loss(calibrate_keep(cal, alpha).t_keep))
    assert np.mean(losses) <= alpha + 0.02  # Monte Carlo noise


def test_route_and_evaluate_routing_with_ideal_reviewer():
    assert [route(s, 0.3, 0.8) for s in (0.1, 0.3, 0.79, 0.8)] == [
        "keep", "review", "review", "mask"]
    assert route(0.5, 0.6, 0.4) == "keep" and route(0.7, 0.6, 0.4) == "mask"
    text = "Anna met Bob in Oslo on Monday"
    doc = DocCandidates("d", [
        Unit(0, 4, score=0.9, correct=True), Unit(9, 12, score=0.5, correct=True),
        Unit(16, 20, score=0.2, correct=True), Unit(24, 30, score=0.95, correct=False),
        Unit(5, 8, score=0.4, correct=False)],
        [gold(0, 4, text), gold(9, 12, text), gold(16, 20, text, 0, 3)])
    r = evaluate_routing([doc_arrays(doc)], t_keep=0.3, t_mask=0.8)
    assert (r.keep_per_doc, r.review_per_doc, r.mask_per_doc) == (1, 2, 2)
    assert r.miss_rate == pytest.approx(3 / 5)  # Oslo (3 annotators) is auto-kept
    assert r.overmask_rate == pytest.approx(1 / 2)
    assert evaluate_routing([doc_arrays(doc)], 0.3, 0.8, "direct").miss_rate == 0.0


def test_auroc_ece_and_reliability():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.5, 0.5], [0, 1]) == 0.5
    scores, labels = [0.05, 0.15, 0.95, 0.95], [0, 0, 1, 0]
    assert reliability(scores, labels) == [
        (0.0, 0.1, 1, 0.05, 0.0), (0.1, 0.2, 1, 0.15, 0.0), (0.9, 1.0, 2, 0.95, 0.5)]
    assert ece(scores, labels) == pytest.approx(0.25 * 0.05 + 0.25 * 0.15 + 0.5 * 0.45)


def test_scorers_rank_agreed_units_higher_and_stay_in_open_unit_interval():
    def unit(dets, correct):
        u = Unit(0, 1, detectors=set(dets), correct=correct)
        if "llm" in dets:
            u.llm_p = 0.9
        return u
    good = [unit(["llm", "presidio_default", "gliner_t0.3"], True) for _ in range(30)]
    bad = [unit(["spacy_lg"], False) for _ in range(30)]
    docs = [DocCandidates("d", good + bad, [])]
    scorer = CombinedScorer.fit(docs)
    assert scorer(good[0]) > 0.8
    assert scorer(bad[0]) < 0.2
    assert agreement_score(good[0]) == pytest.approx(3 / 5)
    apply_scores(docs, lambda u: 0.0)
    assert all(u.score > 0 for u in docs[0].units)  # 0 is reserved for uncovered mentions


def test_initial_a_must_be_covered_but_article_not():
    def required(t):
        return "".join(t[i] for i in required_offsets(t, 0, len(t)))

    assert required("Mr A. Spielmann") == "ASpielmann"
    assert required("247-A") == "247A"
    assert required("A Turkish court") == "Turkishcourt"
