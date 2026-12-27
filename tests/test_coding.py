"""The coding design, the sheets and the agreement numbers (RQ2, usefulness)."""

from collections import Counter

import numpy as np
import pytest
from openpyxl import load_workbook

from anon import DATA_DIR
from anon.coding import (
    CODERS,
    DRAFTING,
    LEVELS,
    PILOT,
    ROLES,
    bootstrap,
    codebook_codes,
    decisions,
    is_started,
    kappa,
    make_design,
    pooled_kappa,
    read_sheet,
    reading_order,
    write_sheet,
)

IDS = [f"EN_{s}_{i}" for s in ("therapy", "anamnesis") for i in range(1, 21)]
CODES = ["WORK", "FEELINGS"]
TEXT = "Person1: How are you?\nPerson2: =Tired: work is hard.\nPerson1: I see.\nPerson2: Bye."


def test_design_is_balanced_and_nobody_sees_a_transcript_twice():
    design = make_design(IDS)
    assert len(design) == 30 and len({d["doc_id"] for d in design}) == 30
    assert not {d["doc_id"] for d in design} & set(DRAFTING)
    assert set(PILOT) <= set(DRAFTING)
    assert all({d[r] for r in ROLES} == set(CODERS) for d in design)
    assert Counter(d["level"] for d in design) == dict.fromkeys(LEVELS, 10)
    assert Counter((d["level"], "therapy" in d["doc_id"]) for d in design) == {
        (level, t): 5 for level in LEVELS for t in (True, False)}
    for role in ROLES:
        assert Counter(d[role] for d in design) == dict.fromkeys(CODERS, 10)
        assert set(Counter((d["level"], d[role]) for d in design).values()) <= {3, 4}
    assert set(Counter(tuple(d[r] for r in ROLES) for d in design).values()) == {5}
    assert make_design(IDS[::-1]) == design  # does not depend on the order of the input


def test_reading_order_holds_each_transcript_once_in_the_right_form():
    design = make_design(IDS)
    for coder in CODERS:
        order = reading_order(design, coder)
        assert len(order) == 30 and len({d for d, _ in order}) == 30
        for d in design:
            assert ((d["doc_id"], d["level"]) in order) == (d["anonymised"] == coder)


def test_reading_order_does_not_favour_a_level():
    design = make_design(IDS)
    level = {d["doc_id"]: d["level"] for d in design}
    for coder in CODERS:
        order = reading_order(design, coder)
        assert order == reading_order(design, coder)
        roles = {d["doc_id"]: r for d in design for r in ROLES if d[r] == coder}
        for i in range(0, 30, 3):
            assert {roles[d] for d, _ in order[i:i + 3]} == set(ROLES)
        for r in ROLES:
            for lev in LEVELS:
                at = [i for i, (d, _) in enumerate(order, 1) if (roles[d], level[d]) == (r, lev)]
                assert abs(sum(at) / len(at) - 15.5) <= 2.5


def fill(path, marks):
    book = load_workbook(path)
    for (row, column), value in marks.items():
        book["coding"].cell(row, column, value)
    book.save(path)


def test_sheet_round_trip(tmp_path):
    path = tmp_path / "a.xlsx"
    key = write_sheet(path, [("EN_therapy_2", "L1", TEXT)], CODES)
    sheet = load_workbook(path)["coding"]
    assert sheet["D3"].value == "=Tired: work is hard." and sheet["D3"].data_type == "s"
    cells = [str(c.value) for row in sheet.iter_rows() for c in row]
    assert not any("L1" in c or "therapy" in c for c in cells)  # the coder is not told the form
    assert not is_started(path)
    fill(path, {(3, 5): "x", (3, 6): "X ", (5, 7): "x"})
    assert is_started(path)
    coded, problems = read_sheet(path, CODES, key)
    assert not problems
    assert coded == {("EN_therapy_2", "L1"): {2: {"WORK", "FEELINGS"}, 4: set()}}


DONE = {(3, 5): "x", (5, 7): "x"}


@pytest.mark.parametrize("marks,words", [
    ({(3, 5): "x"}, "nothing marked"),
    ({**DONE, (5, 5): "x"}, "both marked"),
    ({**DONE, (3, 6): "yes"}, "not x"),
    ({**DONE, (2, 5): "x"}, "interviewer"),
    ({**DONE, (7, 1): "done!"}, "row 7"),
    ({**DONE, (3, 4): "another text"}, "missing or changed"),
])
def test_mistakes_in_a_sheet_are_reported(tmp_path, marks, words):
    path = tmp_path / "a.xlsx"
    key = write_sheet(path, [("EN_therapy_2", "original", TEXT)], CODES)
    fill(path, marks)
    problems = read_sheet(path, CODES, key)[1]
    assert len(problems) == 1 and words in problems[0]


def test_harmless_edits_and_deleted_rows(tmp_path):
    path = tmp_path / "a.xlsx"
    key = write_sheet(path, [("EN_therapy_2", "original", TEXT)], CODES)
    fill(path, {**DONE, (3, 1): "T01 ", (3, 2): 2.0, (3, 8): "not sure"})
    assert not read_sheet(path, CODES, key)[1]
    book = load_workbook(path)
    book["coding"].delete_rows(5)
    book.save(path)
    assert "missing" in read_sheet(path, CODES, key)[1][0]


def test_a_sheet_with_other_columns_is_refused(tmp_path):
    path = tmp_path / "a.xlsx"
    key = write_sheet(path, [("EN_therapy_2", "original", TEXT)], CODES)
    with pytest.raises(ValueError, match="columns"):
        read_sheet(path, ["WORK", "SELF"], key)


def test_kappa():
    # Cohen's textbook example: 20 both yes, 5 and 10 disagreements, 15 both no -> 0.4
    assert kappa(np.array([20, 5, 10, 15])) == pytest.approx(0.4)
    assert kappa(np.array([5, 0, 0, 5])) == pytest.approx(1)
    assert np.isnan(kappa(np.array([0, 0, 0, 9]))) and np.isnan(kappa(np.array([9, 0, 0, 0])))


def test_decisions_and_pooling():
    a = {2: {"WORK"}, 4: set()}
    b = {2: {"WORK", "FEELINGS"}, 4: set()}
    counts = decisions(a, b, CODES)
    assert counts.tolist() == [[1, 0, 0, 1], [0, 0, 1, 1]]
    assert pooled_kappa(counts[None]) == pytest.approx(kappa(np.array([1, 0, 1, 2])))
    with pytest.raises(ValueError):
        decisions(a, {2: set()}, CODES)


def test_bootstrap_keeps_rows_paired():
    rng = np.random.default_rng(0)
    x = rng.integers(1, 9, size=(10, 2, 4))
    b = bootstrap({"level": x, "ceiling": x}, n=200)
    assert np.array_equal(b["level"], b["ceiling"]) and b["level"].std() > 0


def test_the_codebook_can_be_read():
    codes = codebook_codes(DATA_DIR.parent / "docs" / "codebook.md")
    assert len(codes) == 10 and codes[0] == "SYMPTOMS"
