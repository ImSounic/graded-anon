import json
import math
from types import SimpleNamespace

import pytest

from anon.anonymise.generalise import LlmGeneraliser, build_messages, parse_answers
from anon.anonymise.levels import (
    GeneraliseRequest,
    apply_level,
    context,
    group_keys,
    merge_units,
    normalise,
    person_form,
    safe_generalisation,
)
from anon.detectors.base import Span
from anon.eval.consistency import token_consistency


def sp(text, needle, label, ident, nth=0, **kw):
    """Span over the nth occurrence of `needle` in `text`."""
    i = -1
    for _ in range(nth + 1):
        i = text.index(needle, i + 1)
    return Span(i, i + len(needle), label, identifier_type=ident, **kw)


def units_of(names):
    """Units for PERSON mentions joined by '; ', all DIRECT."""
    text, spans = "", []
    for n in names:
        text += ("; " if text else "")
        spans.append(Span(len(text), len(text) + len(n), "PERSON", identifier_type="DIRECT"))
        text += n
    return text, spans


def tokens_of(names):
    text, spans = units_of(names)
    _, log = apply_level(text, spans, "L1")
    return [e["replacement"] for e in log]


# --- L1 / L3 ---------------------------------------------------------------

def test_l1_tokens_numbered_by_first_appearance_and_quasi_kept():
    text = "Ali Polat met Ayse Kaya in Enschede. Ali Polat paid 12345 later."
    spans = [
        sp(text, "Ali Polat", "PERSON", "DIRECT"),
        sp(text, "Ayse Kaya", "PERSON", "DIRECT"),
        sp(text, "Enschede", "LOC", "QUASI"),
        sp(text, "Ali Polat", "PERSON", "DIRECT", nth=1),
        sp(text, "12345", "CODE", "DIRECT"),
    ]
    out, log = apply_level(text, spans, "L1", doc_id="d1")
    assert out == "[PERSON_1] met [PERSON_2] in Enschede. [PERSON_1] paid [CODE_1] later."
    assert len(log) == 5
    assert [e["action"] for e in log] == ["pseudonymise", "pseudonymise", "keep",
                                           "pseudonymise", "pseudonymise"]
    assert [e["replacement"] for e in log] == ["[PERSON_1]", "[PERSON_2]", None,
                                               "[PERSON_1]", "[CODE_1]"]
    assert log[0]["reason"] == "direct identifier"
    assert log[2]["reason"] == "quasi identifier; L1 keeps these"
    assert log[0]["doc_id"] == "d1" and log[0]["level"] == "L1"


def test_l1_no_spans_returns_text_unchanged():
    assert apply_level("nothing here", [], "L1") == ("nothing here", [])


def test_l1_ignores_empty_spans():
    out, log = apply_level("abc", [Span(1, 1, "X", identifier_type="DIRECT")], "L1")
    assert out == "abc" and log == []


def test_l3_quasi_become_label_without_number():
    text = "Ali Polat lived in Enschede and Delft in 1999."
    spans = [
        sp(text, "Ali Polat", "PERSON", "DIRECT"),
        sp(text, "Enschede", "LOC", "QUASI"),
        sp(text, "Delft", "LOC", "QUASI"),
        sp(text, "1999", "DATETIME", "QUASI"),
    ]
    out, log = apply_level(text, spans, "L3")
    assert out == "[PERSON_1] lived in [LOC] and [LOC] in [DATETIME]."
    assert [e["action"] for e in log] == ["pseudonymise", "suppress", "suppress", "suppress"]
    assert log[1]["reason"] == "quasi identifier"
    assert log[1]["replacement"] == "[LOC]"


# --- L2 --------------------------------------------------------------------

class FakeGen:
    def __init__(self, answers=None):
        self.answers = answers
        self.calls = []

    def __call__(self, requests, doc_id):
        self.calls.append((list(requests), doc_id))
        if self.answers is None:
            return [f"a place #{i}" for i in range(len(requests))]
        return self.answers


def test_l2_one_request_per_distinct_detail_same_description():
    text = "Born in Enschede. Lived in enschede too, then Delft. Ali Polat left Enschede."
    spans = [
        sp(text, "Enschede", "LOC", "QUASI"),
        sp(text, "enschede", "LOC", "QUASI"),
        sp(text, "Delft", "LOC", "QUASI"),
        sp(text, "Enschede", "LOC", "QUASI", nth=1),
        sp(text, "Ali Polat", "PERSON", "DIRECT"),
    ]
    gen = FakeGen(["a city in the Netherlands", "another town"])
    out, log = apply_level(text, spans, "L2", generaliser=gen, doc_id="doc7")
    assert len(gen.calls) == 1
    requests, doc_id = gen.calls[0]
    assert doc_id == "doc7"
    assert [(r.label, r.key[1], r.text) for r in requests] == [
        ("LOC", "enschede", "Enschede"), ("LOC", "delft", "Delft")]
    assert "⟦Enschede⟧" in requests[0].context
    assert out == ("Born in a city in the Netherlands. Lived in a city in the Netherlands too, "
                   "then another town. [PERSON_1] left a city in the Netherlands.")
    quasi = [e for e in log if e["identifier_type"] == "QUASI"]
    assert {e["action"] for e in quasi} == {"generalise"}


@pytest.mark.parametrize("answer", [None, "", "   ", "x" * 200, "near Enschede", "a ⟦thing⟧"])
def test_l2_unsafe_answer_falls_back_to_suppress(answer):
    text = "He lived in Enschede."
    spans = [sp(text, "Enschede", "LOC", "QUASI")]
    out, log = apply_level(text, spans, "L2", generaliser=FakeGen([answer]))
    assert out == "He lived in [LOC]."
    assert log[0]["action"] == "suppress"
    assert "no safe generalisation" in log[0]["reason"]


def test_l2_without_generaliser_raises():
    with pytest.raises(ValueError):
        apply_level("x", [], "L2")


def test_unknown_level_raises():
    with pytest.raises(ValueError):
        apply_level("x", [], "L4")


def test_l2_no_generaliser_call_without_quasi_spans():
    text = "Ali Polat"
    gen = FakeGen()
    out, _ = apply_level(text, [sp(text, "Ali Polat", "PERSON", "DIRECT")], "L2", generaliser=gen)
    assert gen.calls == []
    assert out == "[PERSON_1]"


def test_safe_generalisation():
    assert safe_generalisation("Enschede", "  a  city ") == "a city"
    assert safe_generalisation("Enschede", None) is None
    assert safe_generalisation("Enschede", "") is None
    assert safe_generalisation("Enschede", "x" * 81) is None
    assert safe_generalisation("Enschede", "ENSCHEDE area") is None
    # longer originals allow longer answers (3x the original length)
    assert safe_generalisation("y" * 40, "z" * 100) == "z" * 100


# --- merging ---------------------------------------------------------------

def test_overlapping_spans_merge_into_union_unit():
    text = "0123456789ABCDEFGHIJ"
    units = merge_units(text, [Span(2, 8, "A", identifier_type="QUASI", source="s1"),
                               Span(5, 12, "B", identifier_type="QUASI", source="s2")])
    assert len(units) == 1
    assert (units[0].start, units[0].end, units[0].text) == (2, 12, text[2:12])
    assert units[0].sources == ("s1", "s2")


def test_touching_spans_stay_separate():
    units = merge_units("abcdef", [Span(0, 3, "A", identifier_type="QUASI"),
                                   Span(3, 6, "A", identifier_type="QUASI")])
    assert [(u.start, u.end) for u in units] == [(0, 3), (3, 6)]


def test_unit_is_direct_if_any_member_direct_or_untyped():
    t = "abcdefghij"
    mixed = merge_units(t, [Span(0, 5, "A", identifier_type="QUASI"),
                            Span(3, 8, "B", identifier_type="DIRECT")])
    untyped = merge_units(t, [Span(0, 5, "A", identifier_type="QUASI"),
                              Span(3, 8, "B", identifier_type=None)])
    quasi = merge_units(t, [Span(0, 5, "A", identifier_type="QUASI"),
                            Span(3, 8, "A", identifier_type="QUASI")])
    assert mixed[0].identifier_type == "DIRECT" and mixed[0].label == "B"
    assert untyped[0].identifier_type == "DIRECT"
    assert quasi[0].identifier_type == "QUASI"


def test_unit_score_is_max_ignoring_nan():
    t = "abcdefghij"
    u = merge_units(t, [Span(0, 5, "A", score=0.4), Span(3, 8, "A", score=math.nan),
                        Span(4, 9, "A", score=0.9)])
    assert u[0].score == 0.9
    nan = merge_units(t, [Span(0, 5, "A", score=math.nan), Span(3, 8, "A", score=math.nan)])
    assert math.isnan(nan[0].score)


def test_log_score_none_when_all_nan_and_rounded_otherwise():
    text = "Ali Polat and Enschede"
    spans = [Span(0, 9, "PERSON", score=math.nan, identifier_type="DIRECT"),
             Span(14, 22, "LOC", score=0.123456789, identifier_type="QUASI")]
    _, log = apply_level(text, spans, "L1")
    assert log[0]["score"] is None
    assert log[1]["score"] == 0.123457


def test_apply_level_overlapping_spans_replaced_once():
    text = "see Ali Polat now"
    spans = [Span(4, 12, "PERSON", identifier_type="DIRECT"),
             Span(8, 13, "PERSON", identifier_type="DIRECT")]
    out, log = apply_level(text, spans, "L1")
    assert out == "see [PERSON_1] now"
    assert len(log) == 1 and (log[0]["start"], log[0]["end"]) == (4, 13)


# --- name consistency ------------------------------------------------------

def test_name_variants_share_one_token():
    toks = tokens_of(["Mr Ali Polat", "Ali Polat", "Mr Polat", "Polat"])
    assert toks == ["[PERSON_1]"] * 4


def test_mr_and_mrs_polat_differ_without_full_name():
    assert tokens_of(["Mr Polat", "Mrs Polat"]) == ["[PERSON_1]", "[PERSON_2]"]


def test_lone_surname_ambiguous_between_two_people():
    toks = tokens_of(["Ali Polat", "Ayse Polat", "Polat"])
    assert len(set(toks)) == 3


def test_initials_link_to_full_name():
    toks = tokens_of(["Mr G. O’Halloran", "Mr Gerard O’Halloran"])
    assert toks[0] == toks[1]


def test_apostrophes_and_initial_spacing_normalise():
    assert normalise("O’Halloran") == normalise("O'Halloran")
    assert person_form("D.Walton") == person_form("D. Walton")
    assert normalise("  Ali  POLAT. ") == "ali polat"
    assert normalise("“Ali”") == "ali"


def test_possessive_joins_name():
    assert person_form("Wildhaber’s") == person_form("Wildhaber")
    assert tokens_of(["Wildhaber", "Wildhaber’s"]) == ["[PERSON_1]", "[PERSON_1]"]


def test_person_form_titles_and_gender():
    assert person_form("Mr Ali Polat") == ("m", ("ali", "polat"))
    assert person_form("Mrs. Polat") == ("f", ("polat",))
    assert person_form("Dr Polat") == (None, ("polat",))
    assert person_form("Mr") == (None, ("mr",))  # a title alone is kept as the name


def test_group_keys_non_person_uses_normalised_text():
    text = "Enschede; enschede ."
    spans = [sp(text, "Enschede", "LOC", "QUASI"), sp(text, "enschede", "LOC", "QUASI")]
    keys = group_keys(merge_units(text, spans))
    assert keys[0] == keys[1] == ("LOC", "enschede")


# --- promotion of quasi mentions -------------------------------------------

def test_quasi_mention_of_direct_group_tokenised_in_l1():
    text = "Mr Polat came. Later Mr Polat left, and Polat sat."
    spans = [
        sp(text, "Mr Polat", "PERSON", "DIRECT"),
        sp(text, "Mr Polat", "PERSON", "QUASI", nth=1),
        sp(text, "Polat", "PERSON", "QUASI", nth=2),
    ]
    out, log = apply_level(text, spans, "L1")
    assert out == "[PERSON_1] came. Later [PERSON_1] left, and [PERSON_1] sat."
    assert log[0]["reason"] == "direct identifier"
    assert log[1]["reason"] == log[2]["reason"] == "quasi mention of a direct identifier"
    assert log[1]["identifier_type"] == "DIRECT"


def test_promoted_quasi_not_sent_to_generaliser():
    text = "Polat saw Mr Polat in Enschede."
    spans = [sp(text, "Polat", "PERSON", "QUASI"), sp(text, "Mr Polat", "PERSON", "DIRECT"),
             sp(text, "Enschede", "LOC", "QUASI")]
    gen = FakeGen(["a city"])
    apply_level(text, spans, "L2", generaliser=gen)
    assert [r.text for r in gen.calls[0][0]] == ["Enschede"]


# --- context ---------------------------------------------------------------

def test_context_marks_span_and_cuts_at_whitespace():
    text = "alpha beta gamma delta epsilon zeta eta"
    s = text.index("delta")
    out = context(text, s, s + 5, width=12)
    assert out == "beta gamma ⟦delta⟧ epsilon"


def test_context_whole_text_when_short():
    assert context("a  b\nc", 3, 4, width=150) == "a ⟦b⟧ c"


# --- parse_answers / build_messages ---------------------------------------

def test_parse_answers_valid():
    content = json.dumps({"items": [{"id": 2, "general": "b"}, {"id": 1, "general": "a"}]})
    assert parse_answers(content, 3) == ["a", "b", None]


@pytest.mark.parametrize("content", ["not json", "{}", '{"items": 5}'.replace("5", "null"), "[]", ""])
def test_parse_answers_bad_json_all_none(content):
    assert parse_answers(content, 2) == [None, None]


def test_parse_answers_ignores_bad_items():
    items = [{"id": 0, "general": "zero"}, {"id": 4, "general": "big"}, {"id": True, "general": "t"},
             {"id": "1", "general": "s"}, {"id": 2, "general": 7}, "junk", {"id": 3, "general": "ok"}]
    assert parse_answers(json.dumps({"items": items}), 3) == [None, None, "ok"]


def test_parse_answers_duplicate_id_gives_none():
    items = [{"id": 1, "general": "a"}, {"id": 1, "general": "b"}, {"id": 2, "general": "c"}]
    assert parse_answers(json.dumps({"items": items}), 2) == [None, "c"]


def test_parse_answers_items_not_a_list():
    assert parse_answers(json.dumps({"items": {"id": 1}}), 1) == [None]


def test_build_messages_numbers_details():
    reqs = [GeneraliseRequest(("LOC", "enschede"), "Enschede", "LOC", "in ⟦Enschede⟧"),
            GeneraliseRequest(("DATETIME", "1999"), "1999", "DATETIME", "in ⟦1999⟧")]
    msgs = build_messages("SYS", reqs)
    assert msgs[0] == {"role": "system", "content": "SYS"}
    body = msgs[1]["content"]
    assert "1. [LOC] Enschede\n   in: in ⟦Enschede⟧" in body
    assert "2. [DATETIME] 1999" in body


# --- LlmGeneraliser --------------------------------------------------------

def make_reqs(n):
    return [GeneraliseRequest(("LOC", f"p{i}"), f"p{i}", "LOC", f"in ⟦p{i}⟧") for i in range(n)]


def fake_chat(gen):
    calls = []

    def chat(messages, schema, max_tokens, temperature):
        calls.append(messages)
        n = messages[1]["content"].count("\n   in: ")
        content = json.dumps({"items": [{"id": i, "general": f"g{i}"} for i in range(1, n + 1)]})
        return SimpleNamespace(content=content, finish_reason="stop", model=gen.model,
                               seconds=0.1, usage={"total_tokens": 3}, tokens=[])

    gen.client.chat = chat
    return calls


def test_generaliser_batches_by_batch_size_and_records():
    gen = LlmGeneraliser("some/model", batch_size=2)
    calls = fake_chat(gen)
    answers = gen(make_reqs(5), "docA")
    assert len(calls) == 3
    assert answers == ["g1", "g2", "g1", "g2", "g1"]
    assert [(r["n_requests"], r["n_answered"], r["doc_id"]) for r in gen.records] == [
        (2, 2, "docA"), (2, 2, "docA"), (1, 1, "docA")]
    assert gen.name == "gen_model_v1"


def test_generaliser_caches_identical_batches():
    gen = LlmGeneraliser("m", batch_size=10)
    calls = fake_chat(gen)
    gen(make_reqs(2), "a")
    gen(make_reqs(2), "b")
    assert len(calls) == 1
    assert len(gen.records) == 2


def test_generaliser_n_answered_counts_missing_answers():
    gen = LlmGeneraliser("m")
    gen.client.chat = lambda *a, **k: SimpleNamespace(
        content=json.dumps({"items": [{"id": 1, "general": "x"}]}), finish_reason="stop",
        model="m", seconds=0.0, usage={})
    assert gen(make_reqs(3)) == ["x", None, None]
    assert gen.records[0]["n_requests"] == 3 and gen.records[0]["n_answered"] == 1


def test_generaliser_offline_missing_cache_raises_keyerror():
    gen = LlmGeneraliser("m", offline=True)
    with pytest.raises(KeyError):
        gen(make_reqs(1))


def test_generaliser_offline_replays_saved_cache():
    online = LlmGeneraliser("m")
    fake_chat(online)
    online(make_reqs(2))
    replay = LlmGeneraliser("m", cache=dict(online.cache), offline=True)
    assert replay(make_reqs(2)) == ["g1", "g2"]


def test_generaliser_empty_requests_no_calls():
    gen = LlmGeneraliser("m", offline=True)
    assert gen([]) == [] and gen.records == []


def test_generaliser_works_as_apply_level_generaliser():
    gen = LlmGeneraliser("m")
    fake_chat(gen)
    text = "In Enschede."
    out, _ = apply_level(text, [sp(text, "Enschede", "LOC", "QUASI")], "L2", generaliser=gen)
    assert out == "In g1."


# --- token_consistency -----------------------------------------------------

def mention(eid, start, end, ident="DIRECT"):
    return {"entity_id": eid, "identifier_type": ident, "start_offset": start, "end_offset": end}


def tok(start, end, replacement, action="pseudonymise"):
    return {"start": start, "end": end, "replacement": replacement, "action": action}


def test_token_consistency_counts():
    annotation = {"entity_mentions": [
        mention("e1", 0, 5), mention("e1", 20, 25),    # consistent: both [PERSON_1]
        mention("e2", 30, 35), mention("e2", 40, 45),  # split: two tokens
        mention("e3", 50, 55), mention("e3", 60, 65),  # partly masked: second unmasked
        mention("e4", 70, 75),                         # e4 and e5 share a token: merged
        mention("e5", 80, 85),
        mention("e6", 90, 95, ident="QUASI"),          # not counted
    ]}
    log = [
        tok(0, 5, "[PERSON_1]"), tok(20, 25, "[PERSON_1]"),
        tok(30, 35, "[PERSON_2]"), tok(40, 45, "[PERSON_3]"),
        tok(50, 55, "[PERSON_4]"), tok(60, 65, "[PERSON_4]", action="keep"),
        tok(70, 75, "[PERSON_5]"), tok(80, 85, "[PERSON_5]"),
        tok(90, 95, "[LOC]", action="suppress"),
    ]
    assert token_consistency(annotation, log) == {
        "entities": 5, "consistent": 3, "split": 1, "partly_masked": 1, "merged_tokens": 1}


def test_token_consistency_overlap_semantics_and_empty():
    annotation = {"entity_mentions": [mention("e1", 10, 20)]}
    assert token_consistency(annotation, [tok(19, 30, "[X_1]")])["consistent"] == 1
    assert token_consistency(annotation, [tok(20, 30, "[X_1]")])["partly_masked"] == 1  # touching
    assert token_consistency({"entity_mentions": []}, []) == {
        "entities": 0, "consistent": 0, "split": 0, "partly_masked": 0, "merged_tokens": 0}


# --- regressions from the review of the first version ---


def test_gender_does_not_chain_through_an_untitled_name():
    # "Mrs Polat" must not join "Ali Polat", which belongs with "Mr Ali Polat"
    toks = tokens_of(["Mr Ali Polat", "Ali Polat", "Mrs Polat", "Mr Polat"])
    assert toks[0] == toks[1] == toks[3]
    assert toks[2] != toks[0]


def test_initials_alone_never_join_a_name():
    toks = tokens_of(["Mr Ahmet Yilmaz", "Mr A."])
    assert toks[0] != toks[1]


def test_single_first_name_joins_the_unique_full_name():
    toks = tokens_of(["Ross Amal", "Ross"])
    assert toks[0] == toks[1]


def test_short_form_with_other_surname_does_not_join():
    toks = tokens_of(["Ali Riza Polat", "Ali Riza"])
    assert toks[0] != toks[1]


def test_name_suffix_bracket_remark_and_case_title_dropped():
    assert person_form("Mr B. Emmerson QC") == ("m", ("b", "emmerson"))
    assert person_form("Olubukunola Obasa (“the applicant”)") == (None, ("olubukunola", "obasa"))
    assert person_form("Ünsal Öztürk v. Turkey") == (None, ("ünsal", "öztürk"))


def test_mention_with_another_type_of_a_direct_identifier_is_tokenised():
    text = "Polat came. Later Polat left. NJA 2005 p. 805 and NJA 2005 p. 805."
    spans = [sp(text, "Polat", "PERSON", "DIRECT"),
             sp(text, "Polat", "QUANTITY", "QUASI", nth=1),
             sp(text, "NJA 2005 p. 805", "QUANTITY", "DIRECT"),
             sp(text, "NJA 2005 p. 805", "CODE", "QUASI", nth=1)]
    out, log = apply_level(text, spans, "L1")
    assert out == "[PERSON_1] came. Later [PERSON_1] left. [QUANTITY_1] and [QUANTITY_1]."
    assert [e["reason"] for e in log if e["identifier_type"] == "DIRECT"][1] == \
        "quasi mention of a direct identifier"


def test_safe_generalisation_rejects_named_parts_and_direct_identifiers():
    assert safe_generalisation("Ankara State Security Court", "a court in Ankara") is None
    assert safe_generalisation("Ankara State Security Court", "a Turkish court") == "a Turkish court"
    assert safe_generalisation("Mr Demir", "the lawyer of Mr Ali Polat", ["Mr Ali Polat"]) is None
    assert safe_generalisation("Demir", "Ali's lawyer", ["Ali Demir"]) is None
    assert safe_generalisation("15 October 2004", "2004") == "2004"


def test_l2_answer_naming_a_direct_identifier_is_removed():
    text = "Mr Ali Polat hired Mr Demir."
    spans = [sp(text, "Mr Ali Polat", "PERSON", "DIRECT"), sp(text, "Mr Demir", "PERSON", "QUASI")]
    out, log = apply_level(text, spans, "L2", generaliser=lambda reqs, _: ["the lawyer of Mr Ali Polat"])
    assert out == "[PERSON_1] hired [PERSON]."
    assert log[1]["reason"] == "quasi identifier; no safe generalisation"


def test_spans_outside_the_text_are_clipped_or_dropped():
    out, _ = apply_level("abc def", [Span(-2, 2, "PERSON", identifier_type="DIRECT"),
                                     Span(10, 20, "PERSON", identifier_type="DIRECT")], "L1")
    assert out == "[PERSON_1]c def"
    assert apply_level("", [Span(0, 3, "PERSON", identifier_type="DIRECT")], "L1")[0] == ""


def test_none_score_is_treated_as_missing():
    (unit,) = merge_units("abc", [Span(0, 3, "PERSON", score=None, identifier_type="DIRECT")])
    assert math.isnan(unit.score)


# --- regressions from the second review ---


def test_initial_v_is_not_a_case_title():
    assert person_form("Mr V. Butkevych") == ("m", ("v", "butkevych"))
    assert person_form("Mrs V. Strážnická") == ("f", ("v", "strážnická"))
    toks = tokens_of(["Mr V. Butkevych", "Mr V. Ivanov"])
    assert toks[0] != toks[1]


def test_surname_after_initial_v_is_promoted():
    text = "Mr V. Butkevych sued. Butkevych lost."
    spans = [sp(text, "Mr V. Butkevych", "PERSON", "DIRECT"),
             sp(text, "Butkevych", "PERSON", "QUASI", nth=1)]
    assert apply_level(text, spans, "L1")[0] == "[PERSON_1] sued. [PERSON_1] lost."


def test_short_form_ambiguous_when_other_person_shares_surname():
    toks = tokens_of(["Mr Ali Polat", "Ali Polat", "Mrs Polat", "Polat"])
    assert toks[0] == toks[1]
    assert len({toks[0], toks[2], toks[3]}) == 3


def test_person_words_promote_only_person_mentions():
    text = "Turkey (State) applied. Ali lives in Turkey."
    spans = [sp(text, "Turkey (State)", "ORG", "DIRECT"), sp(text, "Turkey", "LOC", "QUASI", nth=1)]
    assert apply_level(text, spans, "L1")[0] == "[ORG_1] applied. Ali lives in Turkey."


def test_text_shared_by_two_direct_groups_is_not_promoted():
    text = "Mr Polat and Mrs Polat founded Polat."
    spans = [sp(text, "Mr Polat", "PERSON", "DIRECT"), sp(text, "Mrs Polat", "PERSON", "DIRECT"),
             sp(text, "Polat", "PERSON", "QUASI", nth=2)]
    out, _ = apply_level(text, spans, "L3")
    assert out == "[PERSON_1] and [PERSON_2] founded [PERSON]."


def test_l2_answer_naming_another_quasi_detail_is_removed():
    text = "He worked for Mavi Ltd in Ankara."
    spans = [sp(text, "Mavi Ltd", "ORG", "QUASI"), sp(text, "Ankara", "LOC", "QUASI")]
    out, _ = apply_level(text, spans, "L2", generaliser=lambda reqs, _: [
        "a private company in Ankara", "a city in Turkey"][: len(reqs)])
    assert out == "He worked for [ORG] in a city in Turkey."


def test_avoid_matches_whole_words_only():
    assert safe_generalisation("Ankara", "a municipality in Turkey", ["Ali"]) == \
        "a municipality in Turkey"
    assert safe_generalisation("Ankara", "a city where ali lives", ["Ali"]) is None


def test_other_quasi_year_may_still_be_the_answer():
    assert safe_generalisation("15 October 2004", "2004", names_from=["2004"]) == "2004"


def test_month_of_a_date_may_stay_in_the_answer():
    assert safe_generalisation("24 May 2001", "in May 2001") == "in May 2001"
    assert safe_generalisation("5 July 2001", "July 2001", names_from=["22 July 1999"]) == \
        "July 2001"
    # a month name that is a name still counts
    assert safe_generalisation("Mrs May", "a woman called May") is None
    assert safe_generalisation("Ankara", "in May 2001", ["Mrs May"]) is None
    # other capitalised words of a date still count
    assert safe_generalisation("Easter Monday 2001", "Easter 2001") is None


def test_decade_may_contain_the_year():
    assert safe_generalisation("1930", "the 1930s") == "the 1930s"
    assert safe_generalisation("1930", "the early 1930s") == "the early 1930s"
    assert safe_generalisation("1930", "1930") is None
    assert safe_generalisation("1930", "in 1930, the 1930s") is None
    # a decade detail is not generalised by repeating it
    assert safe_generalisation("the 1930s", "the 1930s") is None
    assert safe_generalisation("1930s", "the 1930s") is None


@pytest.mark.parametrize("original, answer", [
    ("15 October 2004", "October 15, 2004"),
    ("15 October 2004", "15/10/2004"),
    ("15 October 2004", "the 15th of Oct. 2004"),
    ("EUR 12,500", "12,500 euros"),
    ("EUR 12,500", "12.500 euros"),
    ("case 05/2001", "case 5 of 2001"),
])
def test_same_numbers_in_another_format_are_rejected(original, answer):
    assert safe_generalisation(original, answer) is None


@pytest.mark.parametrize("original, answer", [
    ("15 October 2004", "2004"),
    ("15 October 2004", "October 2004"),
    ("October 2004", "2004"),
    ("aged 34", "in his 30s"),
    ("1930", "the 1930s"),
    ("12,500 euros", "over 10,000 euros"),
])
def test_dropping_a_number_is_still_a_generalisation(original, answer):
    assert safe_generalisation(original, answer) == answer


def test_two_letter_names_count():
    assert safe_generalisation("Ankara", "the hometown of Li", ["Mr Li"]) is None
    assert safe_generalisation("Mr Wu's shop", "a shop owned by Wu") is None
    # titles and abbreviations of two letters are not names
    assert safe_generalisation("Ankara", "a city where Mr X lived", ["Mr Li"]) == \
        "a city where Mr X lived"
    assert safe_generalisation("Ankara", "a city in Turkey", ["Dr Ng"]) == "a city in Turkey"


@pytest.mark.parametrize("original, answer", [
    ("end of 1996", "1996"),
    ("mid-1960s", "the 1960s"),
    ("second half of the 1980s", "the 1980s"),
    ("Criminal Justice Act 1991", "a 1991 law"),
    ("28,000 US Dollars (USD)", "a sum in US dollars"),
])
def test_keeping_the_year_of_a_period_is_a_generalisation(original, answer):
    assert safe_generalisation(original, answer) == answer


def test_amount_that_looks_like_a_year_is_not_a_year():
    assert safe_generalisation("EUR 2,000", "2,000 euros") is None
    assert safe_generalisation("May 1996", "the fifth month of 1996, 5/1996") is None


@pytest.mark.parametrize("original, answer", [
    ("EUR 1500", "1500 euros"),            # an amount, not a year
    ("Law no. 1412", "law number 1412"),   # a number of something, not a year
    ("EUR 12,500", "12 500 euros"),        # a space as thousands separator
    ("Mr May, aged 45", "a man aged 45"),  # "May" here is no month
])
def test_amounts_and_references_are_not_years(original, answer):
    assert safe_generalisation(original, answer) is None


def test_turkish_dotted_capital_matches():
    assert safe_generalisation("Ankara", "where Şahin lived", ["ŞAHİN"]) is None
