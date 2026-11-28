import json
import math

import pytest

from anon.detectors.llm_detector import SCHEMA, entity_scores, find_mentions, is_generic


def test_find_mentions_exact_and_bounded():
    text = "Application no. 19652/04 was lodged in 1965 by Mr Polat; Mr Polat appealed."
    year = text.index("1965 by")
    first, second = text.index("Mr Polat"), text.rindex("Mr Polat")
    assert find_mentions("1965", text) == [(year, year + 4)]  # not inside 19652/04
    assert find_mentions("Mr Polat", text) == [(first, first + 8), (second, second + 8)]


def test_find_mentions_loose_whitespace_case_and_quotes():
    text = "the  Court of\nCassation upheld O’Halloran's claim"
    court, name = text.index("Court"), text.index("O’Halloran")
    assert find_mentions("court of cassation", text) == [(court, text.index(" upheld"))]
    assert find_mentions("O'Halloran", text) == [(name, name + len("O’Halloran"))]
    assert find_mentions("Ankara", text) == []


def test_entity_scores_from_token_logprobs():
    entities = [{"text": "Mr Polat", "type": "PERSON", "identifier": "DIRECT"},
                {"text": "1965", "type": "DATETIME", "identifier": "QUASI"}]
    content = json.dumps({"entities": entities})
    # Split content into tokens of 3 characters, each with its own log-probability.
    pieces = [content[i:i + 3] for i in range(0, len(content), 3)]
    tokens = [(p, -0.01 * i) for i, p in enumerate(pieces)]
    scores = entity_scores(content, tokens, 2)

    start = content.index("Mr Polat")
    first = start // 3
    last = (start + len("Mr Polat") - 1) // 3
    expected = [-0.01 * i for i in range(first, last + 1)]
    assert math.isclose(scores[0]["p_first"], math.exp(expected[0]))
    assert math.isclose(scores[0]["p_mean"], math.exp(sum(expected) / len(expected)))
    assert math.isclose(scores[0]["p_min"], math.exp(min(expected)))
    assert set(scores[1]) == {"p_first", "p_mean", "p_min", "p_type", "p_identifier"}


def test_entity_scores_empty_when_tokens_do_not_match():
    content = json.dumps({"entities": [{"text": "x", "type": "MISC", "identifier": "QUASI"}]})
    assert entity_scores(content, [("nope", 0.0)], 1) == [{}]


def test_schema_types_match_tab():
    item = SCHEMA["properties"]["entities"]["items"]["properties"]
    assert set(item["type"]["enum"]) == {
        "PERSON", "CODE", "LOC", "ORG", "DEM", "DATETIME", "QUANTITY", "MISC"}


def test_detector_end_to_end_with_fake_server():
    from anon.detectors.llm_detector import LlmDetector
    from anon.llm.client import ChatResult

    text = "The applicant, Mr Polat, was born in 1965 in Ankara. Mr Polat was arrested."
    reply = json.dumps({"entities": [
        {"text": "Mr Polat", "type": "PERSON", "identifier": "DIRECT"},
        {"text": "Ankara", "type": "LOC", "identifier": "QUASI"},
        {"text": "Izmir", "type": "LOC", "identifier": "QUASI"},  # not in text
    ]})

    class FakeClient:
        def chat(self, messages, schema, max_tokens=0, temperature=0.0):
            assert "Person to protect: Cengiz Polat" in messages[1]["content"]
            return ChatResult(reply, [(c, -0.1) for c in reply], "stop", "fake", 0.0, {})

    det = LlmDetector("fake", base_url="http://unused")
    det.client = FakeClient()
    spans = det.detect(text, person="Cengiz Polat", doc_id="d1")

    got = sorted((text[s.start:s.end], s.identifier_type) for s in spans)
    assert got == [("Ankara", "QUASI"), ("Mr Polat", "DIRECT"), ("Mr Polat", "DIRECT")]
    assert all(math.isclose(s.score, math.exp(-0.1)) for s in spans)
    (record,) = det.records
    assert record["parse_ok"] and record["n_entities"] == 3 and record["n_unmatched"] == 1

    # The same passage is answered from the cache the second time.
    det.client = None
    assert len(det.detect(text, person="Cengiz Polat")) == 3


def test_truncated_output_does_not_crash_and_counts_as_parse_failure():
    from anon.detectors.llm_detector import LlmDetector
    from anon.llm.client import ChatResult

    cut = '{"entities": [{"text": "Mr Pol'
    assert entity_scores(cut, [(c, -0.1) for c in cut], 0) == []

    class FakeClient:
        def chat(self, messages, schema, max_tokens=0, temperature=0.0):
            return ChatResult(cut, [(c, -0.1) for c in cut], "length", "fake", 0.0, {})

    det = LlmDetector("fake", base_url="http://unused")
    det.client = FakeClient()
    assert det.detect("Mr Polat lives in Ankara.") == []
    assert det.records[0]["parse_ok"] is False


def test_scores_survive_trimmed_content_and_end_token():
    content = json.dumps({"entities": [{"text": "Ankara", "type": "LOC", "identifier": "QUASI"}]})
    tokens = [(c, -0.2) for c in content] + [("\n", -0.01), ("<|im_end|>", 0.0)]
    (score,) = entity_scores(content, tokens, 1)
    assert math.isclose(score["p_first"], math.exp(-0.2))


def test_unscored_spans_are_nan_not_certain():
    from anon.detectors.llm_detector import LlmDetector
    from anon.llm.client import ChatResult

    reply = json.dumps({"entities": [{"text": "Ankara", "type": "LOC", "identifier": "QUASI"}]})

    class FakeClient:  # no token log-probabilities returned
        def chat(self, messages, schema, max_tokens=0, temperature=0.0):
            return ChatResult(reply, [], "stop", "fake", 0.0, {})

    det = LlmDetector("fake", base_url="http://unused")
    det.client = FakeClient()
    (span,) = det.detect("He moved to Ankara.")
    assert math.isnan(span.score)


def test_offline_replay_refuses_to_call_the_server():
    import pytest

    from anon.detectors.llm_detector import LlmDetector

    det = LlmDetector("fake", base_url="http://unused", offline=True)
    with pytest.raises(KeyError):
        det.detect("He moved to Ankara.")


# --- document-wide masking ("propagate") -----------------------------------------------


def _doc_detector(replies, propagate=True, **kwargs):
    """Detector whose fake model answers per chunk: `replies` maps a substring of the
    passage to (entities, logprob); logprob None means no token log-probabilities."""
    from anon.detectors.llm_detector import LlmDetector
    from anon.llm.client import ChatResult

    class FakeClient:
        def chat(self, messages, schema, max_tokens=0, temperature=0.0):
            passage = messages[1]["content"]
            for marker, (entities, lp) in replies.items():
                if marker in passage:
                    reply = json.dumps({"entities": entities})
                    tokens = [] if lp is None else [(c, lp) for c in reply]
                    return ChatResult(reply, tokens, "stop", "fake", 0.0, {})
            reply = json.dumps({"entities": []})
            return ChatResult(reply, [(c, -0.1) for c in reply], "stop", "fake", 0.0, {})

    det = LlmDetector("fake", base_url="http://unused", max_chunk_tokens=5, propagate=propagate,
                      **kwargs)
    det.client = FakeClient()
    return det


def _ent(text, type_="PERSON", identifier="DIRECT"):
    return {"text": text, "type": type_, "identifier": identifier}


# Two chunks at max_chunk_tokens=5: one sentence each.
TWO = "Mr Polat lives here. Then Mr Polat left."
# Three chunks: one sentence each.
THREE = "Polat spoke. Then Polat sat. Later Polat ran."


def test_propagation_masks_name_in_other_chunk():
    replies = {"lives here": ([_ent("Mr Polat")], -0.1)}  # chunk 2 not listed
    second = TWO.rindex("Mr Polat")

    spans = _doc_detector(replies).detect(TWO)
    extra = [s for s in spans if s.source.endswith("+doc")]
    assert [(s.start, s.end) for s in extra] == [(second, second + 8)]
    assert extra[0].identifier_type == "DIRECT" and extra[0].label == "PERSON"

    plain = _doc_detector(replies, propagate=False)
    assert [(s.start, s.end) for s in plain.detect(TWO)] == [(0, 8)]
    assert plain.n_propagated == 0


def test_no_duplicate_span_when_listed_in_both_chunks():
    replies = {"Mr Polat": ([_ent("Mr Polat")], -0.1)}  # matches both chunks
    det = _doc_detector(replies)
    spans = det.detect(TWO)
    assert len(spans) == 2 and det.n_propagated == 0
    assert not any(s.source.endswith("+doc") for s in spans)


def test_propagated_span_takes_best_listing_by_score():
    replies = {
        "Polat spoke": ([_ent("Polat", "PERSON", "DIRECT")], -2.0),
        "Then Polat": ([_ent("polat", "ORG", "QUASI")], -0.1),  # same key, more confident
    }
    det = _doc_detector(replies)
    spans = det.detect(THREE)
    (extra,) = [s for s in spans if s.source.endswith("+doc")]
    assert extra.start == THREE.rindex("Polat")
    assert (extra.label, extra.identifier_type) == ("ORG", "QUASI")
    assert math.isclose(extra.score, math.exp(-0.1))
    assert det.n_propagated == 1


def test_scored_listing_beats_nan_in_either_order():
    for nan_first in (True, False):
        nan, scored = ([_ent("Polat", "PERSON", "DIRECT")], None), ([_ent("Polat", "ORG", "QUASI")], -0.5)
        first, second = (nan, scored) if nan_first else (scored, nan)
        det = _doc_detector({"Polat spoke": first, "Then Polat": second})
        (extra,) = [s for s in det.detect(THREE) if s.source.endswith("+doc")]
        assert (extra.label, extra.identifier_type) == ("ORG", "QUASI")
        assert math.isclose(extra.score, math.exp(-0.5))


def test_entity_not_found_in_its_own_chunk_is_not_propagated():
    # The model lists "Polat" for chunk 1, which does not contain it, but chunk 2 does.
    text = "He lives here. Then Polat left."
    det = _doc_detector({"lives here": ([_ent("Polat")], -0.1)})
    assert det.detect(text) == []
    assert det.n_propagated == 0
    assert det.records[0]["n_unmatched"] == 1


def test_name_suffix_doc_only_when_propagating():
    from anon.detectors.llm_detector import LlmDetector

    on = LlmDetector("org/m", base_url="http://unused", propagate=True)
    off = LlmDetector("org/m", base_url="http://unused")
    assert on.name == "llm_m_v1_doc" and off.name == "llm_m_v1"


# --- propagation matches case, whitespace and word boundaries ---------------------------

TITLE = "CASE OF POLAT v. TURKEY. Then Polat sat. Later Polat ran."  # 4 chunks at 5 tokens


def _doc_spans(det, text):
    return {(s.start, s.end): s for s in det.detect(text) if s.source.endswith("+doc")}


def test_propagation_ignores_case_and_uses_best_score():
    replies = {
        "CASE OF": ([_ent("POLAT")], -0.1),  # high score
        "Then Polat": ([_ent("Polat")], -2.0),  # low score
    }
    det = _doc_detector(replies)
    extra = _doc_spans(det, TITLE)
    later = TITLE.rindex("Polat")
    assert list(extra) == [(later, later + 5)]  # only the unlisted chunk gets "+doc"
    assert math.isclose(extra[(later, later + 5)].score, math.exp(-0.1))


def test_title_case_listing_masks_body_occurrences():
    det = _doc_detector({"CASE OF": ([_ent("POLAT")], -0.1)})
    extra = _doc_spans(det, TITLE)
    body = [m for m in (TITLE.index("Polat"), TITLE.rindex("Polat"))]
    assert sorted(extra) == [(i, i + 5) for i in body]
    assert all(math.isclose(s.score, math.exp(-0.1)) for s in extra.values())
    assert det.n_propagated == 2


def test_propagation_ignores_whitespace_differences():
    for gap in ("  ", "\n"):
        text = f"Mr Polat lives here. Then he met Mr{gap}Polat again."
        det = _doc_detector({"lives here": ([_ent("Mr Polat")], -0.1)})
        extra = _doc_spans(det, text)
        i = text.index("Mr" + gap)
        assert list(extra) == [(i, i + 2 + len(gap) + 5)]


def test_propagation_respects_word_boundaries():
    text = "Polat spoke. He went to Polatli. Then Polat sat."
    det = _doc_detector({"Polat spoke": ([_ent("Polat")], -0.1)})
    extra = _doc_spans(det, text)
    last = text.rindex("Polat")
    assert list(extra) == [(last, last + 5)]  # "Polatli" is left alone
    assert det.n_propagated == 1


def test_propagation_keeps_common_words_that_match_a_name():
    text = "Mr May lodged it. The court may refuse. MAY v. TURKEY."
    det = _doc_detector({"lodged it": ([_ent("May")], -0.1)})
    found = {text[s:e] for s, e in _doc_spans(det, text)}
    assert found == {"MAY"}  # the title form is masked, the verb "may" is not


def test_all_capitals_listing_masks_capitalised_not_lowercase():
    text = "CASE OF CAN v. TURKEY. Mr Can lodged it. The applicant can appeal."
    det = _doc_detector({"CASE OF": ([_ent("CAN")], -0.1)})
    found = sorted(text[s:e] for s, e in _doc_spans(det, text))
    assert found == ["Can"]


# --- generic-term filter -----------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "the applicant", "The first applicant", "applicants", "the Government",
    "the respondent Government", "the Court", "court", "the Convention", "Article 6 § 1",
    "Articles 6 and 13", "Rule 59", "Protocol No. 11", "section 78 of PACE",
    "Deputy Registrar", "the Grand Chamber", "European Court of Human Rights",
    "the  applicant",
])
def test_is_generic_drops_roles_and_legal_references(text):
    assert is_generic(text)


@pytest.mark.parametrize("text", [
    "Court of Cassation", "Ankara State Security Court", "Mr Polat", "the applicant's wife",
    "Commission for Racial Equality", "Protocol of the hearing", "Government House",
])
def test_is_generic_keeps_specific_names(text):
    assert not is_generic(text)


# Chunk 1 "Mr Polat, the applicant" lists both; "the applicant" recurs in the last chunk.
ROLE = "Mr Polat, the applicant, lost. Then the applicant left."
ROLE_REPLY = {"Mr Polat,": ([_ent("the applicant", "PERSON", "DIRECT"), _ent("Mr Polat")], -0.1)}


def test_filter_generic_drops_listed_roles_and_never_propagates_them():
    for propagate in (False, True):
        det = _doc_detector(ROLE_REPLY, propagate=propagate, filter_generic=True)
        spans = det.detect(ROLE)
        assert {ROLE[s.start:s.end] for s in spans} == {"Mr Polat"}
        assert det.n_filtered == 1 and det.records[0]["n_filtered"] == 1


def test_generic_roles_are_masked_without_the_filter():
    det = _doc_detector(ROLE_REPLY, propagate=False)
    assert "the applicant" in {ROLE[s.start:s.end] for s in det.detect(ROLE)}
    assert det.n_filtered == 0 and det.records[0]["n_filtered"] == 0


def test_name_suffixes_for_filter():
    from anon.detectors.llm_detector import LlmDetector

    both = LlmDetector("org/m", base_url="http://unused", propagate=True, filter_generic=True)
    filt = LlmDetector("org/m", base_url="http://unused", filter_generic=True)
    assert both.name == "llm_m_v1_doc_filt" and filt.name == "llm_m_v1_filt"


@pytest.mark.parametrize("text", ["Chambers", "Courts", "Section 5 of Ankara Central Prison",
                                  "Section 3 Ltd", "Block 4 of the prison"])
def test_is_generic_keeps_surnames_and_places_that_look_generic(text):
    assert not is_generic(text)


# --- cut-off output: salvage, partial scores, repeated items ------------------------------

A = {"text": "Ankara", "type": "LOC", "identifier": "QUASI"}
B = {"text": "Mr Polat", "type": "PERSON", "identifier": "DIRECT"}


def _items(*entities):
    return ", ".join(json.dumps(e) for e in entities)


def _tokens(content):
    """One token per character, each with a different log-probability."""
    return [(c, -0.01 * (i % 50 + 1)) for i, c in enumerate(content)]


def test_salvage_cut_off_loop_keeps_complete_items():
    from anon.detectors.llm_detector import salvage_entities

    content = '{"entities": [' + _items(A, B, B, B) + ', {"text": "B'
    assert salvage_entities(content) == [A, B, B, B]


@pytest.mark.parametrize("tail", ['{"tex', '{"text": "Ank', '{"text": "Ankara", "type": "LO',
                                  '{"text": "Ankara", "type": "LOC", "identifier": "QUASI"',
                                  ""])
def test_salvage_cut_inside_key_or_between_items(tail):
    from anon.detectors.llm_detector import salvage_entities

    for sep in (", ", ","):
        assert salvage_entities('{"entities": [' + _items(A, B) + sep + tail) == [A, B]


@pytest.mark.parametrize("content", [
    '{"entities": [', '{"entities":[', ' \n{"entities": [  ', "", "[]", '{"entit',
    '{"other": [{"text": "a", "type": "LOC", "identifier": "QUASI"}',
    'Here: {"entities": [{"text": "a", "type": "LOC", "identifier": "QUASI"}'])
def test_salvage_returns_nothing_without_complete_entities_start(content):
    from anon.detectors.llm_detector import salvage_entities

    assert salvage_entities(content) == []


def test_salvage_stops_at_invalid_item():
    from anon.detectors.llm_detector import salvage_entities

    no_id = {"text": "x", "type": "LOC"}
    num = {"text": 5, "type": "LOC", "identifier": "QUASI"}
    null = {"text": "x", "type": None, "identifier": "QUASI"}
    for bad in (no_id, num, null, ["not", "a", "dict"], "string", 7):
        assert salvage_entities('{"entities": [' + _items(A, bad, B) + ', {"te') == [A]
    assert salvage_entities('{"entities": [' + _items(no_id, A)) == []


def test_salvage_allows_whitespace_and_newlines():
    from anon.detectors.llm_detector import salvage_entities

    content = ('  \n{ "entities" :\n[\n  ' + json.dumps(A) + ' ,\n\n  ' + json.dumps(B)
               + '\n  ,\n  {"text": "Mr')
    assert salvage_entities(content) == [A, B]


def test_salvage_of_complete_json_returns_all_items():
    from anon.detectors.llm_detector import salvage_entities

    assert salvage_entities(json.dumps({"entities": [A, B]})) == [A, B]


def test_field_values_stops_at_unterminated_string():
    from anon.detectors.llm_detector import _field_values

    fields = _field_values('{"entities": [{"text": "Ankara", "type": "LO')
    assert len(fields["text"]) == 1 and fields["type"] == [] and fields["identifier"] == []


def test_partial_scores_match_scores_of_the_complete_output():
    full = '{"entities": [' + _items(A, B, {"text": "1965", "type": "DATETIME",
                                               "identifier": "QUASI"}) + "]}"
    cut = '{"entities": [' + _items(A, B) + ', {"text": "1965", "type": "DATE'
    complete = entity_scores(full, _tokens(full), 3)
    got = entity_scores(cut, _tokens(cut), 2, partial=True)
    assert len(got) == 2 and all(got)
    for g, c in zip(got, complete):
        assert g == pytest.approx(c)


def test_partial_scores_with_only_complete_items_and_unfinished_text():
    cut = '{"entities": [' + _items(A) + ', {"text": "Mr Pol'
    (score,) = entity_scores(cut, _tokens(cut), 1, partial=True)
    assert set(score) == {"p_first", "p_mean", "p_min", "p_type", "p_identifier"}


def test_partial_scores_are_dropped_when_a_text_field_is_misaligned():
    # A duplicate "text" key shifts every field after it; counts alone would not notice.
    from anon.detectors.llm_detector import salvage_entities

    cut = ('{"entities": [{"text": "x", "text": "Mr Polat", "type": "PERSON", '
           '"identifier": "DIRECT"}, ' + _items(B) + ', {"te')
    ents = salvage_entities(cut)
    texts = [e["text"] for e in ents]
    assert texts == ["Mr Polat", B["text"]]
    assert entity_scores(cut, _tokens(cut), 2, partial=True, texts=texts) == [{}, {}]
    good = '{"entities": [' + _items(A, B) + ', {"te'
    texts = [A["text"], B["text"]]
    assert all(entity_scores(good, _tokens(good), 2, partial=True, texts=texts))


def test_extra_fields_without_partial_give_no_scores():
    cut = '{"entities": [' + _items(A, B) + ', {"text": "1965", "type": "DATE'
    assert entity_scores(cut, _tokens(cut), 2) == [{}, {}]


def test_partial_with_fewer_fields_than_entities_gives_no_scores():
    cut = '{"entities": [' + _items(A, B) + ', {"te'
    assert entity_scores(cut, _tokens(cut), 3, partial=True) == [{}, {}, {}]
    assert entity_scores(cut, _tokens(cut), 3) == [{}, {}, {}]


def test_first_of_each_keeps_first_occurrence_order_and_score():
    from anon.detectors.llm_detector import first_of_each

    entities = [B, A, dict(B, type="MISC"), B, A]
    scores = [{"p_first": 0.9}, {"p_first": 0.8}, {"p_first": 0.1}, {"p_first": 0.2},
              {"p_first": 0.3}]
    kept, kept_scores = first_of_each(entities, scores)
    assert kept == [B, A] and kept[0] is entities[0]
    assert kept_scores == [{"p_first": 0.9}, {"p_first": 0.8}]


def test_first_of_each_compares_exact_text_only():
    from anon.detectors.llm_detector import first_of_each

    entities = [_ent("Mr X"), _ent("Mr  X"), _ent("mr x"), _ent("Mr X")]
    kept, kept_scores = first_of_each(entities, [{}, {}, {}, {}])
    assert [e["text"] for e in kept] == ["Mr X", "Mr  X", "mr x"]
    assert len(kept_scores) == 3
    assert first_of_each([], []) == ([], [])


def _raw_detector(content, finish="length", **kwargs):
    from anon.detectors.llm_detector import LlmDetector
    from anon.llm.client import ChatResult

    class FakeClient:
        def chat(self, messages, schema, max_tokens=0, temperature=0.0):
            return ChatResult(content, _tokens(content), finish, "fake", 0.0, {})

    det = LlmDetector("fake", base_url="http://unused", **kwargs)
    det.client = FakeClient()
    return det


CHUNK = "Mr Polat lives in Ankara. Mr Polat left."


def test_detect_salvages_cut_off_loop():
    content = '{"entities": [' + _items(A, B, B, B) + ', {"text": "B'
    det = _raw_detector(content)
    spans = det.detect(CHUNK)
    assert sorted(CHUNK[s.start:s.end] for s in spans) == ["Ankara", "Mr Polat", "Mr Polat"]
    assert len({(s.start, s.end) for s in spans}) == 3
    assert not any(math.isnan(s.score) for s in spans)
    (record,) = det.records
    assert record["parse_ok"] is False and record["salvaged"] is True
    assert record["n_listed"] == 4 and record["n_entities"] == 2
    assert len(record["scores"]) == 2 and all(record["scores"])


def test_detect_well_formed_repeat_adds_no_duplicate_spans():
    content = json.dumps({"entities": [B, A, B]})
    det = _raw_detector(content, finish="stop")
    spans = det.detect(CHUNK)
    assert sorted((s.start, s.end) for s in spans) == sorted(set((s.start, s.end) for s in spans))
    assert len(spans) == 3
    (record,) = det.records
    assert record["parse_ok"] is True and record["salvaged"] is False
    assert record["n_listed"] == 3 and record["n_entities"] == 2


def test_detect_unusable_output_yields_nothing_and_not_salvaged():
    det = _raw_detector('{"entit')
    assert det.detect(CHUNK) == []
    (record,) = det.records
    assert record["parse_ok"] is False and record["salvaged"] is False
    assert record["n_listed"] == 0 and record["n_entities"] == 0


def test_detect_cut_right_after_array_start_is_not_salvaged():
    det = _raw_detector('{"entities": [')
    assert det.detect(CHUNK) == []
    assert det.records[0]["salvaged"] is False


def test_detect_replays_salvaged_record_from_cache():
    content = '{"entities": [' + _items(A, B, B) + ', {"te'
    first = _raw_detector(content)
    expected = first.detect(CHUNK)
    replay = _raw_detector("", cache=first.cache, offline=True)
    replay.client = None
    assert [(s.start, s.end) for s in replay.detect(CHUNK)] == [(s.start, s.end) for s in expected]
    assert replay.records[0]["salvaged"] is True
