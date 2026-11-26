import json
import math

from anon.detectors.llm_detector import SCHEMA, entity_scores, find_mentions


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
