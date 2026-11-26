from anon.detectors.base import Span, merge_overlapping


def test_merge_overlapping_unions_and_sorts():
    spans = [Span(10, 15, "X"), Span(0, 3, "X"), Span(12, 20, "X"), Span(20, 22, "X"), Span(5, 5, "X")]
    assert merge_overlapping(spans) == [(0, 3), (10, 22)]


def test_token_chunks_cover_all_tokens_within_limit():
    from anon.detectors.gliner_detector import _TOKEN, token_chunks

    text = "One, two (three). Four five-six seven: eight nine ten.\nEleven twelve. " + "w, " * 23
    chunks = token_chunks(text, max_tokens=5)
    tokens = lambda t: _TOKEN.findall(t)
    assert all(len(tokens(text[s:e])) <= 5 for s, e in chunks)
    assert [t for s, e in chunks for t in tokens(text[s:e])] == tokens(text)
