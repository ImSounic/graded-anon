from anon.detectors.base import Span, merge_overlapping


def test_merge_overlapping_unions_and_sorts():
    spans = [Span(10, 15, "X"), Span(0, 3, "X"), Span(12, 20, "X"), Span(20, 22, "X"), Span(5, 5, "X")]
    assert merge_overlapping(spans) == [(0, 3), (10, 22)]


def test_word_chunks_cover_all_words_within_limit():
    import re

    from anon.detectors.gliner_detector import word_chunks

    text = "One two three. Four five six seven eight nine ten.\nEleven twelve. " + "w " * 23
    chunks = word_chunks(text, max_words=5)
    assert all(len(text[s:e].split()) <= 5 for s, e in chunks)
    assert [w for s, e in chunks for w in text[s:e].split()] == text.split()
    assert all(re.match(r"\S", text[s]) for s, e in chunks)
