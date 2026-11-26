from anon.detectors.base import Span, merge_overlapping


def test_merge_overlapping_unions_and_sorts():
    spans = [Span(10, 15, "X"), Span(0, 3, "X"), Span(12, 20, "X"), Span(20, 22, "X"), Span(5, 5, "X")]
    assert merge_overlapping(spans) == [(0, 3), (10, 22)]
