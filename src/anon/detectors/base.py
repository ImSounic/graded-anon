"""Common span type and detector interface shared by all detectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Span:
    start: int  # character offset, inclusive
    end: int  # character offset, exclusive
    label: str  # detector's own entity type, e.g. PERSON, DATE_TIME
    score: float = 1.0  # detector confidence in [0, 1]; used later for routing
    source: str = ""  # which detector produced it
    identifier_type: str | None = None  # DIRECT / QUASI / None when the detector does not say


class Detector(Protocol):
    name: str

    def detect(self, text: str) -> list[Span]: ...


def merge_overlapping(spans: list[Span]) -> list[tuple[int, int]]:
    """Union of character intervals, sorted. This is what gets masked."""
    intervals = sorted((s.start, s.end) for s in spans if s.end > s.start)
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]
