"""GLiNER zero-shot span detector, run over long documents in word-limited chunks.

GLiNER takes the entity labels as natural-language prompts. The default label set
covers TAB's eight entity types (PERSON, CODE, LOC, ORG, DEM, DATETIME, QUANTITY, MISC).
GLiNER truncates input at about 384 words, so documents are split at sentence
boundaries into chunks of at most `max_words` words and offsets are mapped back.
"""

from __future__ import annotations

import re

from anon.detectors.base import Span

DEFAULT_MODEL = "urchade/gliner_multi_pii-v1"

# Prompt label -> TAB entity type (kept for later per-type analysis).
DEFAULT_LABELS = {
    "person": "PERSON",
    "organization": "ORG",
    "location": "LOC",
    "address": "LOC",
    "date": "DATETIME",
    "time": "DATETIME",
    "nationality": "DEM",
    "occupation": "DEM",
    "age": "DEM",
    "ethnicity": "DEM",
    "religion": "DEM",
    "case number": "CODE",
    "identification number": "CODE",
    "phone number": "CODE",
    "email address": "CODE",
    "monetary amount": "QUANTITY",
}

_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+|\n+")
_WORD = re.compile(r"\S+")


def word_chunks(text: str, max_words: int) -> list[tuple[int, int]]:
    """Split text into (start, end) character ranges of at most max_words words,
    cutting at sentence boundaries where possible."""
    sentences, pos = [], 0
    for m in _SENTENCE_END.finditer(text):
        sentences.append((pos, m.start()))
        pos = m.end()
    sentences.append((pos, len(text)))

    pieces = []  # (start, end, n_words); long sentences are cut by words
    for start, end in sentences:
        words = [(start + w.start(), start + w.end()) for w in _WORD.finditer(text[start:end])]
        for i in range(0, len(words), max_words):
            group = words[i : i + max_words]
            pieces.append((group[0][0], group[-1][1], len(group)))

    chunks: list[tuple[int, int]] = []
    cur_start, cur_end, cur_words = None, None, 0
    for start, end, n in pieces:
        if cur_start is not None and cur_words + n > max_words:
            chunks.append((cur_start, cur_end))
            cur_start, cur_words = None, 0
        if cur_start is None:
            cur_start = start
        cur_end, cur_words = end, cur_words + n
    if cur_start is not None:
        chunks.append((cur_start, cur_end))
    return chunks


class GlinerDetector:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        labels: dict[str, str] | None = None,
        threshold: float = 0.5,
        max_words: int = 250,
        device: str | None = None,
    ):
        import torch
        from gliner import GLiNER

        self.labels = labels or DEFAULT_LABELS
        self.threshold = threshold
        self.max_words = max_words
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GLiNER.from_pretrained(model).to(device)
        self.name = f"gliner_t{threshold:g}"

    def detect(self, text: str) -> list[Span]:
        spans = []
        for start, end in word_chunks(text, self.max_words):
            chunk = text[start:end]
            for e in self.model.predict_entities(chunk, list(self.labels), threshold=self.threshold):
                spans.append(
                    Span(start + e["start"], start + e["end"], self.labels[e["label"]],
                         score=float(e["score"]), source=self.name)
                )
        return spans
