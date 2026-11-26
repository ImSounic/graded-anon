"""GLiNER zero-shot span detector, run over long documents in word-limited chunks.

GLiNER takes the entity labels as natural-language prompts. The default label set
covers TAB's eight entity types (PERSON, CODE, LOC, ORG, DEM, DATETIME, QUANTITY, MISC).
GLiNER truncates input at 384 of its own tokens (words and single punctuation marks),
so documents are split at sentence boundaries into chunks of at most `max_tokens`
such tokens, counted with GLiNER's own splitting rule, and offsets are mapped back.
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
# Same pattern as gliner.data_processing.tokenizer.WhitespaceTokenSplitter.
_TOKEN = re.compile(r"\w+(?:[-_]\w+)*|\S")


def token_chunks(text: str, max_tokens: int) -> list[tuple[int, int]]:
    """Split text into (start, end) character ranges of at most max_tokens GLiNER tokens,
    cutting at sentence boundaries where possible."""
    sentences, pos = [], 0
    for m in _SENTENCE_END.finditer(text):
        sentences.append((pos, m.start()))
        pos = m.end()
    sentences.append((pos, len(text)))

    pieces = []  # (start, end, n_tokens); long sentences are cut by tokens
    for start, end in sentences:
        tokens = [(start + t.start(), start + t.end()) for t in _TOKEN.finditer(text[start:end])]
        for i in range(0, len(tokens), max_tokens):
            group = tokens[i : i + max_tokens]
            pieces.append((group[0][0], group[-1][1], len(group)))

    chunks: list[tuple[int, int]] = []
    cur_start, cur_end, cur_tokens = None, None, 0
    for start, end, n in pieces:
        if cur_start is not None and cur_tokens + n > max_tokens:
            chunks.append((cur_start, cur_end))
            cur_start, cur_tokens = None, 0
        if cur_start is None:
            cur_start = start
        cur_end, cur_tokens = end, cur_tokens + n
    if cur_start is not None:
        chunks.append((cur_start, cur_end))
    return chunks


class GlinerDetector:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        labels: dict[str, str] | None = None,
        threshold: float = 0.5,
        max_tokens: int = 350,
        device: str | None = None,
    ):
        import torch
        from gliner import GLiNER

        self.labels = labels or DEFAULT_LABELS
        self.threshold = threshold
        self.max_tokens = max_tokens
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GLiNER.from_pretrained(model).to(device)
        self.name = f"gliner_t{threshold:g}"

    def detect(self, text: str) -> list[Span]:
        spans = []
        for start, end in token_chunks(text, self.max_tokens):
            chunk = text[start:end]
            for e in self.model.predict_entities(chunk, list(self.labels), threshold=self.threshold):
                spans.append(
                    Span(start + e["start"], start + e["end"], self.labels[e["label"]],
                         score=float(e["score"]), source=self.name)
                )
        return spans
