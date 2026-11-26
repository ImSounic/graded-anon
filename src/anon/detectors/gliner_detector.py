"""GLiNER zero-shot span detector, run over long documents in word-limited chunks.

GLiNER takes the entity labels as natural-language prompts. The default label set
covers TAB's eight entity types (PERSON, CODE, LOC, ORG, DEM, DATETIME, QUANTITY, MISC).
GLiNER truncates input at 384 of its own tokens (words and single punctuation marks),
so documents are split at sentence boundaries into chunks of at most `max_tokens`
such tokens, counted with GLiNER's own splitting rule, and offsets are mapped back.
"""

from __future__ import annotations

from anon.detectors.base import Span
from anon.detectors.chunking import TOKEN as _TOKEN  # noqa: F401  (re-exported for tests)
from anon.detectors.chunking import token_chunks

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
