"""spaCy NER "mask everything" baseline.

Matches the "Neural NER" row of Pilan et al. (2022, Section 7.1): spaCy's RoBERTa
pipeline trained on OntoNotes v5 (en_core_web_trf), masking every entity it finds,
except that CARDINAL is masked only when it has at least four digits.
`en_core_web_lg` is available as a cheaper CPU variant.
"""

from __future__ import annotations

import re

import spacy

from anon.detectors.base import Span

_FOUR_DIGITS = re.compile(r"(?:\D*\d){4}")


class SpacyNerDetector:
    def __init__(self, model: str = "en_core_web_trf", use_gpu: bool = True):
        if use_gpu:
            spacy.prefer_gpu()
        self.nlp = spacy.load(model, disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
        self.name = f"spacy_{model.removeprefix('en_core_web_')}"

    def detect(self, text: str) -> list[Span]:
        doc = self.nlp(text)
        return [
            Span(ent.start_char, ent.end_char, ent.label_, source=self.name)
            for ent in doc.ents
            if ent.label_ != "CARDINAL" or _FOUR_DIGITS.match(ent.text)
        ]
