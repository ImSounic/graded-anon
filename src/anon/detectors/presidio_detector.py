"""Microsoft Presidio baseline.

`default` matches Presidio's shipped configuration (spaCy en_core_web_lg, ORG ignored).
`with_org` additionally keeps ORG entities, matching TAB's "Presidio + ORG" row.
"""

from __future__ import annotations

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

from anon.detectors.base import Span

_DEFAULT_IGNORE = [
    "ORGANIZATION",
    "CARDINAL",
    "EVENT",
    "LANGUAGE",
    "LAW",
    "MONEY",
    "ORDINAL",
    "PERCENT",
    "PRODUCT",
    "QUANTITY",
    "WORK_OF_ART",
]


def _nlp_config(include_org: bool) -> dict:
    ignore = [label for label in _DEFAULT_IGNORE if not (include_org and label == "ORGANIZATION")]
    return {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
        "ner_model_configuration": {
            "model_to_presidio_entity_mapping": {
                "PER": "PERSON",
                "PERSON": "PERSON",
                "NORP": "NRP",
                "FAC": "LOCATION",
                "LOC": "LOCATION",
                "GPE": "LOCATION",
                "LOCATION": "LOCATION",
                "ORG": "ORGANIZATION",
                "ORGANIZATION": "ORGANIZATION",
                "DATE": "DATE_TIME",
                "TIME": "DATE_TIME",
            },
            "low_confidence_score_multiplier": 0.4,
            "low_score_entity_names": [],
            "labels_to_ignore": ignore,
        },
    }


class PresidioDetector:
    def __init__(self, variant: str = "default", score_threshold: float = 0.0):
        if variant not in ("default", "with_org"):
            raise ValueError(f"unknown Presidio variant {variant!r}")
        self.name = f"presidio_{variant}"
        self.score_threshold = score_threshold
        nlp_engine = NlpEngineProvider(
            nlp_configuration=_nlp_config(include_org=variant == "with_org")
        ).create_engine()
        self.analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

    def detect(self, text: str) -> list[Span]:
        results = self.analyzer.analyze(
            text=text, language="en", score_threshold=self.score_threshold
        )
        return [
            Span(start=r.start, end=r.end, label=r.entity_type, score=float(r.score), source=self.name)
            for r in results
        ]
