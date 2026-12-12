"""Loader for DialogPII (Zenodo 20863452, CC BY 4.0; Garcia-Ferrero et al.).

Synthetic dialogs in 11 languages across 8 scenarios (emergency triage, medical
anamnesis, therapy, group therapy, police report, car insurance, billing, AI
dashboard), annotated per turn with character offsets over 19 entity types. The
English part has 147 dialogs. `scripts/download_data.sh` fetches it into
data/raw/dialogpii.

Each dialog is flattened into one document, "Speaker: text" per line, and the
per-turn offsets are shifted to document offsets, so the loader returns the same
`TabDocument` shape as `anon.data.tab`. Every detector, level and the official
scorer therefore work on DialogPII unchanged.

Two things DialogPII does not ship, which we add here and record in DECISIONS:

* **No DIRECT / QUASI split.** TAB's metrics need one, so `DIRECT_TYPES` below
  assigns it by entity type. Edit that set to change the split; nothing else
  depends on it.
* **No coreference.** `entity_id` is derived by grouping mentions of a dialog
  that share a coarse type and a normalised surface form. That is weaker than
  TAB's annotated `entity_id`, so pseudonym-consistency numbers on DialogPII
  measure consistency against *that* grouping, not against gold coreference.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from anon import DATA_DIR
from anon.data.tab import TabDocument

DIALOGPII_DIR = DATA_DIR / "raw" / "dialogpii" / "DialogPII"

LANGUAGES = ("EN", "AR", "DE", "FI", "FR", "HI", "ES", "IT", "PL", "PT", "TR")
SCENARIOS = ("aidashboard", "anamnesis", "billing", "carinsurance",
             "grouptherapy", "police", "therapy", "triage")
VERSIONS = ("original", "transcript")

# DialogPII's 19 fine types -> TAB's 8 coarse types, so one scorer covers both.
ENTITY_TYPE = {
    "PERSON": "PERSON",
    "PERSON_EMAIL": "CODE",
    "PERSON_SOCIAL_RELATION": "DEM",
    "PROFESSION": "DEM",
    "DATETIME_AGE": "DEM",
    "ORG": "ORG",
    "DATETIME": "DATETIME",
    "LOC_CITY": "LOC",
    "LOC_COUNTRY": "LOC",
    "LOC_STREET": "LOC",
    "LOC_HOUSENUMBER": "LOC",
    "LOC_ZIP": "LOC",
    "LOC_OTHER": "LOC",
    "CODE": "CODE",
    "CODE_PHONE": "CODE",
    "CODE_URL": "CODE",
    "QUANTITY": "QUANTITY",
    "PRODUCT": "MISC",
    "MISC": "MISC",
}

# Fine types that identify a person on their own. Ours, not DialogPII's.
DIRECT_TYPES = frozenset({
    "PERSON", "PERSON_EMAIL", "CODE", "CODE_PHONE", "CODE_URL",
    "LOC_STREET", "LOC_HOUSENUMBER", "LOC_ZIP",
})

TASK = "Mask all identifying information about the people in this conversation"


def _norm(text: str) -> str:
    """Casefolded, accent-stripped, whitespace-collapsed form, for grouping mentions."""
    stripped = "".join(c for c in unicodedata.normalize("NFKD", text)
                       if not unicodedata.combining(c))
    return " ".join(stripped.casefold().split())


def dialogpii_path(language: str, scenario: str, version: str = "original") -> Path:
    if language not in LANGUAGES:
        raise ValueError(f"unknown DialogPII language {language!r}; expected one of {LANGUAGES}")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown DialogPII scenario {scenario!r}; expected one of {SCENARIOS}")
    if version not in VERSIONS:
        raise ValueError(f"unknown DialogPII version {version!r}; expected one of {VERSIONS}")
    if version == "original":
        path = DIALOGPII_DIR / "dialogs" / language / f"{language}_{scenario}.json"
    else:
        path = (DIALOGPII_DIR / "transcripts" / language
                / f"{language}_{scenario}_transcript.json")
    if not path.exists():  # the release nests FI under FR/
        alt = path.parent.parent / language / path.name
        if alt.exists():
            return alt
        raise FileNotFoundError(f"{path} not found; run scripts/download_data.sh first")
    return path


def _flatten(turns: list[dict]) -> tuple[str, list[tuple[dict, int]]]:
    """One document per dialog: "Speaker: text" lines, with per-turn offset shifts."""
    lines: list[str] = []
    shifted: list[tuple[dict, int]] = []
    cursor = 0
    for turn in turns:
        prefix = f"{turn['speaker']}: "
        lines.append(prefix + turn["text"])
        for ann in turn.get("annotations", []):
            shifted.append((ann, cursor + len(prefix)))
        cursor += len(prefix) + len(turn["text"]) + 1  # +1 for the newline
    return "\n".join(lines), shifted


def speaker_prefix_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of the "Person1:" labels this loader adds when flattening.

    The labels are scaffolding, not part of DialogPII, so nothing in them is gold and a
    detector firing there is neither right nor wrong. Scoring drops those spans: without
    it GLiNER tags every speaker label as a person, 2,828 of its 7,755 spans on the
    English set, and its precision is punished for an artefact of our own file format.
    """
    spans: list[tuple[int, int]] = []
    cursor = 0
    for line in text.split("\n"):
        head, sep, _ = line.partition(": ")
        if sep and head and " " not in head:
            spans.append((cursor, cursor + len(head) + 1))  # includes the colon
        cursor += len(line) + 1
    return spans


def drop_speaker_prefixes(text: str, spans):
    """Spans that lie wholly inside a speaker label, removed."""
    labels = speaker_prefix_spans(text)
    return [s for s in spans
            if not any(start <= s.start and s.end <= end for start, end in labels)]


def _mentions(doc_id: str, text: str, shifted: list[tuple[dict, int]]) -> list[dict]:
    mentions: list[dict] = []
    entity_ids: dict[tuple[str, str], str] = {}
    for i, (ann, offset) in enumerate(shifted, start=1):
        fine = ann["type"]
        coarse = ENTITY_TYPE.get(fine, "MISC")
        start, end = ann["start"] + offset, ann["end"] + offset
        if text[start:end] != ann["text"]:
            raise ValueError(
                f"{doc_id}: offset {start}:{end} is {text[start:end]!r}, "
                f"annotated as {ann['text']!r}"
            )
        key = (coarse, _norm(ann["text"]))
        entity_ids.setdefault(key, f"{doc_id}_e{len(entity_ids) + 1}")
        mentions.append({
            "entity_type": coarse,
            "dialogpii_type": fine,  # the fine label, kept for error analysis
            "entity_mention_id": f"{doc_id}_em{i}",
            "start_offset": start,
            "end_offset": end,
            "span_text": ann["text"],
            "edit_type": "derived",
            "identifier_type": "DIRECT" if fine in DIRECT_TYPES else "QUASI",
            "entity_id": entity_ids[key],
            "confidential_status": "NOT_CONFIDENTIAL",
        })
    return mentions


def load_dialogpii(language: str = "EN", scenarios: tuple[str, ...] | None = None,
                   version: str = "original") -> list[TabDocument]:
    """DialogPII dialogs as documents, one per dialog, in a fixed order."""
    documents: list[TabDocument] = []
    for scenario in (scenarios or SCENARIOS):
        raw = json.loads(dialogpii_path(language, scenario, version).read_text(encoding="utf-8"))
        for dialog in raw["dialogs"]:
            doc_id = f"{language}_{scenario}_{dialog['chat_number']}"
            text, shifted = _flatten(dialog["dialog"]["turns"])
            documents.append(TabDocument(
                doc_id=doc_id,
                text=text,
                task=TASK,
                # one "annotator": the labels come from how the data was built
                annotations={"construction": {"entity_mentions":
                                              _mentions(doc_id, text, shifted)}},
            ))
    return documents
