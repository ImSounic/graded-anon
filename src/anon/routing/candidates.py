"""Candidate units for review routing, and the gold mentions they must cover.

Every detector's spans on a document are pooled and spans that overlap are merged into one
*unit*: the stretch of text a reviewer would see highlighted and decide on. A unit records
which detectors proposed it and the LLM's scores for it. Units never overlap each other, so
every character is covered by at most one unit.

A gold mention is masked when its characters are covered by masked units, using TAB's rule
(`data/raw/tab/evaluation.py`, `is_mention_masked`): spaces, punctuation, titles such as
"Mr" and function words such as "the" may stay uncovered. TAB decides function words with
spaCy part-of-speech tags; here a fixed word list stands in for them, so no model is needed.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from anon import RESULTS_DIR
from anon.data.tab import TabDocument, load_tab, load_tab_dev_part

LLM_RUN = "llm_Qwen3.5-9B_v3_doc_filt"
BASELINES = ("gliner_t0.3", "spacy_trf", "spacy_lg", "presidio_default")
DETECTORS = ("llm", *BASELINES)

# From TAB's evaluation.py, plus a fixed list standing in for its part-of-speech test
# (determiners, prepositions, conjunctions, particles).
CHARACTERS_TO_IGNORE = set(" ,.-;:/&()[]–'\" ’“”")
TOKENS_TO_IGNORE = {"mr", "mrs", "ms", "no", "nr", "about"}
FUNCTION_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "of", "in", "on", "at", "to", "for",
    "from", "by", "with", "into", "under", "over", "and", "or", "nor", "but", "not", "as",
    "'s", "’s",
}
_WORD = re.compile(r"\w+|['’]s\b")  # "Prosecutor’s" -> "Prosecutor", "’s"


@dataclass
class Unit:
    """Merged, overlapping detector spans: what the reviewer sees as one item."""

    start: int
    end: int
    detectors: set[str] = field(default_factory=set)
    llm_p: float = math.nan  # highest LLM score of the LLM spans in the unit
    llm_direct: bool = False  # the LLM called one of its spans DIRECT
    llm_doc_wide: bool = False  # every LLM span in the unit was masked document-wide only
    correct: bool = False  # overlaps a gold DIRECT/QUASI mention of any annotator
    score: float = math.nan  # filled in by a scorer


@dataclass(frozen=True)
class GoldMention:
    """A gold span some annotator marked DIRECT or QUASI (unique offsets over annotators)."""

    start: int
    end: int
    n_direct: int  # annotators who marked these offsets DIRECT
    n_quasi: int  # annotators who marked them QUASI
    required: tuple[int, ...]  # character offsets that must be covered to count as masked


@dataclass
class DocCandidates:
    doc_id: str
    units: list[Unit]
    gold: list[GoldMention]


def required_offsets(text: str, start: int, end: int) -> tuple[int, ...]:
    """Offsets of a mention that must be masked: TAB's rule without spaCy."""
    skip = set()
    for m in _WORD.finditer(text, start, end):
        # A capital "A" not followed by a space is an initial or part of a code ("Mr A.
        # Spielmann", "247-A"), which TAB's tagger counts as a proper noun, not an article.
        if m.group() == "A" and not text[m.end():m.end() + 1].isspace():
            continue
        if m.group().lower() in TOKENS_TO_IGNORE | FUNCTION_WORDS:
            skip.update(range(m.start(), m.end()))
    return tuple(i for i in range(start, end)
                 if i not in skip and text[i] not in CHARACTERS_TO_IGNORE)


def gold_mentions(doc: TabDocument) -> list[GoldMention]:
    counts: dict[tuple[int, int], list[int]] = {}
    for ann in doc.annotations.values():
        seen = set()
        for m in ann["entity_mentions"]:
            key = (m["start_offset"], m["end_offset"], m["identifier_type"])
            if m["identifier_type"] not in ("DIRECT", "QUASI") or key in seen:
                continue
            seen.add(key)  # one vote per annotator and offsets
            c = counts.setdefault(key[:2], [0, 0])
            c[0 if m["identifier_type"] == "DIRECT" else 1] += 1
    return [GoldMention(s, e, nd, nq, required_offsets(doc.text, s, e))
            for (s, e), (nd, nq) in sorted(counts.items())]


def build_units(spans: dict[str, list], gold: list[GoldMention]) -> list[Unit]:
    """Merge overlapping spans of all detectors into units.

    `spans` maps a detector name to its spans on one document: `[start, end, ...]`; LLM spans
    are `[start, end, type, DIRECT|QUASI, score, doc_wide]`. Spans that only touch stay apart.
    """
    flat = sorted(((s[0], s[1], det, s) for det, ss in spans.items() for s in ss
                   if s[1] > s[0]), key=lambda t: (t[0], t[1]))
    units: list[Unit] = []
    llm_local: list[bool] = []  # per unit: some LLM span in it was found in its own chunk
    for start, end, det, raw in flat:
        if units and start < units[-1].end:
            u = units[-1]
            u.end = max(u.end, end)
        else:
            u = Unit(start, end)
            units.append(u)
            llm_local.append(False)
        u.detectors.add(det)
        if det == "llm":
            score = raw[4]
            if score is not None and not (score <= u.llm_p):  # nan-safe max
                u.llm_p = float(score)
            u.llm_direct |= raw[3] == "DIRECT"
            llm_local[-1] |= not raw[5]
    for u, local in zip(units, llm_local):
        u.llm_doc_wide = "llm" in u.detectors and not local
        u.correct = any(g.start < u.end and u.start < g.end for g in gold)
    return units


def load_spans(part: str, run: str) -> dict[str, list]:
    path = RESULTS_DIR / "runs" / f"tab_{part}_{run}" / "spans.json"
    return json.loads(path.read_text(encoding="utf-8"))


def candidates_from(docs: list[TabDocument], run_prefix: str,
                    detectors: tuple[str, ...] = BASELINES,
                    llm_run: str = LLM_RUN) -> list[DocCandidates]:
    """Units and gold mentions for any corpus whose detector runs are on disk.

    `run_prefix` names the runs: "tab_dev_calib" reads results/runs/tab_dev_calib_<detector>,
    "dialogpii" reads results/runs/dialogpii_<detector>. Documents the runs do not cover are
    skipped rather than counted as empty, which would quietly flatter the miss rate.
    """
    runs = {}
    for d in detectors:
        name = llm_run if d == "llm" else d
        path = RESULTS_DIR / "runs" / f"{run_prefix}_{name}" / "spans.json"
        if not path.exists():
            raise FileNotFoundError(
                f"no run for detector {d!r} on {run_prefix!r} ({path}). Routing needs the"
                f" same detectors on both corpora, or the agreement score means different"
                f" things on each.")
        runs[d] = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for doc in docs:
        if not any(doc.doc_id in runs[d] for d in detectors):
            continue
        gold = gold_mentions(doc)
        units = build_units({d: runs[d].get(doc.doc_id, []) for d in detectors}, gold)
        out.append(DocCandidates(doc.doc_id, units, gold))
    return out


def load_candidates(part: str, detectors: tuple[str, ...] = DETECTORS,
                    llm_run: str = LLM_RUN) -> list[DocCandidates]:
    """Units and gold mentions of every document in `dev_tune`, `dev_calib` or `test`."""
    docs = load_tab("test") if part == "test" else load_tab_dev_part(part)
    return candidates_from(docs, f"tab_{part}", detectors, llm_run)


def catch_scores(doc: DocCandidates) -> list[float]:
    """Per gold mention, the highest threshold at which it is still fully masked.

    A mention is masked when every required character lies in a masked unit, so its catch
    score is the lowest unit score over its required characters, and 0 when some required
    character lies in no unit (no detector proposed it). With the keep threshold t, the
    mention is missed exactly when its catch score is below t. A mention made only of
    ignorable characters (a bare "no") counts as masked, as in TAB, so it gets 1.0.
    """
    cover = {}
    for u in doc.units:
        for i in range(u.start, u.end):
            cover[i] = u.score
    out = []
    for g in doc.gold:
        out.append(min((cover.get(i, 0.0) for i in g.required), default=1.0))
    return out
