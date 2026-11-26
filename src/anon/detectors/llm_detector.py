"""Local-LLM span detector.

For each sentence-aligned chunk of a document the model returns, under a JSON schema,
the strings that identify (DIRECT) or could help identify (QUASI) the protected person.
Each string is then found in the chunk to get character offsets, so the model never
has to produce offsets itself. Strings that cannot be found are counted, not guessed.

Confidence: the log-probabilities of the generated tokens give, per item, the
probability of the first token of its text (`p_first`, the default score), the
geometric mean and the minimum over its text tokens, and the probability of the
identifier label. These are the raw scores that conformal routing later thresholds.

Every model response is kept (`records`) so scores can be recomputed without asking
the model again, and a cache of earlier records can be passed in to replay a run.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from json.decoder import scanstring
from pathlib import Path

from anon.detectors.base import Span
from anon.detectors.chunking import token_chunks
from anon.llm.client import ChatClient

PROMPT_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"

ENTITY_TYPES = ["PERSON", "CODE", "LOC", "ORG", "DEM", "DATETIME", "QUANTITY", "MISC"]
IDENTIFIER_TYPES = ["DIRECT", "QUASI"]

SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "type": {"type": "string", "enum": ENTITY_TYPES},
                    "identifier": {"type": "string", "enum": IDENTIFIER_TYPES},
                },
                "required": ["text", "type", "identifier"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}

SCORE_KINDS = ("p_first", "p_mean", "p_min")
TEMPERATURE = 0.0
MISSING_SCORE = float("nan")  # never 1.0: an unscored span must not look certain


def load_prompt(version: str) -> str:
    return (PROMPT_DIR / f"detect_{version}.txt").read_text().strip()


def build_messages(system_prompt: str, passage: str, person: str | None) -> list[dict]:
    who = f"Person to protect: {person}\n\n" if person else ""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{who}Passage:\n<<<\n{passage}\n>>>"},
    ]


# ---------------------------------------------------------------------------
# Scores from token log-probabilities


_FIELD = re.compile(r'"(text|type|identifier)"\s*:\s*"')


def _field_values(content: str) -> dict[str, list[tuple[int, int]]]:
    """Character extents (inside the quotes) of each text/type/identifier value, in order."""
    out: dict[str, list[tuple[int, int]]] = {"text": [], "type": [], "identifier": []}
    pos = 0
    while (m := _FIELD.search(content, pos)) is not None:
        _, end = scanstring(content, m.end())
        out[m.group(1)].append((m.end(), end - 1))
        pos = end
    return out


def entity_scores(content: str, tokens: list[tuple[str, float]], n_entities: int) -> list[dict]:
    """Per-entity confidence scores; an empty dict for an entity that cannot be scored.

    Field positions are found in the concatenated token texts rather than in `content`,
    so the mapping still holds when the server trims whitespace, appends an end token,
    or shows a split multi-byte character as a replacement character (the JSON keys and
    quotes are ASCII and always sit in whole tokens)."""
    if n_entities == 0:
        return []
    joined = "".join(t for t, _ in tokens)
    if not tokens or not joined.strip():
        return [{} for _ in range(n_entities)]
    starts, pos = [], 0
    for tok, _ in tokens:
        starts.append(pos)
        pos += len(tok)

    def overlapping(lo: int, hi: int) -> list[float]:
        hi = max(hi, lo + 1)  # an empty value still has a closing-quote token
        return [lp for (tok, lp), s in zip(tokens, starts) if s < hi and s + len(tok) > lo]

    try:
        fields = _field_values(joined)
    except ValueError:  # an unterminated string, e.g. output cut off at max_tokens
        return [{} for _ in range(n_entities)]
    if any(len(v) != n_entities for v in fields.values()):
        return [{} for _ in range(n_entities)]
    scores = []
    for (ts, te), (ys, ye), (is_, ie) in zip(fields["text"], fields["type"], fields["identifier"]):
        lps = overlapping(ts, te)
        scores.append({
            "p_first": math.exp(lps[0]),
            "p_mean": math.exp(sum(lps) / len(lps)),
            "p_min": math.exp(min(lps)),
            "p_type": math.exp(overlapping(ys, ye)[0]),
            "p_identifier": math.exp(overlapping(is_, ie)[0]),
        })
    return scores


# ---------------------------------------------------------------------------
# Finding model strings in the passage

_QUOTES = {"'": "['’‘`]", "’": "['’‘`]", "‘": "['’‘`]", '"': '["“”]', "“": '["“”]', "”": '["“”]'}


def _loose_pattern(s: str) -> re.Pattern:
    parts = []
    for word in s.split():
        parts.append("".join(_QUOTES.get(c, re.escape(c)) for c in word))
    return re.compile(r"\s+".join(parts), re.IGNORECASE)


def _bounded(text: str, start: int, end: int) -> bool:
    """Reject matches that start or end inside a word (e.g. "1965" in "19652/04")."""
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return not (text[start].isalnum() and before.isalnum()) and not (
        text[end - 1].isalnum() and after.isalnum()
    )


def find_mentions(needle: str, text: str) -> list[tuple[int, int]]:
    """All non-overlapping occurrences of needle in text: exact first, then ignoring case,
    whitespace and quote style."""
    needle = needle.strip()
    if not needle:
        return []
    found = []
    for m in re.finditer(re.escape(needle), text):
        if _bounded(text, m.start(), m.end()):
            found.append((m.start(), m.end()))
    if not found:
        for m in _loose_pattern(needle).finditer(text):
            if _bounded(text, m.start(), m.end()):
                found.append((m.start(), m.end()))
    return found


# ---------------------------------------------------------------------------


class LlmDetector:
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        prompt_version: str = "v1",
        max_chunk_tokens: int = 400,
        score_kind: str = "p_first",
        max_output_tokens: int = 2048,
        cache: dict[str, dict] | None = None,
        offline: bool = False,
        name: str | None = None,
    ):
        if score_kind not in SCORE_KINDS:
            raise ValueError(f"score_kind must be one of {SCORE_KINDS}")
        self.model = model
        self.client = ChatClient(model, base_url) if base_url else ChatClient(model)
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)
        self.max_chunk_tokens = max_chunk_tokens
        self.score_kind = score_kind
        self.max_output_tokens = max_output_tokens
        self.cache = cache or {}
        self.offline = offline  # replay only: a passage missing from the cache is an error
        self.records: list[dict] = []
        self.name = name or f"llm_{model.split('/')[-1]}_{prompt_version}"

    def _key(self, passage: str, person: str | None) -> str:
        raw = json.dumps([self.model, self.prompt_version, self.system_prompt, SCHEMA,
                          self.max_output_tokens, TEMPERATURE, passage, person])
        return hashlib.sha1(raw.encode()).hexdigest()

    def _ask(self, passage: str, person: str | None) -> dict:
        key = self._key(passage, person)
        if key in self.cache:
            return self.cache[key]
        if self.offline:
            raise KeyError("passage not in the replay cache; settings differ from the saved run")
        result = self.client.chat(
            build_messages(self.system_prompt, passage, person), SCHEMA,
            max_tokens=self.max_output_tokens, temperature=TEMPERATURE,
        )
        record = {
            "key": key, "model": result.model, "prompt": self.prompt_version,
            "content": result.content, "tokens": result.tokens,
            "finish_reason": result.finish_reason, "seconds": result.seconds,
            "usage": result.usage,
        }
        self.cache[key] = record
        return record

    def detect(self, text: str, person: str | None = None, doc_id: str = "") -> list[Span]:
        spans: list[Span] = []
        for c_start, c_end in token_chunks(text, self.max_chunk_tokens):
            passage = text[c_start:c_end]
            record = dict(self._ask(passage, person), doc_id=doc_id, chunk=[c_start, c_end])
            try:
                entities = json.loads(record["content"])["entities"]
            except (json.JSONDecodeError, KeyError, TypeError):
                entities = None
            record["parse_ok"] = entities is not None
            entities = entities or []
            scores = entity_scores(record["content"], record["tokens"], len(entities))
            unmatched = 0
            for ent, sc in zip(entities, scores):
                hits = find_mentions(ent["text"], passage)
                unmatched += not hits
                for s, e in hits:
                    spans.append(Span(
                        c_start + s, c_start + e, ent["type"],
                        score=sc.get(self.score_kind, MISSING_SCORE), source=self.name,
                        identifier_type=ent["identifier"],
                    ))
            record.update(n_entities=len(entities), n_unmatched=unmatched, scores=scores)
            self.records.append(record)
        return spans
