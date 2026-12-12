"""Local-LLM span detector.

For each sentence-aligned chunk of a document the model returns, under a JSON schema,
the strings that identify (DIRECT) or could help identify (QUASI) the protected person.
Each string is then found in the chunk to get character offsets, so the model never
has to produce offsets itself. Strings that cannot be found are counted, not guessed.
With `propagate=True`, a string found in one chunk is also masked wherever else it occurs
in the document, with the best score it was given. Output cut off at the length limit
(a repetition loop) keeps its complete items, and a string listed twice in one chunk
counts once.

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

# Strings the prompts say not to list, which the model lists anyway: generic roles and
# institutions, and references to legal provisions. TAB annotates these NO_MASK. Matched
# against the whole listed string, so "Court of Cassation" or "Ankara State Security
# Court" are kept.
GENERIC = re.compile(
    r"""^(the\s+)?
        ((first|second|third|fourth|fifth|sixth|\d+(st|nd|rd|th))\s+)?
        ((respondent\s+)?government|applicants?|court|commission|convention
         |(deputy\s+|section\s+)?registrar|(grand\s+)?chamber|committee\s+of\s+ministers
         |respondent\s+state
         |european\s+(court|commission)\s+of\s+human\s+rights
         |european\s+convention\s+on\s+human\s+rights)$
      |^(articles?|rules?|sections?|protocol|paragraphs?|§)\s*(no\.\s*)?\d""",
    re.IGNORECASE | re.VERBOSE,
)
# "Section 5 of Ankara Central Prison" is a place, not a provision.
_NOT_A_PROVISION = re.compile(
    r"\b(prison|block|wing|ward|cell|street|road|avenue|ltd|limited|inc|plc)\b", re.IGNORECASE)


def is_generic(text: str) -> bool:
    text = " ".join(text.split())
    return GENERIC.search(text) is not None and not _NOT_A_PROVISION.search(text)


SCORE_KINDS = ("p_first", "p_mean", "p_min")
TEMPERATURE = 0.0
MISSING_SCORE = float("nan")  # never 1.0: an unscored span must not look certain


def load_prompt(version: str) -> str:
    return (PROMPT_DIR / f"detect_{version}.txt").read_text(encoding="utf-8").strip()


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
        try:
            _, end = scanstring(content, m.end())
        except ValueError:  # unterminated: the output was cut off inside this value
            break
        out[m.group(1)].append((m.end(), end - 1))
        pos = end
    return out


def entity_scores(content: str, tokens: list[tuple[str, float]], n_entities: int,
                  partial: bool = False, texts: list[str] | None = None) -> list[dict]:
    """Per-entity confidence scores; an empty dict for an entity that cannot be scored.

    Field positions are found in the concatenated token texts rather than in `content`,
    so the mapping still holds when the server trims whitespace, appends an end token,
    or shows a split multi-byte character as a replacement character (the JSON keys and
    quotes are ASCII and always sit in whole tokens).

    `partial`: the entities are the complete items salvaged from cut-off output, so the
    output may hold fields of one more, unfinished item after them; if their `texts`
    are given and a scored text differs from them, nothing is scored."""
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

    fields = _field_values(joined)
    if any(len(v) < n_entities or (len(v) > n_entities and not partial)
           for v in fields.values()):
        return [{} for _ in range(n_entities)]
    if partial:  # complete items come first, in order; drop the unfinished one
        fields = {k: v[:n_entities] for k, v in fields.items()}
        # Count checks cannot catch a misalignment before the cut, so check each text.
        if texts is not None and any(scanstring(joined, ts)[0] != text
                                     for (ts, _), text in zip(fields["text"], texts)):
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


_ARRAY_START = re.compile(r'\s*\{\s*"entities"\s*:\s*\[')
_SEPARATOR = re.compile(r"\s*,?\s*")


def salvage_entities(content: str) -> list[dict]:
    """The complete items of an `entities` array whose output was cut off.

    At temperature 0 the model sometimes repeats one item until the output limit, so
    the JSON never closes; the items before the cut are still well formed."""
    m = _ARRAY_START.match(content)
    if m is None:
        return []
    decoder, pos, items = json.JSONDecoder(), m.end(), []
    while True:
        pos = _SEPARATOR.match(content, pos).end()
        try:
            item, pos = decoder.raw_decode(content, pos)
        except json.JSONDecodeError:
            return items
        if not (isinstance(item, dict)
                and all(isinstance(item.get(k), str) for k in ("text", "type", "identifier"))):
            return items
        items.append(item)


def first_of_each(entities: list[dict], scores: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop items whose text repeats an earlier item of the same chunk (with its score):
    a repeated string would only add the same spans again."""
    seen, kept_e, kept_s = set(), [], []
    for ent, sc in zip(entities, scores):
        if ent["text"] not in seen:
            seen.add(ent["text"])
            kept_e.append(ent)
            kept_s.append(sc)
    return kept_e, kept_s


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
        propagate: bool = False,
        filter_generic: bool = False,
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
        # Document-wide masking: a string the model listed in any chunk is also masked
        # wherever else it occurs in the document (chunks are detected independently).
        self.propagate = propagate
        self.n_propagated = 0  # spans added by propagation, over all documents
        # Drop listed strings that are generic roles or legal references (GENERIC).
        self.filter_generic = filter_generic
        self.n_filtered = 0  # listed strings dropped by the filter, over all documents
        self.records: list[dict] = []
        self.name = name or (
            f"llm_{model.split('/')[-1]}_{prompt_version}"
            + ("_doc" if propagate else "") + ("_filt" if filter_generic else "")
        )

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
        # normalised string -> [best (score, type, identifier), every spelling it was listed as]
        listed: dict[str, list] = {}
        for c_start, c_end in token_chunks(text, self.max_chunk_tokens):
            passage = text[c_start:c_end]
            record = dict(self._ask(passage, person), doc_id=doc_id, chunk=[c_start, c_end])
            try:
                entities = json.loads(record["content"])["entities"]
            except (json.JSONDecodeError, KeyError, TypeError):
                entities = None
            record["parse_ok"] = entities is not None
            # Output that never closed (usually a loop cut off at the output limit) still
            # holds complete items before the cut.
            salvaged = [] if entities is not None else salvage_entities(record["content"])
            record["salvaged"] = bool(salvaged)
            entities = entities if entities is not None else salvaged
            scores = entity_scores(record["content"], record["tokens"], len(entities),
                                   partial=bool(salvaged), texts=[e["text"] for e in entities])
            n_listed = len(entities)
            entities, scores = first_of_each(entities, scores)
            unmatched = filtered = 0
            for ent, sc in zip(entities, scores):
                if self.filter_generic and is_generic(ent["text"]):
                    filtered += 1
                    continue
                hits = find_mentions(ent["text"], passage)
                unmatched += not hits
                score = sc.get(self.score_kind, MISSING_SCORE)
                for s, e in hits:
                    spans.append(Span(
                        c_start + s, c_start + e, ent["type"],
                        score=score, source=self.name, identifier_type=ent["identifier"],
                    ))
                if hits:  # only strings that are really in the text are propagated
                    key = " ".join(ent["text"].split()).casefold()
                    entry = listed.setdefault(key, [None, set()])
                    entry[1].add(ent["text"])
                    if entry[0] is None or _better(score, entry[0][0]):
                        entry[0] = (score, ent["type"], ent["identifier"])
            self.n_filtered += filtered
            record.update(n_listed=n_listed, n_entities=len(entities), n_unmatched=unmatched,
                          n_filtered=filtered, scores=scores)
            self.records.append(record)
        if self.propagate:
            spans += self._propagated(text, spans, listed)
        return spans

    def _propagated(self, text: str, spans: list[Span], listed: dict) -> list[Span]:
        """Spans for occurrences of listed strings that no chunk-level span already covers
        exactly. The search ignores whitespace and quote style, stays word-bounded, covers
        every spelling the string was listed as, and allows case differences only between
        a capitalised form and its all-capitals title form (see `_case_ok`). Each span takes the best score, type and
        identifier the string was given; its source ends in "+doc" because that score
        was given to another occurrence, not to this one."""
        taken = {(s.start, s.end) for s in spans}
        extra = []
        for (score, label, identifier), spellings in listed.values():
            for spelling in sorted(spellings):
                for m in _loose_pattern(spelling.strip()).finditer(text):
                    s, e = m.start(), m.end()
                    if (_bounded(text, s, e) and _case_ok(spelling, text[s:e])
                            and (s, e) not in taken):
                        taken.add((s, e))
                        extra.append(Span(s, e, label, score=score, source=self.name + "+doc",
                                          identifier_type=identifier))
        self.n_propagated += len(extra)
        return extra


def _case_ok(spelling: str, found: str) -> bool:
    """Whether a case-insensitive match may be masked document-wide.

    "POLAT" (a judgment title) and "Polat" (the body) are the same name, but a listed
    surname "May" or "Can" must not mask the words "may" and "can"."""
    if found.isupper():
        return True  # title form of whatever was listed
    letters = [c for c in found if c.isalpha()]
    if spelling.isupper():
        return bool(letters) and letters[0].isupper()  # "POLAT" listed: "Polat", not "polat"
    return letters == [c for c in spelling if c.isalpha()]  # otherwise same case exactly


def _better(score: float, current: float) -> bool:
    """Higher score wins; any real score beats a missing (NaN) one."""
    if math.isnan(score):
        return False
    return math.isnan(current) or score > current
