"""Anonymisation levels L1–L3 applied to detected spans, with a decision log.

- L1: direct identifiers become consistent typed tokens ("[PERSON_1]"); indirect (quasi)
  identifiers stay as they are.
- L2: as L1, and every quasi identifier is replaced by a truthful, less specific
  description ("Enschede" -> "a city in the Netherlands") from a generaliser (the LLM, see
  `generalise.py`). When no safe description comes back, the span is removed as in L3
  and the log says so.
- L3: as L1, and every quasi identifier is replaced by its type ("[LOC]").

L2 and L3 change the same spans, every span marked QUASI, and differ only in generalising
versus removing (docs/DECISIONS.md, 2026-12-03).

Spans may overlap (chunk-level and document-wide spans, or several detectors). Overlapping
spans become one unit. A unit is DIRECT if any of its spans is DIRECT or has no identifier
type: a detector that does not tell the two apart (NER) masks everything it finds.

Consistent tokens: units with the same type and the same text, ignoring case, spacing and
surrounding punctuation, share a token. For PERSON, a shorter form of a name joins the
longer name it is part of, if there is exactly one and it ends in the same surname or the
shorter form is a single word ("Mr Polat", "Ali" and "Ali Polat" join "Ali Rıza Polat";
with "Ali Polat" and "Ayse Polat" both present, "Polat" gets its own token). Titles are dropped from the name but kept as a
gender hint: "Mrs Polat" never joins a group that has a "Mr" in it. Initials match
("G. O'Halloran" joins "Gerard O'Halloran"), but initials alone ("Mr A.") never join a
name, because ECHR texts use letters as pseudonyms for other people. Names whose gender
the titles do not show can still be merged wrongly ("Mr A. Polat" joins "Ayse Polat").
Generalisations are shared the same way, so one place is described the same everywhere.
If any mention of a DIRECT identifier is marked QUASI, or carries another type, it is
tokenised too: keeping "Polat" while "Mr Polat" became [PERSON_1] would undo the token.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

from anon.detectors.base import Span

LEVELS = ("L1", "L2", "L3")

_TITLE = re.compile(r"^(mr|mrs|ms|miss|mx|dr|prof|professor|judge|sir|dame|lady|lord)\.?\s+",
                    re.IGNORECASE)
_EDGE = " \t\n.,;:'\"()[]{}‘’“”"


@dataclass(frozen=True)
class Unit:
    """One stretch of text to decide on: one span, or several overlapping ones merged."""
    start: int
    end: int
    text: str
    label: str
    identifier_type: str  # DIRECT or QUASI
    score: float  # best score of its spans; NaN when none was scored
    sources: tuple[str, ...]


@dataclass(frozen=True)
class GeneraliseRequest:
    key: tuple[str, str]  # (label, normalised text): one request per distinct detail
    text: str  # the detail as first written in the document
    label: str
    context: str  # text around its first occurrence, the detail marked ⟦like this⟧


# A generaliser gets the distinct quasi details of one document and returns, per request,
# a description or None when it has no safe one.
Generaliser = Callable[[list[GeneraliseRequest], str], list[str | None]]


def merge_units(text: str, spans: list[Span]) -> list[Unit]:
    """Merge overlapping spans (touching ones stay separate) into units, sorted by start.
    Spans are clipped to the text; empty ones are dropped."""
    n = len(text)
    clipped = (replace(s, start=max(0, s.start), end=min(n, s.end)) for s in spans)
    ordered = sorted((s for s in clipped if s.end > s.start), key=lambda s: (s.start, -s.end))
    clusters: list[list[Span]] = []
    end = -1
    for s in ordered:
        if clusters and s.start < end:
            clusters[-1].append(s)
            end = max(end, s.end)
        else:
            clusters.append([s])
            end = s.end
    units = []
    for group in clusters:
        start, stop = group[0].start, max(s.end for s in group)
        direct = [s for s in group if s.identifier_type != "QUASI"]
        ident = "DIRECT" if direct else "QUASI"
        lead = max(direct or group, key=lambda s: s.end - s.start)  # first longest wins
        scores = [s.score for s in group if s.score is not None and not math.isnan(s.score)]
        units.append(Unit(
            start, stop, text[start:stop], lead.label, ident,
            max(scores) if scores else math.nan, tuple(sorted({s.source for s in group})),
        ))
    return units


_QUOTES = str.maketrans("‘’‛`“”", "\'\'\'\'\"\"")


def normalise(text: str) -> str:
    """Case, spacing, quote style and surrounding punctuation ignored."""
    return " ".join(text.translate(_QUOTES).split()).strip(_EDGE).casefold()


_MALE = {"mr", "sir", "lord"}
_FEMALE = {"mrs", "ms", "miss", "dame", "lady"}
_SUFFIXES = {"qc", "kc", "jr", "sr", "ii", "iii"}


def person_form(text: str) -> tuple[str | None, tuple[str, ...]]:
    """(gender from the title, or None; the name's words without titles)."""
    # Not part of the name: a remark in brackets, or a case title after a lower-case "v."
    # ("Öztürk v. Turkey"; "Mr V. Butkevych" has an initial, which is capitalised).
    text = re.split(r"\s*\(|\s+v\.?\s+(?=[^\W\d_])", text, maxsplit=1)[0].strip(_EDGE) or text
    key, gender = normalise(text), None
    while (m := _TITLE.match(key)) and m.end() < len(key):
        title = m.group(1)
        gender = "m" if title in _MALE else "f" if title in _FEMALE else gender
        key = key[m.end():]
    words = (w.strip(_EDGE) for w in re.split(r"[\s.]+", key))  # "D.Walton" = "D. Walton"
    words = [w[:-2] if w.endswith("'s") and len(w) > 3 else w for w in words]  # possessive
    words = [w for w in words if w]
    while len(words) > 1 and words[-1] in _SUFFIXES:
        words.pop()
    return gender, tuple(words)


def _same_word(short: str, long: str) -> bool:
    """Equal, or `short` is the initial of `long` ("g" and "gerard")."""
    return short == long or (len(short) == 1 and long.startswith(short))


def _within(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    """Whether the words of `short` appear in `long` in the same order (initials match)."""
    i = 0
    for w in long:
        if i < len(short) and _same_word(short[i], w):
            i += 1
    return i == len(short)


def _information(form: tuple) -> tuple[int, int, int]:
    gender, words = form
    return len(words), sum(len(w) > 1 for w in words), gender is not None


def _covers(a: tuple, b: tuple) -> bool:
    """Whether name form `a` is a fuller form of `b` (same person, more information)."""
    (ga, wa), (gb, wb) = a, b
    if ga and gb and ga != gb:
        return False
    return _within(wb, wa) and _information(a) > _information(b)


def _canonical_names(forms: set[tuple]) -> dict[tuple, tuple]:
    """Each name form -> the fullest form of its person, or itself when that is ambiguous.

    Forms are visited from most to least information. A form joins the group of the one
    fullest form that covers it if both end in the same full surname (or the form is one
    word, such as a first name used alone) and no form in that
    group has a title of the other gender, so a chain through an untitled form ("Mrs
    Polat" -> "Ali Polat" -> "Mr Ali Polat") cannot join two genders."""
    canon: dict[tuple, tuple] = {}
    genders: dict[tuple, set[str]] = {}  # canonical form -> titled genders in its group
    order = sorted(forms, key=lambda f: (_information(f), f[1], f[0] or ""), reverse=True)
    for f in order:
        # Groups of the fuller forms (all visited before f); more than one is ambiguous,
        # even when one of them holds a form that another group's form covers.
        groups = {canon[a] for a in forms if _covers(a, f)}
        target = next(iter(groups)) if len(groups) == 1 else None
        last = f[1][-1]
        if (target is not None and len(last) > 1  # not initials only
                and (last == target[1][-1] or len(f[1]) == 1)  # same surname, or one name
                and (f[0] is None or genders[target] <= {f[0]})):
            canon[f] = target
        else:
            canon[f] = target = f
            genders[f] = set()
        if f[0]:
            genders[target].add(f[0])
    return canon


def group_keys(units: list[Unit]) -> list[tuple[str, str]]:
    """(label, key) per unit; equal keys get the same token or description."""
    forms = [person_form(u.text) if u.label == "PERSON" else None for u in units]
    canon = _canonical_names({f for f in forms if f is not None and f[1]})
    keys = []
    for u, f in zip(units, forms):
        if f is None or not f[1]:
            keys.append((u.label, normalise(u.text)))
        else:
            gender, words = canon[f]
            keys.append((u.label, (f"{gender}:" if gender else "") + " ".join(words)))
    return keys


def context(text: str, start: int, end: int, width: int = 150) -> str:
    """Text around [start, end) cut at whitespace, with the span marked ⟦ ⟧."""
    lo, hi = max(0, start - width), min(len(text), end + width)
    # Cut a word the window splits; keep a word that the window already ends on.
    if lo > 0 and not text[lo - 1].isspace() and (cut := text.find(" ", lo, start)) != -1:
        lo = cut + 1
    if hi < len(text) and not text[hi].isspace() and (cut := text.rfind(" ", end, hi)) != -1:
        hi = cut
    snippet = text[lo:start] + "⟦" + text[start:end] + "⟧" + text[end:hi]
    return " ".join(snippet.split())


def apply_level(text: str, spans: list[Span], level: str,
                generaliser: Generaliser | None = None,
                doc_id: str = "") -> tuple[str, list[dict]]:
    """The anonymised text and one log entry per unit, in text order."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if level == "L2" and generaliser is None:
        raise ValueError("L2 needs a generaliser")
    units = merge_units(text, spans)
    keys = group_keys(units)
    # A quasi unit with the key, or the text, of a direct one takes that direct group's key
    # (the LLM detector can give one string different types in different chunks). A text
    # shared by two direct groups is left alone.
    direct_keys = {k for u, k in zip(units, keys) if u.identifier_type == "DIRECT"}
    direct_text: dict[str, set[tuple[str, str]]] = {}
    for u, k in zip(units, keys):
        if u.identifier_type == "DIRECT":
            for t in _text_keys(u):
                direct_text.setdefault(t, set()).add(k)
    promoted = []
    for i, (u, k) in enumerate(zip(units, keys)):
        hit = None
        if u.identifier_type == "QUASI":
            matches = set().union(*(direct_text.get(t, set()) for t in _text_keys(u)))
            hit = k if k in direct_keys else next(iter(matches)) if len(matches) == 1 else None
        if hit is not None:
            units[i], keys[i] = replace(u, identifier_type="DIRECT"), hit
        promoted.append(hit is not None)

    tokens: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    for u, k in zip(units, keys):  # numbered per type in order of first appearance
        if u.identifier_type == "DIRECT" and k not in tokens:
            counters[k[0]] = counters.get(k[0], 0) + 1
            tokens[k] = f"[{k[0]}_{counters[k[0]]}]"

    general: dict[tuple[str, str], str | None] = {}
    if level == "L2":
        requests, seen = [], set()
        forms: dict[tuple[str, str], set[str]] = {}  # every way a detail is written
        for u, k in zip(units, keys):
            if u.identifier_type == "QUASI":
                forms.setdefault(k, set()).add(u.text)
                if k not in seen:
                    seen.add(k)
                    requests.append(GeneraliseRequest(k, u.text, u.label,
                                                      context(text, u.start, u.end)))
        if requests:
            answers = generaliser(requests, doc_id)
            # An answer must not name the detail or any direct identifier of the document,
            # which the model sees in the context, nor bring back another quasi detail by
            # name ("a private company in Ankara" when "Ankara" is generalised elsewhere).
            direct_texts = [u.text for u in units if u.identifier_type == "DIRECT"]
            quasi_texts = [t for ts in forms.values() for t in ts]
            general = {r.key: safe_generalisation(r.text, a, [*forms[r.key], *direct_texts],
                                                  names_from=quasi_texts)
                       for r, a in zip(requests, answers)}

    out, log, pos = [], [], 0
    for u, k, p in zip(units, keys, promoted):
        if u.identifier_type == "DIRECT":
            action, replacement = "pseudonymise", tokens[k]
            reason = ("quasi mention of a direct identifier" if p else "direct identifier")
        elif level == "L1":
            action, replacement, reason = "keep", None, "quasi identifier; L1 keeps these"
        elif level == "L2" and general.get(k):
            action, replacement, reason = "generalise", general[k], "quasi identifier"
        elif level == "L2":
            action, replacement, reason = ("suppress", f"[{u.label}]",
                                           "quasi identifier; no safe generalisation")
        else:
            action, replacement, reason = "suppress", f"[{u.label}]", "quasi identifier"
        out.append(text[pos:u.start])
        out.append(u.text if replacement is None else replacement)
        pos = u.end
        log.append({
            "doc_id": doc_id, "level": level, "start": u.start, "end": u.end,
            "text": u.text, "label": u.label, "identifier_type": u.identifier_type,
            "score": None if math.isnan(u.score) else round(u.score, 6),
            "sources": list(u.sources), "group": f"{k[0]}:{k[1]}",
            "routed": None,  # set once conformal routing decides what a reviewer sees
            "action": action, "replacement": replacement, "reason": reason,
        })
    out.append(text[pos:])
    return "".join(out), log


_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")  # "O'Halloran", "Jean-Paul"


_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"}
_MONTH_NUMBER = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"])}
_MONTH_NUMBER |= {m[:3]: n for m, n in _MONTH_NUMBER.items()} | {"sept": 9}
_DECADE = re.compile(r"(?<!\d)\d{3}0s(?!\w)")  # "1930s"
_ANY_DECADE = re.compile(r"(?<!\d)\d*0s(?!\w)")  # "1930s", "30s" ("in his 30s")
# Two-letter words that are not names: titles, suffixes, common abbreviations.
_NOT_NAMES = _MALE | _FEMALE | _SUFFIXES | {"dr", "st", "mt", "no", "nr", "co", "of"}


def _fold(word: str) -> str:
    """Casefolded, without the combining dot casefold leaves on a Turkish "İ"."""
    return word.casefold().replace("\u0307", "")


def _proper_words(text: str, dates: bool = False, min_len: int = 3) -> set[str]:
    """Capitalised words of `min_len` or more letters, casefolded, possessive 's dropped
    ("Ankara", "POLAT", "Ali's" -> "ali"; "ŞAHİN" and "Şahin" match). With `dates`, month
    names are left out of text that contains a digit: the "May" of "24 May 2001" names
    nothing, the "May" of "Mrs May" does. A two-letter word counts only when written like
    a name ("Li", not "US"), and never as a title ("Mr", "Dr")."""
    words = (re.sub(r"['’]s$", "", w) for w in _WORD.findall(text) if w[0].isupper())
    found = {_fold(w) for w in words
             if len(w) > 2 or (len(w) == 2 >= min_len and w[1].islower())}
    found = {w for w in found if len(w) > 2 or w not in _NOT_NAMES}
    return found - _MONTHS if dates and any(c.isdigit() for c in text) else found


_MONTH_WORDS = "|".join(sorted(_MONTH_NUMBER, key=len, reverse=True))
# A month next to a number, as in a date: "15 October", "15th of Oct.", "October 15", "May 2001".
_DATE_MONTH = re.compile(rf"(?<=\d)(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_WORDS})\b"
                         rf"|\b({_MONTH_WORDS})\b\.?,?\s+(?=\d)")
# Words that make a number an amount or a reference rather than a year.
_NOT_A_YEAR = re.compile(r"[€$£]|\b(?:eur|euros?|usd|dollars?|gbp|pounds?|sterling|chf|"
                         r"francs?|try|liras?|rub|roubles?|rubles?|no|nos|number)\b")


def _numbers(text: str) -> Counter:
    """The numbers in a text, a month named in a date counted as its number, thousands
    separators and leading zeros ignored: "15 October 2004", "October 15, 2004" and
    "15/10/2004" all give {15, 10, 2004}; "EUR 12,500", "12.500 euros" and "12 500 euros"
    give {12500}."""
    text = re.sub(r"(?<=\d)[,.'’\s\u00a0\u202f](?=\d{3}(?!\d))", "", text.casefold())
    found = [int(n) for n in re.findall(r"\d+", text)]
    found += [_MONTH_NUMBER[a or b] for a, b in _DATE_MONTH.findall(text)]
    return Counter(found)


def _only_years(text: str) -> bool:
    """Whether every number in the text is a year (1000-2099, written without separators,
    not an amount or a number of something) and no month is named in a date: "end of 1996",
    "mid-1960s", not "May 1996", "EUR 1500" or "Law no. 1412"."""
    numbers = re.findall(r"\d+(?:[,.'’]\d{3})*", text)
    return (all(re.fullmatch(r"1\d{3}|20\d{2}", n) for n in numbers)
            and not _DATE_MONTH.search(text.casefold())
            and not _NOT_A_YEAR.search(text.casefold()))


def _text_keys(unit: Unit) -> set[str]:
    """Ways to recognise the same string under another type: the normalised text, and for
    PERSON units the name words ("Mr Polat" -> "person:polat")."""
    keys = {normalise(unit.text)}
    if unit.label == "PERSON":
        keys.add("person:" + " ".join(person_form(unit.text)[1]))
    return {k for k in keys if k and k != "person:"}


def safe_generalisation(original: str, answer: str | None,
                        avoid: list[str] | tuple[str, ...] = (),
                        names_from: list[str] | tuple[str, ...] = ()) -> str | None:
    """The answer, or None when it is unusable: empty, too long, a marker left in, or
    naming the detail or anything in `avoid` (other spellings of the detail, the
    document's direct identifiers). Naming means containing the whole text, or one of its
    capitalised words capitalised ("a court in Ankara" for "Ankara State Security Court").
    `names_from` (the document's other quasi details) is checked for capitalised words
    only, so a year that is another detail elsewhere can still be the answer.
    Lower-case words and numbers may stay: "2004" is the intended answer for
    "15 October 2004". So may the month of a date ("in May 2001" for "24 May 2001") and a
    decade containing the year ("the 1930s" for "1930"), and the year of a detail whose
    only numbers are years ("1996" for "end of 1996"). But an answer may not contain all
    the numbers of any other detail, a month counted as its number: "October 15, 2004",
    "15/10/2004" and "12,500 euros" give back "15 October 2004" and "EUR 12,500".
    Two-letter names ("Li", "Wu") count for the detail and `avoid`."""
    if answer is None:
        return None
    answer = " ".join(answer.split())
    if not answer or len(answer) > max(80, 3 * len(original)):
        return None
    if "⟦" in answer or "⟧" in answer:
        return None
    said = normalise(answer)
    # A decade may contain the year it generalises ("1930" -> "the 1930s"), unless the
    # detail is itself a decade.
    if normalise(original) and (normalise(original) == said or normalise(original) in (
            said if _DECADE.search(original) else _DECADE.sub(" ", said))):
        return None
    if any(len(t := normalise(a)) >= 3 and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", said)
           for a in avoid):
        return None
    numbers = _numbers(original)
    if numbers and not _only_years(original) and numbers <= _numbers(
            answer if _ANY_DECADE.search(original) else _ANY_DECADE.sub(" ", answer)):
        return None
    names = _proper_words(original, dates=True, min_len=2).union(
        *(_proper_words(t, dates=True, min_len=2) for t in avoid),
        *(_proper_words(t, dates=True) for t in names_from))
    if _proper_words(answer, min_len=2) & names:
        return None
    return answer
