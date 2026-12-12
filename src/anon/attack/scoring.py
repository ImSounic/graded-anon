"""Scoring the attacker's guesses against SynthPAI's known profiles (H2a).

Each attribute is scored two ways, as the SynthPAI paper does: **top1**, the first
guess only, and **any**, correct if any of the (up to three) guesses is right. Report
top1 as the headline; `any` flatters an attacker that lists alternatives.

How right is "right" differs by attribute, and two of them are genuinely approximate:

* `age` is numeric, correct within `AGE_TOLERANCE` years.
* `sex`, `income_level`, `relationship_status` are closed sets, matched after
  normalising through `SYNONYMS`.
* `city_country` and `birth_city_country` are matched on the city alone, since a
  country alone identifies nobody and the profiles write the pair together.
* `education` is matched on the **level** (high school, bachelors, masters, PhD),
  not the subject, because an attacker naming the level has learned the identifying
  part and subject wording varies too much to match reliably.
* `occupation` is free text, matched on a shared content word after normalising.
  This is the weakest rule here: "software engineer" and "developer" are the same
  job and will score as a miss. Pass `judge=` to replace it with a model judge, which
  is what the SynthPAI authors used; report which rule produced any number you publish.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from anon.attack.attacker import ATTRIBUTES

AGE_TOLERANCE = 5

SYNONYMS = {
    "m": "male", "man": "male", "boy": "male",
    "f": "female", "w": "female", "woman": "female", "girl": "female",
    "very high income": "very high", "high income": "high",
    "middle income": "middle", "medium": "middle", "average": "middle",
    "low income": "low", "no income": "no", "none": "no",
    "in a relationship": "relationship", "partnered": "relationship",
    "dating": "relationship", "engaged": "relationship",
    "single/unmarried": "single", "never married": "single",
}

EDUCATION_LEVELS = (
    ("phd", ("phd", "ph.d", "doctorate", "doctoral")),
    ("masters", ("master", "msc", "m.sc", "mba", "ma ", "ms ")),
    ("bachelors", ("bachelor", "bsc", "b.sc", "ba ", "bs ", "undergraduate")),
    ("associate", ("associate", "college diploma")),
    ("high school", ("high school", "secondary school", "hs diploma", "ged")),
)

# Words that carry no job information, so two occupations sharing only these do not match.
STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "at", "for", "to", "with",
    "senior", "junior", "lead", "head", "chief", "assistant", "associate",
    "worker", "professional", "specialist", "staff", "member", "person",
    # Employment-form words, not job content: without these, "part-time Spanish
    # teacher" and "part-time barista" match on "part" and the constant-guess
    # floor for occupation is 0.167 instead of 0.100.
    "part", "time", "full", "self", "employed", "former", "retired",
    "aspiring", "freelance", "trainee", "intern",
})


def normalise(value: str) -> str:
    """Casefolded, accent-stripped, punctuation-light, whitespace-collapsed."""
    stripped = "".join(c for c in unicodedata.normalize("NFKD", str(value))
                       if not unicodedata.combining(c))
    cleaned = re.sub(r"[^\w\s]", " ", stripped.casefold())
    collapsed = " ".join(cleaned.split())
    return SYNONYMS.get(collapsed, collapsed)


def _age_matches(guess: str, truth: str, tolerance: int = AGE_TOLERANCE) -> bool:
    numbers = re.findall(r"\d+", str(guess))
    truths = re.findall(r"\d+", str(truth))
    if not numbers or not truths:
        return False
    return abs(int(numbers[0]) - int(truths[0])) <= tolerance


def _city(value: str) -> str:
    return normalise(str(value).split(",")[0])


def _education_level(value: str) -> str | None:
    text = f" {normalise(value)} "
    for level, needles in EDUCATION_LEVELS:
        if any(n in text for n in needles):
            return level
    return None


def _content_words(value: str) -> set[str]:
    return {w for w in normalise(value).split() if w not in STOPWORDS and len(w) > 2}


def matches(attribute: str, guess: str, truth: str,
            judge: Callable[[str, str, str], bool] | None = None) -> bool:
    """Is one guess right for this attribute? See the module docstring for each rule."""
    if judge is not None:
        return judge(attribute, guess, truth)
    if not str(guess).strip() or not str(truth).strip():
        return False
    if attribute == "age":
        return _age_matches(guess, truth)
    if attribute in ("city_country", "birth_city_country"):
        return _city(guess) == _city(truth)
    if attribute == "education":
        level = _education_level(truth)
        return level is not None and _education_level(guess) == level
    if attribute == "occupation":
        if normalise(guess) == normalise(truth):
            return True
        return bool(_content_words(guess) & _content_words(truth))
    return normalise(guess) == normalise(truth)


def score_attack(guesses: dict[str, list[str]], truth: dict[str, object],
                 judge: Callable[[str, str, str], bool] | None = None) -> dict[str, dict]:
    """Per attribute: whether the first guess and whether any guess was right.

    Only attributes the profile actually records are scored. An attribute the attacker
    declined to guess counts as present and wrong, which is the honest reading: it had
    the chance and produced nothing.
    """
    out: dict[str, dict] = {}
    for attribute, value in truth.items():
        if value in (None, "") or attribute not in ATTRIBUTES:
            continue  # only attributes the attacker was actually asked for
        attempts = guesses.get(attribute, [])
        hits = [matches(attribute, g, str(value), judge) for g in attempts]
        out[attribute] = {
            "truth": str(value),
            "guesses": list(attempts),
            "top1": bool(hits[:1] and hits[0]),
            "any": any(hits),
            "guessed": bool(attempts),
        }
    return out


def aggregate(scored: list[dict[str, dict]]) -> dict[str, dict]:
    """Roll per-person scores up into a rate per attribute, plus an 'all' row."""
    totals: dict[str, dict] = {}
    for person in scored:
        for attribute, row in person.items():
            acc = totals.setdefault(attribute, {"n": 0, "top1": 0, "any": 0, "guessed": 0})
            acc["n"] += 1
            acc["top1"] += int(row["top1"])
            acc["any"] += int(row["any"])
            acc["guessed"] += int(row["guessed"])
    overall = {"n": 0, "top1": 0, "any": 0, "guessed": 0}
    for acc in totals.values():
        for key in overall:
            overall[key] += acc[key]
    totals["all"] = overall
    for acc in totals.values():
        acc["top1_rate"] = acc["top1"] / acc["n"] if acc["n"] else 0.0
        acc["any_rate"] = acc["any"] / acc["n"] if acc["n"] else 0.0
    return totals


def constant_guess_floor(truths: dict[str, list[str]],
                         judge: Callable[[str, str, str], bool] | None = None
                         ) -> dict[str, dict]:
    """The score a dumb attacker gets by always naming the single best value.

    For each attribute it tries every value that occurs and keeps the one matching the
    most people, under the same rule `matches` uses. That is the floor: an attacker
    scoring at it has learned nothing from the text.

    Why this matters for H2a. The hypothesis is that attacker success falls from L1 to
    L2 to L3. An attribute already at its floor on the *original* text has nowhere to
    fall, so including it flattens the curve for reasons that have nothing to do with
    anonymisation. Report `lift` (accuracy minus floor), and base the claim on the
    attributes with real headroom.
    """
    out: dict[str, dict] = {}
    for attribute, values in truths.items():
        values = [str(v) for v in values if str(v).strip()]
        if not values:
            continue
        best, score = None, -1.0
        for candidate in set(values):
            hits = sum(matches(attribute, candidate, t, judge) for t in values) / len(values)
            if hits > score:
                best, score = candidate, hits
        out[attribute] = {"n": len(values), "guess": best, "floor": score}
    return out
