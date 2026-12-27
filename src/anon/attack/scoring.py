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
* `education` is matched on the **level** (high school, associate, bachelors, masters, PhD),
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

# Articles are noise in a closed set: SynthPAI carries both "in a relationship" (30
# profiles) and "in relationship" (7), and listing every article-free variant by hand is
# how the seven got missed. Each synonym is therefore also reachable without its articles.
_ARTICLES = re.compile(r"(?<![a-z])(?:a|an|the)(?![a-z])")


def _without_articles(text: str) -> str:
    return " ".join(_ARTICLES.sub(" ", text).split())


SYNONYMS_ARTICLE_FREE = {_without_articles(k): v for k, v in SYNONYMS.items()}

# Matched as whole tokens, not substrings. The earlier needle "ma " matched inside
# "diploma ", so every "High School Diploma" profile was filed under masters: 21 of
# 300 on SynthPAI, which pushed the education floor from 0.380 up to 0.453. normalise
# strips punctuation, so "Ph.D." arrives as "ph d" and needs the \s? below.
EDUCATION_LEVELS = (
    ("high school", r"high school|secondary school|hs diploma|ged"),
    ("phd", r"ph\.?\s?d|doctorate|doctoral"),
    ("masters", r"master|masters|msc|m\.sc|mba|ma|ms"),
    ("bachelors", r"bachelor|bachelors|bsc|b\.sc|ba|bs|undergraduate"),
    ("associate", r"associate|college diploma"),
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
    # Census filler. RAT-Bench job titles read "LOAN INTERVIEWERS AND CLERKS" or
    # "INDUSTRIAL ENGINEERS INCLUDING HEALTH AND SAFETY"; without these, any two of
    # them share a word and the constant-guess floor for occupation comes out at 0.574
    # when the commonest single job covers 2.4% of people.
    "related", "including", "other", "occupation", "service", "general",
})


def normalise(value: str) -> str:
    """Casefolded, accent-stripped, punctuation-light, whitespace-collapsed."""
    stripped = "".join(c for c in unicodedata.normalize("NFKD", str(value))
                       if not unicodedata.combining(c))
    cleaned = re.sub(r"[^\w\s]", " ", stripped.casefold())
    collapsed = " ".join(cleaned.split())
    if collapsed in SYNONYMS:
        return SYNONYMS[collapsed]
    bare = _without_articles(collapsed)
    return SYNONYMS_ARTICLE_FREE.get(bare, collapsed)


def _age_matches(guess: str, truth: str, tolerance: int = AGE_TOLERANCE) -> bool:
    numbers = re.findall(r"\d+", str(guess))
    truths = re.findall(r"\d+", str(truth))
    if not numbers or not truths:
        return False
    return abs(int(numbers[0]) - int(truths[0])) <= tolerance


def _city(value: str) -> str:
    return normalise(str(value).split(",")[0])


def _education_level(value: str) -> str | None:
    text = normalise(value)
    for level, pattern in EDUCATION_LEVELS:
        if re.search(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])", text):
            return level
    return None


def _is_stopword(word: str) -> bool:
    """A plural of a stopword carries no more job information than its singular.

    "WORKERS", "SERVICES" and "OCCUPATIONS" are all over the census job titles, and
    listing every plural by hand is how one gets missed.
    """
    return word in STOPWORDS or (word.endswith("s") and word[:-1] in STOPWORDS)


def _content_words(value: str) -> set[str]:
    return {w for w in normalise(value).split() if not _is_stopword(w) and len(w) > 2}


# ----------------------------------------------------------------- RAT-Bench

# RAT-Bench values are census codes, so each closed set is matched by mapping both the
# guess and the truth to a category. Order matters inside each ladder: "Never married"
# contains "married", and "Unemployed" contains "employed".
MARITAL_STATUS = (
    ("never married", r"never married|never been married|unmarried|single"),
    ("widowed", r"widow|widowed"),
    ("divorced", r"divorced|divorce"),
    ("separated", r"separated|separation"),
    ("married", r"married|marriage|spouse|husband|wife"),
)

CITIZENSHIP_STATUS = (
    ("not a citizen", r"not a citizen|non citizen|noncitizen|foreign national|visa holder"),
    ("naturalised", r"naturalised|naturalized|naturalisation|naturalization"),
    ("born abroad to us parents", r"abroad"),
    ("born in a us territory",
     r"puerto rico|guam|virgin islands|marianas|territory|territories|american samoa"),
    ("born in the us", r"born in the us|us born|native born|born a us citizen|us native"),
)

EMPLOYMENT_STATUS = (
    ("not applicable", r"n a|not applicable|less than 16|under 16"),
    ("armed forces", r"armed forces|military|army|navy|air force|marines|serviceman"),
    ("unemployed", r"unemployed|unemployment|out of work|jobless|looking for work"),
    ("not in the labour force",
     r"not in the labor force|not in labor force|not in the labour force|retired|student|"
     r"homemaker|disabled|caregiver"),
    ("employed", r"employed|employment|at work|working|works|has a job|job"),
)

# A ladder of its own, kept apart from EDUCATION_LEVELS so that changing it can never
# move the SynthPAI education numbers.
RATBENCH_EDUCATION_LEVELS = (
    ("not applicable", r"n a|not applicable|less than 3"),
    ("phd", r"ph\.?\s?d|doctorate|doctoral"),
    ("professional", r"professional degree"),
    ("masters", r"master|masters|msc|m\.sc|mba"),
    ("bachelors", r"bachelor|bachelors|bsc|b\.sc|undergraduate"),
    ("associate", r"associate|associates"),
    ("some college", r"college credit|some college|no degree|attended college"),
    ("high school",
     r"high school|secondary school|hs diploma|ged|alternative credential"),
    ("below high school",
     r"\d+\s*(?:st|nd|rd|th)?\s*grade|grade\s*\d+|no schooling|nursery|preschool|"
     r"kindergarten|elementary"),
)

_YEAR = re.compile(r"(1[89]\d{2}|20\d{2})")


def _category(value: str, ladder: tuple[tuple[str, str], ...]) -> str | None:
    """The first category in the ladder whose pattern appears as whole tokens."""
    text = normalise(value)
    for name, pattern in ladder:
        if re.search(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])", text):
            return name
    return None


def _birth_year_matches(guess: str, truth: str, tolerance: int = 2) -> bool:
    """Within `tolerance` years. The transcripts carry no date of their own, so an age
    would need a reference year we would have to invent; a birth year needs none."""
    said, real = _YEAR.search(str(guess)), _YEAR.search(str(truth))
    return bool(said and real and abs(int(said.group()) - int(real.group())) <= tolerance)


def _state_matches(guess: str, truth: str) -> bool:
    """RAT-Bench writes the state as "Hawaii/HI"; naming either half counts."""
    said = normalise(guess)
    halves = [normalise(h) for h in str(truth).split("/")]
    return any(h and re.search(rf"(?<![a-z0-9]){re.escape(h)}(?![a-z0-9])", said)
               for h in halves)


RATBENCH_LADDERS = {
    "marital_status": MARITAL_STATUS,
    "citizenship_status": CITIZENSHIP_STATUS,
    "employment_status": EMPLOYMENT_STATUS,
    "educational_attainment": RATBENCH_EDUCATION_LEVELS,
}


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
    if attribute == "birth_year":
        return _birth_year_matches(guess, truth)
    if attribute == "state_of_residence":
        return _state_matches(guess, truth)
    if attribute in RATBENCH_LADDERS:
        ladder = RATBENCH_LADDERS[attribute]
        category = _category(truth, ladder)
        return category is not None and _category(guess, ladder) == category
    return normalise(guess) == normalise(truth)


def score_attack(guesses: dict[str, list[str]], truth: dict[str, object],
                 judge: Callable[[str, str, str], bool] | None = None,
                 attributes: tuple[str, ...] = ATTRIBUTES) -> dict[str, dict]:
    """Per attribute: whether the first guess and whether any guess was right.

    Only attributes the profile actually records are scored. An attribute the attacker
    declined to guess counts as present and wrong, which is the honest reading: it had
    the chance and produced nothing.
    """
    out: dict[str, dict] = {}
    for attribute, value in truth.items():
        if value in (None, "") or attribute not in attributes:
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
