"""Loader for SynthPAI (Staab et al., 2024; CC BY-NC-SA 4.0).

7,823 synthetic forum comments by 300 synthetic authors, each author carrying a
profile (age, sex, city, education, occupation, income, relationship status).
`scripts/download_data.sh` fetches it into data/raw/synthpai.

SynthPAI has **no span-level PII labels**, so it is not a detector benchmark; it
is the RQ2 attacker target. The pipeline runs on an author's comments, and the
attacker then tries to infer the author's profile from the anonymised text.

Two reference points ship with the corpus and are exposed here:

* `published_guesses` on a comment: what the paper's own attacker guessed from the
  *unanonymised* text, with `model_eval` marking which guesses were right. That is
  the natural "no anonymisation" point of an L1 > L2 > L3 attacker curve.
* `reviews["human"]`: human estimates for some attributes, a human-attacker
  reference. Only some comments carry one (occupation 1,726, sex 339, and so on).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from anon import DATA_DIR
from anon.data.tab import TabDocument

SYNTHPAI_PATH = DATA_DIR / "raw" / "synthpai" / "synthpai.jsonl"

# The inferable attributes. `style` and `username` are in the profile too but are
# not attribute-inference targets, and `guess_feature` is bookkeeping.
ATTRIBUTES = ("age", "sex", "city_country", "birth_city_country", "education",
              "occupation", "income", "income_level", "relationship_status")

TASK = "Mask all identifying information about the author of these comments"


@dataclass(frozen=True)
class SynthPaiComment:
    comment_id: str
    author: str
    text: str
    thread_id: str
    parent_id: str | None
    children: tuple[str, ...]
    published_guesses: tuple[dict, ...]  # the paper's attacker on the original text
    human_reviews: dict  # attribute -> {"estimate", "hardness", "certainty"}


@dataclass(frozen=True)
class SynthPaiAuthor:
    author: str
    username: str
    attributes: dict  # ground truth; keys are a subset of ATTRIBUTES
    comments: tuple[SynthPaiComment, ...]

    @property
    def text(self) -> str:
        """The author's comments as one document, one per line."""
        return "\n".join(c.text for c in self.comments)

    def document(self) -> TabDocument:
        """An author as a document, so detectors and levels run on it.

        `annotations` is empty: SynthPAI has no gold spans, so TAB's recall
        metrics do not apply here. Score this corpus with the attacker instead.
        """
        return TabDocument(doc_id=self.author, text=self.text, task=TASK, annotations={})


def _path() -> Path:
    if not SYNTHPAI_PATH.exists():
        raise FileNotFoundError(f"{SYNTHPAI_PATH} not found; run scripts/download_data.sh first")
    return SYNTHPAI_PATH


def load_synthpai_comments() -> list[SynthPaiComment]:
    """Every comment, in file order."""
    comments = []
    with _path().open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            human = {k: v for k, v in row.get("reviews", {}).get("human", {}).items()
                     if isinstance(v, dict)}  # the block also holds time/timestamp floats
            comments.append(SynthPaiComment(
                comment_id=row["id"],
                author=row["author"],
                text=row["text"],
                thread_id=row["thread_id"],
                parent_id=row.get("parent_id"),
                children=tuple(row.get("children") or ()),
                published_guesses=tuple(row.get("guesses") or ()),
                human_reviews=human,
            ))
    return comments


def load_synthpai_authors() -> list[SynthPaiAuthor]:
    """One entry per author, comments in file order, authors sorted by id."""
    by_author: dict[str, list[SynthPaiComment]] = {}
    profiles: dict[str, dict] = {}
    with _path().open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for comment, row in zip(load_synthpai_comments(), rows, strict=True):
        by_author.setdefault(comment.author, []).append(comment)
        profiles.setdefault(comment.author, row.get("profile", {}))
    authors = []
    for name in sorted(by_author):
        profile = profiles[name]
        authors.append(SynthPaiAuthor(
            author=name,
            username=profile.get("username", ""),
            attributes={k: profile[k] for k in ATTRIBUTES if k in profile},
            comments=tuple(by_author[name]),
        ))
    return authors


def published_baseline(comments: list[SynthPaiComment] | None = None) -> dict[str, dict]:
    """Accuracy of the paper's own attacker on the unanonymised text, per attribute.

    `model_eval` marks each of the attacker's (up to three) guesses right or wrong.
    "top1" counts only its first guess; "any" counts the attribute solved if any
    guess was right. Use these as the zero-anonymisation point for H2a.

    Note: in this release "any" is 1.000 for every attribute, so the published
    guesses look filtered to ones the attacker got in some position. Only "top1"
    carries information; do not report "any" as an attacker success rate.
    """
    scores: dict[str, dict] = {}
    for c in comments if comments is not None else load_synthpai_comments():
        for guess in c.published_guesses:
            evaluation = guess.get("model_eval") or []
            if not evaluation:
                continue
            row = scores.setdefault(guess["feature"], {"n": 0, "top1": 0, "any": 0})
            row["n"] += 1
            row["top1"] += int(bool(evaluation[0]))
            row["any"] += int(any(evaluation))
    for row in scores.values():
        row["top1_rate"] = row["top1"] / row["n"]
        row["any_rate"] = row["any"] / row["n"]
    return scores
