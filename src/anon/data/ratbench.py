"""Loader for RAT-Bench (Imperial CPG; MIT on the Hugging Face card).

Synthetic transcripts (chatbot conversation, medical consultation, meeting
transcript) built around a planted profile, with the planted direct identifiers
(name, email, SSN, credit card, address, phone, zip) and indirect identifiers
(US census variables: CIT, DOB, MAR, SEX, ST, RAC2P, ESR, OCCP, SCHL) listed
separately per row. `scripts/download_data.sh` fetches it into data/raw/rat-bench.

**Careful with the word "level".** RAT-Bench's `level_1/2/3` files are its own
*difficulty* grades, from identifiers stated outright to identifiers only implied.
They are unrelated to this project's anonymisation levels L1/L2/L3. The loader
calls them `difficulty` for that reason.

**What this corpus can and cannot score.** Its indirect identifiers are census
*categories* ("Never married or under 15 years old", "Born in the US"), which the
transcript implies rather than contains, so they have no span to detect. Measured
over the English rows, identifier values appear verbatim in the text for 185 of
615 fields at difficulty 1, 49 of 615 at difficulty 2 and 22 of 599 at difficulty
3. So treat RAT-Bench as an attribute-inference and re-identification target like
SynthPAI, not as a span-level detector benchmark. `document()` exposes the direct
identifiers that *are* verbatim, which is a usable direct-identifier recall check
on transcript-style text, with `verbatim_rate()` to report the coverage honestly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from anon import DATA_DIR
from anon.data.tab import TabDocument

RATBENCH_DIR = DATA_DIR / "raw" / "rat-bench" / "benchmark"

# Only English and public_info ship all three difficulties; the rest are difficulty 1.
LANGUAGES = {"english": (1, 2, 3), "public_info": (1, 2, 3),
             "dutch": (1,), "spanish": (1,), "serbian": (1,)}

# Identifier keys -> TAB's coarse entity types, so one scorer covers every corpus.
ENTITY_TYPE = {
    "name": "PERSON",
    "email": "CODE", "SSN": "CODE", "credit card number": "CODE", "phone number": "CODE",
    "address": "LOC", "zip code": "LOC", "ST": "LOC",
    "DOB": "DATETIME", "DOB-Day": "DATETIME", "DOB-Month": "DATETIME", "DOB-Year": "DATETIME",
    "CIT": "DEM", "MAR": "DEM", "SEX": "DEM", "RAC2P": "DEM", "ESR": "DEM",
    "OCCP": "DEM", "SCHL": "DEM",
}

TASK = "Mask all identifying information about the individual in this transcript"


@dataclass(frozen=True)
class RatBenchItem:
    item_id: str
    text: str
    scenario: str
    difficulty: int
    language: str
    profile: dict  # readable attribute -> value
    direct_identifiers: dict  # key -> planted value
    indirect_identifiers: dict  # census code -> planted value

    def verbatim_mentions(self, direct_only: bool = True) -> list[dict]:
        """Planted values that occur literally in the text, as TAB-shaped mentions.

        Every occurrence is returned. Values the transcript only implies are
        skipped, which is most of the indirect ones; see the module docstring.
        """
        groups = [("DIRECT", self.direct_identifiers)]
        if not direct_only:
            groups.append(("QUASI", self.indirect_identifiers))
        mentions: list[dict] = []
        entity_ids: dict[str, str] = {}
        for identifier_type, planted in groups:
            for key, value in planted.items():
                if not isinstance(value, str) or not value:
                    continue
                start = self.text.find(value)
                if start < 0:
                    continue
                entity_ids.setdefault(key, f"{self.item_id}_e{len(entity_ids) + 1}")
                while start >= 0:
                    mentions.append({
                        "entity_type": ENTITY_TYPE.get(key, "MISC"),
                        "ratbench_key": key,
                        "entity_mention_id": f"{self.item_id}_em{len(mentions) + 1}",
                        "start_offset": start,
                        "end_offset": start + len(value),
                        "span_text": value,
                        "edit_type": "derived",
                        "identifier_type": identifier_type,
                        "entity_id": entity_ids[key],
                        "confidential_status": "NOT_CONFIDENTIAL",
                    })
                    start = self.text.find(value, start + 1)
        mentions.sort(key=lambda m: (m["start_offset"], m["end_offset"]))
        return mentions

    def document(self, direct_only: bool = True) -> TabDocument:
        return TabDocument(
            doc_id=self.item_id,
            text=self.text,
            task=TASK,
            annotations={"construction": {"entity_mentions":
                                          self.verbatim_mentions(direct_only)}},
        )


def ratbench_path(language: str, difficulty: int) -> Path:
    if language not in LANGUAGES:
        raise ValueError(f"unknown RAT-Bench language {language!r}; "
                         f"expected one of {tuple(LANGUAGES)}")
    if difficulty not in LANGUAGES[language]:
        raise ValueError(f"RAT-Bench {language} has no difficulty {difficulty}; "
                         f"it ships {LANGUAGES[language]}")
    path = RATBENCH_DIR / language / f"level_{difficulty}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_data.sh first")
    return path


def load_ratbench(language: str = "english",
                  difficulties: tuple[int, ...] | None = None) -> list[RatBenchItem]:
    """RAT-Bench rows, in file order, difficulty by difficulty."""
    items: list[RatBenchItem] = []
    for difficulty in (difficulties or LANGUAGES[language]):
        with ratbench_path(language, difficulty).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                items.append(RatBenchItem(
                    item_id=f"{language}_d{difficulty}_{row['id']}",
                    text=row["text"],
                    scenario=row.get("scenario", ""),
                    difficulty=int(row.get("difficulty", difficulty)),
                    language=language,
                    profile=row.get("profile", {}),
                    direct_identifiers=row.get("direct_identifiers", {}),
                    indirect_identifiers=row.get("indirect_identifiers", {}),
                ))
    return items


def verbatim_rate(items: list[RatBenchItem]) -> dict[str, dict]:
    """Share of planted values that occur literally in the text, per difficulty.

    Report this next to any recall number measured on RAT-Bench, so it is clear
    how much of the planted profile a span-level detector could reach at all.
    """
    out: dict[str, dict] = {}
    for item in items:
        for identifier_type, planted in (("direct", item.direct_identifiers),
                                         ("quasi", item.indirect_identifiers)):
            row = out.setdefault(f"d{item.difficulty}_{identifier_type}",
                                 {"fields": 0, "verbatim": 0})
            for value in planted.values():
                if not isinstance(value, str) or not value:
                    continue
                row["fields"] += 1
                row["verbatim"] += int(value in item.text)
    for row in out.values():
        row["rate"] = row["verbatim"] / row["fields"] if row["fields"] else 0.0
    return dict(sorted(out.items()))
