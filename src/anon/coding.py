"""Thematic coding of DialogPII transcripts (RQ2, usefulness): design, sheets, agreement.

Three coders, 30 transcripts, three forms each (docs/codebook.md, DECISIONS 2026-12-27):

* `original`  - one coder codes the original transcript;
* `second`    - a second coder codes the same original, which gives the ceiling;
* `anonymised`- the third coder codes it at one level, L1, L2 or L3.

So nobody sees a transcript twice, and every anonymised coding is compared with an
original coding that has its own ceiling on the same transcript. The unit is one
participant turn ("Person2: ..."); each code is present or absent in it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

CODERS = ("sounic", "anusha", "gopi")
LEVELS = ("L1", "L2", "L3")
ROLES = ("original", "second", "anonymised")
SCENARIOS = ("therapy", "anamnesis")
PARTICIPANT = "Person2"
NONE = "NONE"
SEED = 20261227

# Read while the codebook was written, so never used for the coding itself.
DRAFTING = tuple(f"EN_therapy_{i}" for i in (1, 4, 5, 9, 16)) + tuple(
    f"EN_anamnesis_{i}" for i in (1, 5, 7, 14, 15))
# Of those, the ones all three coders code first. The codebook quotes none of them.
PILOT = ("EN_therapy_4", "EN_therapy_5", "EN_anamnesis_5", "EN_anamnesis_15")

INFO = ("transcript", "turn", "speaker", "text")


def codebook_codes(path: Path) -> list[str]:
    """The codes, in order, from the headings "### `CODE`: name" of the codebook."""
    codes = re.findall(r"^### `([A-Z]+)`", path.read_text(encoding="utf-8"), re.MULTILINE)
    if not codes or len(set(codes)) != len(codes) or NONE in codes:
        raise ValueError(f"{path}: expected distinct code headings, found {codes}")
    return codes


def make_design(doc_ids: list[str], seed: int = SEED) -> list[dict]:
    """Who codes which transcript in which form.

    Levels are balanced within each scenario. The six ways to give three coders the three
    roles are each used five times, drawn again until every coder has every role three or
    four times at every level, so that no level depends on one coder or one pair.
    """
    rng = random.Random(seed)
    slots = []  # (doc_id, level)
    for scenario in SCENARIOS:
        ids = sorted(d for d in doc_ids if f"_{scenario}_" in d and d not in DRAFTING)
        rng.shuffle(ids)
        slots += [(doc_id, LEVELS[i % len(LEVELS)]) for i, doc_id in enumerate(ids)]
    if len(slots) != 30:
        raise ValueError(f"expected 30 transcripts to code, got {len(slots)}")
    orders = list(permutations(CODERS)) * 5
    while True:
        rng.shuffle(orders)
        uses = Counter((level, role, coder) for (_, level), order in zip(slots, orders, strict=True)
                       for role, coder in zip(ROLES, order, strict=True))
        if len(uses) == 27 and set(uses.values()) == {3, 4}:
            break
    return [{"doc_id": doc_id, "level": level, **dict(zip(ROLES, order, strict=True))}
            for (doc_id, level), order in zip(slots, orders, strict=True)]


def human_sample(doc_ids: list[str], seed: int = SEED) -> list[dict]:
    """The six transcripts that people code to check the AI coders.

    One coder gets each at L2, the other two get the original; everyone has L2 twice.
    """
    rng = random.Random(f"{seed}-sample")
    ids = [d for scenario in SCENARIOS
           for d in rng.sample(sorted(x for x in doc_ids if f"_{scenario}_" in x
                                      and x not in DRAFTING), 3)]
    return [{"doc_id": d, "level": "L2", "anonymised": coder}
            for d, coder in zip(ids, CODERS * 2, strict=True)]


def reading_order(design: list[dict], coder: str, seed: int = SEED) -> list[tuple[str, str]]:
    """(doc_id, form) for one coder, in an order that keeps practice and tiring off the levels.

    One plain shuffle can still put most L3 transcripts at the end. So every stretch of
    three holds one transcript per role, and the order is drawn again until, for each role
    and level, the mean position is within 2.5 places of the middle of the sheet.
    """
    rng = random.Random(f"{seed}-{coder}")
    by_role = {role: [d for d in design if d[role] == coder] for role in ROLES}
    middle = (sum(map(len, by_role.values())) + 1) / 2
    while True:
        for docs in by_role.values():
            rng.shuffle(docs)
        order = []
        for block in zip(*by_role.values(), strict=True):
            order += rng.sample(list(zip(ROLES, block, strict=True)), len(ROLES))
        places: dict[tuple[str, str], list[int]] = {}
        for place, (role, d) in enumerate(order, start=1):
            places.setdefault((role, d["level"]), []).append(place)
        if all(abs(sum(p) / len(p) - middle) <= 2.5 for p in places.values()):
            return [(d["doc_id"], d["level"] if role == "anonymised" else "original")
                    for role, d in order]


def turns(text: str) -> list[tuple[str, str]]:
    """(speaker, text) per line of a flattened DialogPII transcript."""
    return [tuple(line.split(": ", 1)) for line in text.split("\n")]


def digest(rows: list[tuple]) -> str:
    """Fingerprint of a transcript's (turn, speaker, text) rows, blind to spacing."""
    plain = [[int(n), str(who), " ".join(str(said).split())] for n, who, said in rows]
    return hashlib.sha1(json.dumps(plain).encode()).hexdigest()[:12]


def write_sheet(path: Path, transcripts: list[tuple[str, str, str]], codes: list[str]
                ) -> list[dict]:
    """One workbook to fill in: (doc_id, form, text) in reading order.

    The coder sees only "T01", "T02", ...: which form a transcript is in is not printed. The
    returned key, kept in manifest.json, says what each one is.
    """
    from openpyxl import Workbook  # here, not at the top: the cluster jobs have no openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    columns = [*codes, NONE]
    book = Workbook()
    sheet = book.active
    sheet.title = "coding"
    sheet.append([*INFO, *columns, "note"])
    grey, yellow = (PatternFill("solid", fgColor=c) for c in ("EDEDED", "FFF7D6"))
    wrap = Alignment(wrap_text=True, vertical="top")
    key = []
    for place, (doc_id, form, text) in enumerate(transcripts, start=1):
        name = f"T{place:02d}"
        rows = [(n, who, said) for n, (who, said) in enumerate(turns(text), start=1)]
        key.append({"id": name, "doc_id": doc_id, "form": form, "digest": digest(rows),
                    "turns": [n for n, who, _ in rows if who == PARTICIPANT]})
        for number, speaker, said in rows:
            sheet.append([name, number, speaker, said])
            row = sheet[sheet.max_row]
            coded = speaker == PARTICIPANT
            for cell in row:
                cell.alignment = wrap
                cell.fill = yellow if coded else grey
            row[3].data_type = "s"  # a turn that starts with "=" is text, not a formula
            if coded:
                for c in range(len(INFO) + 1, len(INFO) + len(columns) + 1):
                    cell = sheet.cell(sheet.max_row, c)
                    cell.fill = yellow
                    cell.alignment = Alignment(horizontal="center", vertical="top")
    first, last = (sheet.cell(1, len(INFO) + i).column_letter for i in (1, len(columns)))
    marks = DataValidation(type="list", formula1='"x"', allow_blank=True,
                           sqref=f"{first}2:{last}{sheet.max_row}")
    marks.error, marks.errorTitle = "Use x, or leave the cell empty.", "Only x"
    sheet.add_data_validation(marks)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for letter, width in zip("ABCD", (10, 6, 10, 90), strict=True):
        sheet.column_dimensions[letter].width = width
    for c in range(len(INFO) + 1, len(INFO) + len(columns) + 2):
        sheet.column_dimensions[sheet.cell(1, c).column_letter].width = 12
    sheet.freeze_panes = "E2"
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return key


def read_sheet(path: Path, codes: list[str], key: list[dict]) -> tuple[dict, list[str]]:
    """({(doc_id, form): {turn: set of codes}}, problems) from a filled-in workbook.

    `codes` and `key` are what the sheet was made with, from manifest.json.
    """
    from openpyxl import load_workbook

    rows = load_workbook(path, read_only=True)["coding"].iter_rows(values_only=True)
    header = list(next(rows))
    expected = [*INFO, *codes, NONE, "note"]
    if header[:len(expected)] != expected:
        raise ValueError(f"{path}: columns are {header}, expected {expected}")
    by_id = {k["id"]: k for k in key}
    seen: dict[str, list[tuple]] = {name: [] for name in by_id}
    coded = {name: {} for name in by_id}
    problems = []
    for line, row in enumerate(rows, start=2):
        row = (*row, *[None] * (len(expected) - len(row)))
        name = str(row[0] or "").strip()
        marks = {c: str(v or "").strip().lower()
                 for c, v in zip([*codes, NONE], row[len(INFO):], strict=False)}
        if name not in by_id or not isinstance(row[1], (int, float)):
            if any(v not in (None, "") for v in row):
                problems.append(f"row {line}: not a transcript row (columns A and B were edited)")
            continue
        turn, where = int(row[1]), f"row {line} ({name} turn {row[1]})"
        seen[name].append((turn, row[2], row[3]))
        found = {c for c, v in marks.items() if v == "x"}
        problems += [f"{where}: {c} holds {v!r}, not x" for c, v in marks.items()
                     if v not in ("", "x")]
        if row[2] != PARTICIPANT:
            if found:
                problems.append(f"{where}: an interviewer turn is coded")
            continue
        if not found:
            problems.append(f"{where}: nothing marked (use {NONE})")
        elif NONE in found and len(found) > 1:
            problems.append(f"{where}: {NONE} and a code are both marked")
        coded[name][turn] = found - {NONE}
    for name, k in by_id.items():
        if sorted(coded[name]) != k["turns"] or digest(seen[name]) != k["digest"]:
            problems.append(f"{name}: rows are missing or changed, or the sheet was made "
                            "from other texts")
    return {(k["doc_id"], k["form"]): coded[name] for name, k in by_id.items()}, problems


def is_started(path: Path) -> bool:
    """Whether anyone has typed anything in the code or note columns."""
    from openpyxl import load_workbook

    rows = load_workbook(path, read_only=True)["coding"].iter_rows(min_row=2, values_only=True)
    return any(v not in (None, "") for row in rows for v in row[len(INFO):])


def decisions(a: dict[int, set[str]], b: dict[int, set[str]], codes: list[str]) -> np.ndarray:
    """Per code the counts [both, only a, only b, neither] over the turns of a transcript."""
    if a.keys() != b.keys():
        raise ValueError("the two codings do not cover the same turns")
    out = np.zeros((len(codes), 4))
    for turn, found in a.items():
        for i, code in enumerate(codes):
            x, y = code in found, code in b[turn]
            out[i, 0 if x and y else 1 if x else 2 if y else 3] += 1
    return out


def kappa(counts: np.ndarray) -> np.ndarray:
    """Cohen's kappa from [both, only a, only b, neither] on the last axis.

    NaN where it is undefined: neither coder, or both coders always, used the code.
    """
    both, only_a, only_b, neither = np.moveaxis(np.asarray(counts, float), -1, 0)
    n = both + only_a + only_b + neither
    with np.errstate(divide="ignore", invalid="ignore"):
        observed = (both + neither) / n
        pa, pb = (both + only_a) / n, (both + only_b) / n
        chance = pa * pb + (1 - pa) * (1 - pb)
        return np.where(np.isclose(chance, 1), np.nan, (observed - chance) / (1 - chance))


def pooled_kappa(per_doc: np.ndarray) -> np.ndarray:
    """One kappa over every turn-and-code decision; `per_doc` is (..., docs, codes, 4)."""
    return kappa(np.asarray(per_doc).sum(axis=(-3, -2)))


def bootstrap(per_doc: dict[str, np.ndarray], n: int = 10_000, seed: int = SEED) -> dict:
    """95% intervals for pooled kappa of each row, resampling transcripts.

    All arrays share their transcripts, so one resample is used for all of them, and the
    difference between two rows keeps the pairing.
    """
    size = {len(v) for v in per_doc.values()}
    if len(size) != 1:
        raise ValueError("all rows must hold the same transcripts")
    size = size.pop()
    picks = np.random.default_rng(seed).integers(size, size=(n, size))
    return {name: pooled_kappa(v[picks]) for name, v in per_doc.items()}
