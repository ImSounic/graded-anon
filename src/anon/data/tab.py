"""Loader for the Text Anonymization Benchmark (TAB; Pilan et al., 2022).

The corpus is fetched by `scripts/download_data.sh` into data/raw/tab.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from anon import DATA_DIR

TAB_DIR = DATA_DIR / "raw" / "tab"
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class TabDocument:
    doc_id: str
    text: str
    task: str  # who to protect, e.g. "Mask all identifying information about the applicant"
    annotations: dict  # annotator id -> {"entity_mentions": [...]}


def tab_path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown TAB split {split!r}; expected one of {SPLITS}")
    path = TAB_DIR / f"echr_{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_data.sh first")
    return path


def load_tab(split: str) -> list[TabDocument]:
    with tab_path(split).open(encoding="utf-8") as f:
        raw = json.load(f)
    return [
        TabDocument(
            doc_id=d["doc_id"],
            text=d["text"],
            task=d.get("task", ""),
            annotations=d["annotations"],
        )
        for d in raw
    ]


# TAB dev is split once, by a fixed seed, into a half for prompt and threshold tuning
# and a half used only for conformal calibration. The split is committed so every
# run and every team member uses the same documents.
DEV_SPLIT_PATH = DATA_DIR / "splits" / "tab_dev_split.json"
DEV_SPLIT_SEED = 20261126


def make_dev_split(seed: int = DEV_SPLIT_SEED) -> dict[str, list[str]]:
    import random

    ids = sorted(d.doc_id for d in load_tab("dev"))
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    return {"seed": seed, "dev_tune": sorted(ids[:half]), "dev_calib": sorted(ids[half:])}


def load_tab_dev_part(part: str) -> list[TabDocument]:
    """Documents of the `dev_tune` or `dev_calib` half of TAB dev."""
    split = json.loads(DEV_SPLIT_PATH.read_text(encoding="utf-8"))
    if part not in ("dev_tune", "dev_calib"):
        raise ValueError(f"unknown dev part {part!r}")
    wanted = set(split[part])
    return [d for d in load_tab("dev") if d.doc_id in wanted]
