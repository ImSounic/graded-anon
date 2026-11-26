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
    with tab_path(split).open() as f:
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
