"""Score any loaded corpus with TAB's official evaluation.py.

`anon.eval.tab_eval` scores TAB by pointing the official `GoldCorpus` at one of
TAB's own JSON files. The scorer only needs a JSON list whose entries carry
`doc_id`, `text`, `annotations` and `dataset_type`, and every loader in
`anon.data` already produces that shape. So a corpus is scored by writing it out
in TAB's format once and pointing the same official scorer at it.

Doing it this way rather than reimplementing the metrics means a DialogPII number
and a TAB number are produced by identical code, which is the whole point of
using the official scorer.
"""

from __future__ import annotations

import json
from pathlib import Path

from anon import DATA_DIR
from anon.data.tab import TabDocument
from anon.eval.tab_eval import _official_module

GOLD_DIR = DATA_DIR / "processed" / "gold"


def write_tab_format(documents: list[TabDocument], path: Path, dataset_type: str = "test") -> Path:
    """Write documents as a TAB-format gold file the official scorer can read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{
        "doc_id": d.doc_id,
        "text": d.text,
        "task": d.task,
        "annotations": d.annotations,
        "dataset_type": dataset_type,
        "quality_checked": False,
        "meta": {},
    } for d in documents]
    path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    return path


def gold_file(name: str, documents: list[TabDocument], rebuild: bool = False) -> Path:
    """Cached gold file for a corpus, written on first use into data/processed/gold."""
    path = GOLD_DIR / f"{name}.json"
    if rebuild or not path.exists():
        write_tab_format(documents, path)
    return path


def evaluate_corpus(gold_path: Path, masked: dict[str, list[tuple[int, int]]],
                    use_bert: bool = True) -> dict:
    """Official TAB metrics for masked spans over any corpus written in TAB format."""
    module = _official_module()
    corpus = module.GoldCorpus(str(gold_path))
    docs = [module.MaskedDocument(doc_id, list(spans)) for doc_id, spans in masked.items()]
    return module.evaluate(corpus, docs, use_bert=use_bert)
