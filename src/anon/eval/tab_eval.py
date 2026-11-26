"""Thin wrapper around TAB's official evaluation.py (kept unmodified in data/raw/tab).

We import the official script rather than re-implementing the metrics, so our numbers
are directly comparable with Pilan et al. (2022).
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache

from anon.data.tab import TAB_DIR, tab_path

# Names of the official measures, mapped to the short names used in the paper.
KEY_MEASURES = {
    "recall_direct_entities": "ER_di",
    "recall_quasi_entities": "ER_qi",
    "token_recall": "token_R",
    "token_precision": "token_P",
    "token_f1": "token_F1",
    "weighted_token_precision": "WP",
}


@lru_cache(maxsize=1)
def _official_module():
    path = TAB_DIR / "evaluation.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_data.sh first")
    spec = importlib.util.spec_from_file_location("tab_official_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=3)
def _gold_corpus(split: str):
    return _official_module().GoldCorpus(str(tab_path(split)))


def evaluate_masks(
    split: str, masked: dict[str, list[tuple[int, int]]], use_bert: bool = True
) -> dict:
    """Score masked character spans per document with the official TAB metrics."""
    module = _official_module()
    docs = [module.MaskedDocument(doc_id, list(spans)) for doc_id, spans in masked.items()]
    return module.evaluate(_gold_corpus(split), docs, use_bert=use_bert)


def summary(measures: dict) -> dict:
    return {short: measures[full] for full, short in KEY_MEASURES.items() if full in measures}
