"""Apply anonymisation levels L1-L3 to any corpus, from a saved detector run.

The companion to `apply_levels.py`, which stays TAB-only because its settings are frozen.
This one takes a corpus name and a detector run, so the levels can be produced for
SynthPAI, whose anonymised texts the RQ2 attacker needs.

    uv run python scripts/run_baseline_corpus.py gliner --corpus synthpai --no-score --threshold 0.3
    uv run python scripts/apply_levels_corpus.py --corpus synthpai --spans gliner_t0.3 --levels L1 L3
    uv run python scripts/apply_levels_corpus.py --corpus synthpai --spans gliner_t0.3 --levels L2 \
        --model Llama-3.1-8B

Two things differ from the TAB path and both belong in the write-up:

* **The DIRECT/QUASI split is inferred.** Baseline detectors return an entity type and no
  identifier type, so `anon.anonymise.identifier_type` assigns one from the label. Without
  it every unit counts as DIRECT and all three levels produce the same text.
* **No coreference check.** TAB records which mentions are the same person, so
  `apply_levels.py` can report whether each person got exactly one token. A corpus without
  gold annotations cannot be checked that way, and pseudonym consistency on it rests only
  on the levels' own surface-form grouping.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from contextlib import contextmanager

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.anonymise.identifier_type import label_spans
from anon.anonymise.levels import LEVELS, apply_level
from anon.data.dialogpii import load_dialogpii
from anon.data.ratbench import load_ratbench
from anon.data.synthpai import load_synthpai_authors
from anon.detectors.base import Span
from anon.eval.consistency import token_consistency

CORPORA = {
    "synthpai": lambda: [a.document() for a in load_synthpai_authors()],
    "dialogpii": lambda: load_dialogpii("EN"),
    "ratbench_d1": lambda: [i.document(direct_only=True)
                            for i in load_ratbench("english", difficulties=(1,))],
    # All 300 English transcripts, for the attacker rather than the detectors: its
    # gold spans are only reliable at difficulty 1 (see ratbench_d1), so this is
    # --no-score only, and exists to produce spans the levels can act on.
    "ratbench": lambda: [i.document(direct_only=True)
                         for i in load_ratbench("english")],
}


@contextmanager
def _keep_unwritten(responses, generaliser, written: set[str]):
    """On exit, also after an error, write the cached responses not yet in `responses`."""
    try:
        yield
    finally:
        if responses:
            for key, r in generaliser.cache.items():
                if key not in written:
                    responses.write(json.dumps(r) + "\n")
            responses.flush()


def run_spans(raw: list) -> list[Span]:
    """Spans from a saved run: 4 fields from a baseline, 6 from the LLM detector."""
    spans = []
    for row in raw:
        if len(row) == 6:
            start, end, label, ident, score, doc_wide = row
            source = "detector+doc" if doc_wide else "detector"
        else:
            start, end, label, score = row
            ident, source = None, "detector"
        spans.append(Span(start, end, label, score=math.nan if score is None else score,
                          source=source, identifier_type=ident))
    return label_spans(spans)  # fills DIRECT/QUASI where the detector gave none


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", "--part", default="synthpai", choices=sorted(CORPORA),
                        help="--part is the name scripts/hpc/llm_tab.sbatch uses")
    parser.add_argument("--spans", required=True, help="detector run name, e.g. gliner_t0.3")
    parser.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    parser.add_argument("--model", default=None, help="generaliser model (L2)")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--prompt", default="v1", help="generaliser prompt version")
    parser.add_argument("--replay", default=None,
                        help="saved generaliser responses.jsonl; never calls the server")
    parser.add_argument("--resume", default=None,
                        help="reuse a saved responses.jsonl and ask the server for the rest")
    args = parser.parse_args()

    docs = CORPORA[args.corpus]()[: args.limit]
    path = RESULTS_DIR / "runs" / f"{args.corpus}_{args.spans}" / "spans.json"
    if not path.exists():
        parser.error(f"{path} not found; run run_baseline_corpus.py for this corpus first")
    detected = json.loads(path.read_text(encoding="utf-8"))
    missing = [d.doc_id for d in docs if d.doc_id not in detected]
    if missing:
        parser.error(f"{len(missing)} documents are not in {path}, e.g. {missing[0]}")

    generaliser = None
    if "L2" in args.levels:
        if not args.model:
            parser.error("L2 needs --model (and a server, or --replay)")
        from anon.anonymise.generalise import LlmGeneraliser
        cache = {}
        saved = args.replay or args.resume
        if saved:  # read fully before the output file (possibly the same path) is reopened
            with open(saved, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:  # last line cut off by an interrupted run
                        continue
                    cache[r["key"]] = r
        generaliser = LlmGeneraliser(args.model, base_url=args.base_url,
                                     prompt_version=args.prompt, cache=cache,
                                     offline=bool(args.replay))

    base = RESULTS_DIR / "levels" / f"{args.corpus}_{args.spans}"
    if "L2" in args.levels:
        settings = {"model": args.model, "prompt": args.prompt}
        saved_settings = base / "L2" / "settings.json"
        if (saved_settings.exists()
                and json.loads(saved_settings.read_text(encoding="utf-8")) != settings):
            parser.error(f"{saved_settings.parent} holds an L2 run with other settings "
                         f"({saved_settings.read_text(encoding='utf-8').strip()}); move it first")
        saved_settings.parent.mkdir(parents=True, exist_ok=True)
        saved_settings.write_text(json.dumps(settings) + "\n", encoding="utf-8", newline="\n")

    for level in args.levels:
        out_dir = base / level
        out_dir.mkdir(parents=True, exist_ok=True)
        actions, consistency, checked = Counter(), Counter(), 0
        responses = ((out_dir / "responses.jsonl").open("w", encoding="utf-8", newline="\n")
                     if level == "L2" else None)
        written: set[str] = set()
        with ((out_dir / "docs.jsonl").open("w", encoding="utf-8", newline="\n") as texts,
              (out_dir / "log.jsonl").open("w", encoding="utf-8", newline="\n") as logs,
              _keep_unwritten(responses, generaliser, written)):
            for doc in tqdm(docs, desc=f"{level} on {args.corpus}"):
                spans = run_spans(detected[doc.doc_id])
                text, log = apply_level(doc.text, spans, level, generaliser, doc.doc_id)
                texts.write(json.dumps({"doc_id": doc.doc_id, "level": level, "text": text},
                                       ensure_ascii=False) + "\n")
                for entry in log:
                    logs.write(json.dumps(entry, ensure_ascii=False) + "\n")
                actions.update(e["action"] for e in log)
                if doc.annotations:  # only a corpus with gold coreference can be checked
                    consistency.update(token_consistency(doc.annotations[min(doc.annotations)], log))
                    checked += 1
                if responses:
                    for r in generaliser.records:
                        responses.write(json.dumps(r, ensure_ascii=False) + "\n")
                        written.add(r["key"])
                    responses.flush()
                    generaliser.records.clear()
        if responses:
            responses.close()
        print(f"\n{level} on {args.corpus} ({len(docs)} docs, spans: {args.spans}) -> {out_dir}")
        print("  actions:", dict(sorted(actions.items())))
        if checked:
            print(f"  direct entities vs gold coreference ({checked} docs):", dict(consistency))
        else:
            print("  no gold coreference in this corpus, so consistency is not checked")


if __name__ == "__main__":
    main()
