"""Run a baseline detector on any corpus and score it with the official TAB metrics.

The companion to `run_baseline_tab.py`, which stays untouched because its settings
are frozen for the single TAB test run. This one takes a corpus name instead of a
TAB split, so the same detectors and the same official scorer can be pointed at
DialogPII or at RAT-Bench's difficulty-1 direct identifiers.

    uv run python scripts/run_baseline_corpus.py presidio_default --corpus dialogpii
    uv run python scripts/run_baseline_corpus.py gliner --corpus dialogpii --threshold 0.3
    uv run python scripts/run_baseline_corpus.py spacy_lg --corpus ratbench_d1 --no-bert

Outputs go to results/runs/<corpus>_<detector>/, beside the TAB runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Imported rather than copied, so a baseline is built exactly as it is for TAB.
from run_baseline_tab import DETECTORS, build_detector  # noqa: E402

from anon import RESULTS_DIR  # noqa: E402
from anon.data.dialogpii import drop_speaker_prefixes, load_dialogpii  # noqa: E402
from anon.data.ratbench import load_ratbench  # noqa: E402
from anon.data.synthpai import load_synthpai_authors  # noqa: E402
from anon.detectors.base import Span, merge_overlapping  # noqa: E402
from anon.eval.corpus_eval import evaluate_corpus, gold_file  # noqa: E402
from anon.eval.tab_eval import summary  # noqa: E402

# Corpora the official scorer can be pointed at: each needs gold spans.
CORPORA = {
    "dialogpii": lambda: load_dialogpii("EN"),
    # Only difficulty 1 direct identifiers are verbatim often enough to detect;
    # see the note in anon.data.ratbench.
    "ratbench_d1": lambda: [i.document(direct_only=True)
                            for i in load_ratbench("english", difficulties=(1,))],
    # No gold spans at all, so --no-score is required: this corpus exists here only to
    # produce spans for the levels, which the attacker is then run against.
    "synthpai": lambda: [a.document() for a in load_synthpai_authors()],
    # All 300 English transcripts, for the attacker rather than the detectors: its
    # gold spans are only reliable at difficulty 1 (see ratbench_d1), so this is
    # --no-score only, and exists to produce spans the levels can act on.
    "ratbench": lambda: [i.document(direct_only=True)
                         for i in load_ratbench("english")],
}
NO_GOLD = {"synthpai", "ratbench"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("detector", choices=DETECTORS)
    parser.add_argument("--corpus", default="dialogpii", choices=sorted(CORPORA))
    parser.add_argument("--threshold", type=float, default=0.5, help="GLiNER score threshold")
    parser.add_argument("--no-bert", action="store_true", help="skip BERT-weighted precision (WP)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    parser.add_argument("--rebuild-gold", action="store_true", help="rewrite the gold file")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score the saved spans.json instead of running the detector")
    parser.add_argument("--no-score", action="store_true",
                        help="detect and save spans only; required for a corpus without gold")
    args = parser.parse_args()

    documents = CORPORA[args.corpus]()
    if args.corpus in NO_GOLD and not args.no_score:
        parser.error(f"{args.corpus} has no gold spans; pass --no-score")
    gold_path = (None if args.no_score
                 else gold_file(args.corpus, documents, rebuild=args.rebuild_gold))
    if args.limit:  # a limited run needs a gold file holding only those documents
        documents = documents[: args.limit]
        if not args.no_score:
            gold_path = gold_file(f"{args.corpus}_first{args.limit}", documents, rebuild=True)

    detector = build_detector(args.detector, args.threshold)
    out_dir = RESULTS_DIR / "runs" / f"{args.corpus}_{detector.name}"
    by_id = {d.doc_id: d for d in documents}

    if args.rescore:  # the detector already ran; only the scoring changes
        saved = json.loads((out_dir / "spans.json").read_text(encoding="utf-8"))
        spans = saved
        found_by_doc = {doc_id: [Span(s, e, label, score=score)
                                 for s, e, label, score in rows]
                        for doc_id, rows in saved.items()}
        seconds_per_doc = float(json.loads(
            (out_dir / "metrics.json").read_text(encoding="utf-8")).get("seconds_per_doc", 0.0))
    else:
        started = time.perf_counter()
        found_by_doc = {doc.doc_id: detector.detect(doc.text)
                        for doc in tqdm(documents, desc=f"{detector.name} on {args.corpus}")}
        seconds_per_doc = (time.perf_counter() - started) / len(documents)
        spans = {doc_id: [[s.start, s.end, s.label, round(s.score, 4)] for s in found]
                 for doc_id, found in found_by_doc.items()}

    masked = {}
    dropped = 0
    for doc_id, found in found_by_doc.items():
        if args.corpus == "dialogpii":  # speaker labels are our scaffolding, not gold
            kept = drop_speaker_prefixes(by_id[doc_id].text, found)
            dropped += len(found) - len(kept)
            found = kept
        masked[doc_id] = merge_overlapping(found)
    if dropped:
        print(f"dropped {dropped} spans inside speaker labels before scoring")

    if args.no_score:
        measures, result = {}, {}
    else:
        measures = evaluate_corpus(gold_path, masked, use_bert=not args.no_bert)
        result = summary(measures)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spans.json").write_text(json.dumps(spans), encoding="utf-8", newline="\n")
    (out_dir / "masks.json").write_text(json.dumps(masked), encoding="utf-8", newline="\n")
    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": result, "all": measures, "corpus": args.corpus,
                    "seconds_per_doc": seconds_per_doc, "n_docs": len(documents)}, indent=2),
        encoding="utf-8", newline="\n")

    print(f"\n{detector.name} on {args.corpus} ({len(documents)} docs, "
          f"{seconds_per_doc:.2f} s/doc); outputs in {out_dir}")
    if result:
        print(f"{'metric':<10}{'value':>8}")
        for key, value in result.items():
            print(f"{key:<10}{value:>8.3f}")
    else:
        found = sum(len(v) for v in spans.values())
        print(f"spans only, not scored: {found} spans over {len(documents)} documents")


if __name__ == "__main__":
    main()
