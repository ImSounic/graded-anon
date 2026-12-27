"""Run the LLM detector on TAB and score it with the official metrics.

Needs an OpenAI-compatible server (llama-server locally, vLLM on the cluster):

    uv run python scripts/run_llm_tab.py --model qwen3.5-9b --part dev_tune --limit 3
    uv run python scripts/run_llm_tab.py --model qwen3.5-9b --part test \
        --base-url http://localhost:8000/v1

--part is dev_tune or dev_calib (the fixed halves of TAB dev) or test.
--replay results/runs/<run>/responses.jsonl re-scores saved responses without a server;
--resume <same file> finishes an interrupted run, asking the server only for what is missing.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.data.tab import load_tab, load_tab_dev_part
from anon.detectors.base import merge_overlapping
from anon.detectors.llm_detector import SCORE_KINDS, LlmDetector
from anon.eval.tab_eval import evaluate_masks, summary

TASK_PREFIX = "Task: Annotate the document to anonymise the following person:"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model name the server expects")
    parser.add_argument("--base-url", default=None, help="default: $ANON_LLM_BASE_URL or :8080")
    parser.add_argument("--part", default="dev_tune", choices=["dev_tune", "dev_calib", "test"])
    parser.add_argument("--prompt", default="v1", help="prompt version (src/anon/llm/prompts)")
    parser.add_argument("--chunk-tokens", type=int, default=400)
    parser.add_argument("--score", default="p_first", choices=SCORE_KINDS)
    parser.add_argument("--replay", default=None,
                        help="re-score a saved responses.jsonl; never calls the server")
    parser.add_argument("--resume", default=None,
                        help="reuse a saved responses.jsonl and ask the server for the rest")
    parser.add_argument("--chunk-only", action="store_true",
                        help="mask strings only in the chunk that listed them (no '_doc' suffix)")
    parser.add_argument("--no-filter", action="store_true",
                        help="keep generic roles and legal references the model lists (no '_filt')")
    parser.add_argument("--tag", default="", help="suffix for the output folder")
    parser.add_argument("--no-bert", action="store_true", help="skip BERT-weighted precision")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    args = parser.parse_args()

    docs = (load_tab("test") if args.part == "test" else load_tab_dev_part(args.part))[: args.limit]
    gold_split = "test" if args.part == "test" else "dev"

    cache = {}
    saved = args.replay or args.resume
    if saved:
        # Read fully before the output file (possibly the same path) is reopened for writing.
        with open(saved, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # last line cut off by an interrupted run
                    continue
                cache[r["key"]] = r
    detector = LlmDetector(
        args.model, base_url=args.base_url, prompt_version=args.prompt,
        max_chunk_tokens=args.chunk_tokens, score_kind=args.score, cache=cache,
        offline=bool(args.replay), propagate=not args.chunk_only,
        filter_generic=not args.no_filter,
    )

    out_dir = RESULTS_DIR / "runs" / f"tab_{args.part}_{detector.name}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # A replay times nothing real, so it keeps the wall time of the run that made the
    # responses (from the metrics.json next to the replayed file, if there is one).
    replayed_wall = None
    source_metrics = Path(args.replay).parent / "metrics.json" if args.replay else None
    if source_metrics and source_metrics.exists():
        old = json.loads(source_metrics.read_text(encoding="utf-8"))
        replayed_wall = old.get("stats", {}).get("wall_seconds_per_doc")

    # Responses are appended as they arrive, so an interrupted run keeps what it paid for:
    # pass the file to --resume to ask the server only for the missing passages.
    responses = (out_dir / "responses.jsonl").open("w", encoding="utf-8", newline="\n")
    started = time.perf_counter()
    spans, masked = {}, {}
    for doc in tqdm(docs, desc=detector.name):
        person = doc.task.removeprefix(TASK_PREFIX).strip() or None
        n_before = len(detector.records)
        found = detector.detect(doc.text, person=person, doc_id=doc.doc_id)
        for r in detector.records[n_before:]:
            responses.write(json.dumps(r) + "\n")
        responses.flush()
        spans[doc.doc_id] = [
            [s.start, s.end, s.label, s.identifier_type,
             None if math.isnan(s.score) else round(s.score, 6),
             s.source.endswith("+doc")]  # True: masked document-wide, scored elsewhere
            for s in found
        ]
        masked[doc.doc_id] = merge_overlapping(found)
    wall = time.perf_counter() - started
    responses.close()

    (out_dir / "spans.json").write_text(json.dumps(spans), encoding="utf-8", newline="\n")
    (out_dir / "masks.json").write_text(json.dumps(masked), encoding="utf-8", newline="\n")

    records = detector.records
    n_entities = sum(r["n_entities"] for r in records)
    stats = {
        "n_docs": len(docs),
        "n_chunks": len(records),
        "parse_failure_rate": sum(not r["parse_ok"] for r in records) / max(len(records), 1),
        "truncated_rate": sum(r["finish_reason"] == "length" for r in records)
        / max(len(records), 1),
        "salvaged_chunks": sum(r["salvaged"] for r in records),  # cut off; complete items kept
        "n_listed": sum(r["n_listed"] for r in records),
        "n_entities": n_entities,  # after dropping strings repeated within a chunk
        "unmatched_rate": sum(r["n_unmatched"] for r in records)
        / max(n_entities - detector.n_filtered, 1),  # of the entities kept after filtering
        "filtered_entities": detector.n_filtered,
        "propagated_spans": detector.n_propagated,
        "no_scores_rate": sum(1 for r in records for s in r["scores"] if not s)
        / max(n_entities, 1),
        "model_seconds_per_doc": sum(r["seconds"] for r in records) / max(len(docs), 1),
        "wall_seconds_per_doc": replayed_wall if args.replay else wall / max(len(docs), 1),
        "completion_tokens": sum(r["usage"].get("completion_tokens", 0) for r in records),
        "prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in records),
    }
    measures = evaluate_masks(gold_split, masked, use_bert=not args.no_bert)
    result = summary(measures)
    (out_dir / "metrics.json").write_text(json.dumps(
        {"summary": result, "all": measures, "stats": stats, "args": vars(args)}, indent=2))

    print(f"\n{detector.name} on TAB {args.part} ({len(docs)} docs); outputs in {out_dir}")
    for key, value in result.items():
        print(f"  {key:<10}{value:>8.3f}")
    for key, value in stats.items():
        print(f"  {key:<22}{value:>10.3f}" if isinstance(value, float)
              else f"  {key:<22}{str(value):>10}")  # None: wall time unknown for a replay


if __name__ == "__main__":
    main()
