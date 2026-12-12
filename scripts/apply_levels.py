"""Apply anonymisation levels L1–L3 to TAB documents and write the texts and decision logs.

Spans come from a saved detector run (results/runs/tab_<part>_<run>/spans.json) or from
one TAB annotator's gold DIRECT/QUASI mentions (--spans gold), which keeps detection errors
out of the levels while they are being built.

    uv run python scripts/apply_levels.py --part dev_tune --spans gold --levels L1 L3 --limit 5
    uv run python scripts/apply_levels.py --part dev_tune --spans llm_Qwen3.5-9B_v3_doc_filt \
        --levels L2 --model qwen3.5-9b --base-url http://localhost:8000/v1

L2 needs an OpenAI-compatible server for the generaliser, unless --replay points to a saved
generaliser responses.jsonl; --resume finishes an interrupted run from that file. Outputs go to results/levels/tab_<part>_<spans>/<level>/.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from contextlib import contextmanager

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.anonymise.levels import LEVELS, apply_level
from anon.data.tab import load_tab, load_tab_dev_part
from anon.detectors.base import Span
from anon.eval.consistency import token_consistency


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


def gold_spans(doc, annotator: str) -> list[Span]:
    ann = doc.annotations[annotator]
    return [Span(m["start_offset"], m["end_offset"], m["entity_type"], score=1.0,
                 source=f"gold:{annotator}", identifier_type=m["identifier_type"])
            for m in ann["entity_mentions"] if m["identifier_type"] in ("DIRECT", "QUASI")]


def run_spans(raw: list) -> list[Span]:
    return [Span(s, e, label, score=math.nan if score is None else score,
                 source="detector+doc" if doc_wide else "detector", identifier_type=ident)
            for s, e, label, ident, score, doc_wide in raw]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default="dev_tune", choices=["dev_tune", "dev_calib", "test"])
    parser.add_argument("--spans", default="gold",
                        help="'gold' or a detector run name, e.g. llm_Qwen3.5-9B_v3_doc_filt")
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

    docs = (load_tab("test") if args.part == "test" else load_tab_dev_part(args.part))[: args.limit]
    detected = None
    if args.spans != "gold":
        path = RESULTS_DIR / "runs" / f"tab_{args.part}_{args.spans}" / "spans.json"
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

    base = RESULTS_DIR / "levels" / f"tab_{args.part}_{args.spans}"
    if "L2" in args.levels:
        # One L2 folder per part and spans: refuse to overwrite a run made with another
        # generaliser model or prompt.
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
        actions, consistency = Counter(), Counter()
        # L2 responses are written per document, so an interrupted run keeps what it paid
        # for: pass the file to --resume. Loaded responses this run did not reach (--limit,
        # a crash, a replay with other settings) are written back at the end, so a run never
        # loses responses from the file it was given.
        responses = ((out_dir / "responses.jsonl").open("w", encoding="utf-8", newline="\n")
                     if level == "L2" else None)
        written = set()
        with ((out_dir / "docs.jsonl").open("w", encoding="utf-8", newline="\n") as texts,
              (out_dir / "log.jsonl").open("w", encoding="utf-8", newline="\n") as logs,
              _keep_unwritten(responses, generaliser, written)):
            for doc in tqdm(docs, desc=level):
                annotator = min(doc.annotations)  # also the one --spans gold uses
                spans = (gold_spans(doc, annotator) if detected is None
                         else run_spans(detected[doc.doc_id]))
                text, log = apply_level(doc.text, spans, level, generaliser, doc.doc_id)
                texts.write(json.dumps({"doc_id": doc.doc_id, "level": level, "text": text}) + "\n")
                for entry in log:
                    logs.write(json.dumps(entry) + "\n")
                actions.update(e["action"] for e in log)
                consistency.update(token_consistency(doc.annotations[annotator], log))
                if responses:
                    for r in generaliser.records:
                        responses.write(json.dumps(r) + "\n")
                        written.add(r["key"])
                    responses.flush()
                    generaliser.records.clear()
        if responses:
            responses.close()
        print(f"\n{level} on TAB {args.part} ({len(docs)} docs, spans: {args.spans}) -> {out_dir}")
        print("  actions:", dict(sorted(actions.items())))
        print("  direct entities vs TAB coreference (first annotator):",
              dict(consistency))


if __name__ == "__main__":
    main()
