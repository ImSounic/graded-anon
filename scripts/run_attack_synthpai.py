"""RQ2 / H2a: run the attacker over SynthPAI authors and score it against their profiles.

One level per run, so the L1 > L2 > L3 curve is four runs plus the original:

    uv run python scripts/run_attack_synthpai.py --model Llama-3.1-8B --level original
    uv run python scripts/run_attack_synthpai.py --model Llama-3.1-8B --level L2 \
        --docs results/levels/synthpai_llm_Qwen3.5-9B_v3_doc_filt/L2/docs.jsonl

`--level original` reads the authors' own comments. Any other level reads the anonymised
texts `apply_levels.py` wrote, matched to authors by doc_id. Every response is saved, so
`--replay` re-scores a finished run without touching a server: use that whenever the
scoring rules change, rather than paying for the generation twice.

Needs a server: `llama-server` locally, or vLLM on the cluster. Reported runs belong on
the cluster (DECISIONS, 26 November).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.attack.attacker import AttributeAttacker
from anon.attack.scoring import aggregate, constant_guess_floor, score_attack
from anon.data.synthpai import load_synthpai_authors

LEVELS = ("original", "L1", "L2", "L3")


def load_texts(level: str, docs: Path | None, authors) -> dict[str, str]:
    """subject id -> the text the attacker sees at this level."""
    if level == "original":
        return {a.author: a.text for a in authors}
    if docs is None:
        raise SystemExit(f"--level {level} needs --docs pointing at that level's docs.jsonl")
    texts: dict[str, str] = {}
    with docs.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                texts[row["doc_id"]] = row["text"]
    return texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model name the server serves")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--prompt", default="v1")
    parser.add_argument("--level", default="original", choices=LEVELS)
    parser.add_argument("--docs", type=Path, default=None,
                        help="docs.jsonl of anonymised texts, for a level other than original")
    parser.add_argument("--limit", type=int, default=None, help="only the first N authors")
    parser.add_argument("--replay", default=None,
                        help="saved responses.jsonl; re-scores without calling the server")
    parser.add_argument("--resume", default=None,
                        help="reuse a saved responses.jsonl and ask the server for the rest")
    parser.add_argument("--tag", default="", help="suffix for the output folder")
    args = parser.parse_args()

    authors = load_synthpai_authors()[: args.limit]
    texts = load_texts(args.level, args.docs, authors)

    cache: dict[str, dict] = {}
    saved = args.replay or args.resume
    if saved:  # read fully before the output file, possibly the same path, is reopened
        with open(saved, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:  # last line cut off by an interrupted run
                    continue
                cache[record["key"]] = record

    attacker = AttributeAttacker(args.model, base_url=args.base_url,
                                 prompt_version=args.prompt, cache=cache,
                                 offline=bool(args.replay))

    out_dir = RESULTS_DIR / "attacks" / f"synthpai_{args.level}_{attacker.name}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_person, scored, missing, failed, consecutive = [], [], 0, [], 0
    with (out_dir / "responses.jsonl").open("w", encoding="utf-8", newline="\n") as responses:
        for author in tqdm(authors, desc=f"{attacker.name} on {args.level}"):
            text = texts.get(author.author)
            if not text:
                missing += 1
                continue
            try:
                attack = attacker.attack(author.author, text, args.level)
                consecutive = 0
            except (RuntimeError, KeyError) as e:
                # A server that has gone away refuses every request. Skipping one author
                # at a time costs ~3 min each in retries, so stop after a few in a row and
                # keep what is saved: re-run with --resume once the server is back.
                consecutive += 1
                if consecutive >= 3:
                    tqdm.write(f"\n  {consecutive} failures in a row - the server looks gone."
                               f"\n  {len(scored)} authors are saved; restart it and re-run"
                               f" with --resume.")
                    break
                # One author the server refuses (usually longer than the context) must
                # not throw away the whole run. Record it and carry on; a failed author
                # is left out of the rates rather than counted as a miss, which would
                # quietly understate the attacker.
                failed.append({"subject": author.author, "chars": len(text), "error": str(e)[:200]})
                tqdm.write(f"  skipped {author.author}: {str(e)[:120]}")
                continue
            row = score_attack(attack.guesses, author.attributes)
            per_person.append({"subject": author.author, "guesses": attack.guesses,
                               "scores": row})
            scored.append(row)
            for record in attacker.records:
                responses.write(json.dumps(record, ensure_ascii=False) + "\n")
            attacker.records.clear()
            responses.flush()

    totals = aggregate(scored)
    # The floor comes from the same people the attacker saw, so it is comparable.
    truths: dict[str, list[str]] = {}
    for author in authors:
        if author.author in texts:
            for attribute, value in author.attributes.items():
                if attribute in totals and value not in (None, ""):
                    truths.setdefault(attribute, []).append(str(value))
    floors = constant_guess_floor(truths)
    for attribute, row in floors.items():
        if attribute in totals:
            totals[attribute]["floor"] = row["floor"]
            totals[attribute]["floor_guess"] = row["guess"]
            totals[attribute]["lift"] = totals[attribute]["top1_rate"] - row["floor"]
    (out_dir / "guesses.json").write_text(json.dumps(per_person, indent=1, ensure_ascii=False),
                                          encoding="utf-8", newline="\n")
    (out_dir / "scores.json").write_text(
        json.dumps({"level": args.level, "model": args.model, "prompt": args.prompt,
                    "n_subjects": len(scored), "missing_texts": missing,
                    "n_failed": len(failed), "failed": failed,
                    "totals": totals}, indent=1),
        encoding="utf-8", newline="\n")

    print(f"\n{attacker.name} on {args.level}: {len(scored)} people"
          + (f", {missing} with no text at this level" if missing else "")
          + (f", {len(failed)} refused by the server" if failed else ""))
    if failed:
        print("  refused: " + ", ".join(f"{f['subject']} ({f['chars']} chars)" for f in failed[:8]))
    print(f"{'attribute':<22}{'n':>5}{'top1':>8}{'any':>8}{'floor':>8}{'lift':>8}  always-guess")
    for attribute, row in sorted(totals.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        floor = row.get("floor")
        tail = (f"{floor:>8.3f}{row['lift']:>+8.3f}  {str(row.get('floor_guess'))[:28]}"
                if floor is not None else f"{'-':>8}{'-':>8}")
        print(f"{attribute:<22}{row['n']:>5}{row['top1_rate']:>8.3f}{row['any_rate']:>8.3f}{tail}")
    print("\n  lift = how much the attacker beats always naming the single commonest value.")
    print("  An attribute at or below its floor carries no signal and cannot fall further.")
    print(f"\noutputs in {out_dir}")


if __name__ == "__main__":
    main()
