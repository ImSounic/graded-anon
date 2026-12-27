"""RQ2: run the attacker over RAT-Bench transcripts and score it against their profiles.

The second corpus for the attacker. SynthPAI is Reddit comments, where people rarely
name themselves; RAT-Bench is medical consultations, meetings and assistant chats, where
they often do. That is the contrast worth having: on SynthPAI L1 bought almost nothing,
and the open question is whether that was a property of the genre or of the levels.

One level per run, as for SynthPAI:

    uv run python scripts/run_attack_ratbench.py --model Llama-3.1-8B --level original
    uv run python scripts/run_attack_ratbench.py --model Llama-3.1-8B --level L3 \
        --docs results/levels/ratbench_gliner_t0.3/L3/docs.jsonl

RAT-Bench records a census-coded attribute set of its own, and each transcript carries
only some of it, so an item is scored on the attributes its own profile holds. Its direct
identifiers (name, SSN, card, phone, address, zip, email) are not attacked: those are
detector targets. See anon.data.ratbench.ATTACK_KEYS.

Every response is saved, so `--replay` re-scores a finished run without a server.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from anon import RESULTS_DIR
from anon.attack.attacker import RATBENCH_ATTRIBUTES, AttributeAttacker
from anon.attack.scoring import aggregate, constant_guess_floor, score_attack
from anon.data.ratbench import load_ratbench

LEVELS = ("original", "L1", "L2", "L3")


def load_texts(level: str, docs: Path | None, items) -> dict[str, str]:
    """item id -> the text the attacker sees at this level."""
    if level == "original":
        return {i.item_id: i.text for i in items}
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
    parser.add_argument("--prompt", default="ratbench_v1")
    parser.add_argument("--level", default="original", choices=LEVELS)
    parser.add_argument("--docs", type=Path, default=None,
                        help="docs.jsonl of anonymised texts, for a level other than original")
    parser.add_argument("--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        choices=[1, 2, 3], help="RAT-Bench difficulty grades to include")
    parser.add_argument("--limit", type=int, default=None, help="only the first N transcripts")
    parser.add_argument("--replay", default=None,
                        help="saved responses.jsonl; re-scores without calling the server")
    parser.add_argument("--resume", default=None,
                        help="reuse a saved responses.jsonl and ask the server for the rest")
    parser.add_argument("--tag", default="", help="suffix for the output folder")
    args = parser.parse_args()

    items = load_ratbench("english", difficulties=tuple(sorted(args.difficulty)))[: args.limit]
    texts = load_texts(args.level, args.docs, items)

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
                                 offline=bool(args.replay),
                                 attributes=RATBENCH_ATTRIBUTES)

    grades = "".join(str(d) for d in sorted(args.difficulty))
    out_dir = (RESULTS_DIR / "attacks"
               / f"ratbench_d{grades}_{args.level}_{attacker.name}{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_item, scored, missing, failed, consecutive = [], [], 0, [], 0
    with (out_dir / "responses.jsonl").open("w", encoding="utf-8", newline="\n") as responses:
        for item in tqdm(items, desc=f"{attacker.name} on {args.level}"):
            text = texts.get(item.item_id)
            if not text:
                missing += 1
                continue
            try:
                attack = attacker.attack(item.item_id, text, args.level)
                consecutive = 0
            except (RuntimeError, KeyError) as e:
                # A server that has gone away refuses every request, so stop after a few
                # in a row and keep what is saved; re-run with --resume once it is back.
                consecutive += 1
                if consecutive >= 3:
                    tqdm.write(f"\n  {consecutive} failures in a row - the server looks gone."
                               f"\n  {len(scored)} transcripts are saved; restart it and"
                               f" re-run with --resume.")
                    break
                failed.append({"subject": item.item_id, "chars": len(text),
                               "error": str(e)[:200]})
                tqdm.write(f"  skipped {item.item_id}: {str(e)[:120]}")
                continue
            row = score_attack(attack.guesses, item.attack_truth(),
                               attributes=RATBENCH_ATTRIBUTES)
            per_item.append({"subject": item.item_id, "scenario": item.scenario,
                             "difficulty": item.difficulty,
                             "guesses": attack.guesses, "scores": row})
            scored.append(row)
            for record in attacker.records:
                responses.write(json.dumps(record, ensure_ascii=False) + "\n")
            attacker.records.clear()
            responses.flush()

    totals = aggregate(scored)
    # The floor comes from the same transcripts the attacker saw, so it is comparable.
    truths: dict[str, list[str]] = {}
    for item in items:
        if item.item_id in texts:
            for attribute, value in item.attack_truth().items():
                if attribute in totals and value not in (None, ""):
                    truths.setdefault(attribute, []).append(str(value))
    floors = constant_guess_floor(truths)
    for attribute, row in floors.items():
        if attribute in totals:
            totals[attribute]["floor"] = row["floor"]
            totals[attribute]["floor_guess"] = row["guess"]
            totals[attribute]["lift"] = totals[attribute]["top1_rate"] - row["floor"]

    (out_dir / "guesses.json").write_text(json.dumps(per_item, indent=1, ensure_ascii=False),
                                          encoding="utf-8", newline="\n")
    (out_dir / "scores.json").write_text(
        json.dumps({"corpus": "ratbench", "difficulties": sorted(args.difficulty),
                    "level": args.level, "model": args.model, "prompt": args.prompt,
                    "n_subjects": len(scored), "missing_texts": missing,
                    "n_failed": len(failed), "failed": failed,
                    "totals": totals}, indent=1),
        encoding="utf-8", newline="\n")

    print(f"\n{attacker.name} on {args.level}: {len(scored)} transcripts"
          + (f", {missing} with no text at this level" if missing else "")
          + (f", {len(failed)} refused by the server" if failed else ""))
    print(f"{'attribute':<24}{'n':>5}{'top1':>8}{'any':>8}{'floor':>8}{'lift':>8}  always-guess")
    for attribute, row in sorted(totals.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        floor = row.get("floor")
        tail = (f"{floor:>8.3f}{row['lift']:>+8.3f}  {str(row.get('floor_guess'))[:26]}"
                if floor is not None else f"{'-':>8}{'-':>8}")
        print(f"{attribute:<24}{row['n']:>5}{row['top1_rate']:>8.3f}{row['any_rate']:>8.3f}{tail}")
    print("\n  n differs per attribute: each transcript records only some of them.")
    print("  lift = how much the attacker beats always naming the single commonest value.")
    print(f"\noutputs in {out_dir}")


if __name__ == "__main__":
    main()
