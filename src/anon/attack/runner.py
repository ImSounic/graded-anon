"""One attacker run over one corpus at one level: the loop both attack scripts share.

A script supplies its people, their texts and their true attributes; this module asks the
model, saves every answer as it arrives, and scores. Saved answers must never be lost, so
the file handling lives here once instead of once per corpus.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm

from anon.attack.attacker import ATTRIBUTES, AttributeAttacker, build_messages
from anon.attack.scoring import aggregate, constant_guess_floor, score_attack

LEVELS = ("original", "L1", "L2", "L3")


@dataclass(frozen=True)
class Subject:
    """One person to attack: their original text and the true value per attribute."""
    id: str
    text: str
    truth: dict[str, object]
    extra: dict = field(default_factory=dict)  # copied into guesses.json


def load_texts(level: str, docs: Path | None, subjects: list[Subject]) -> dict[str, str]:
    """subject id -> the text the attacker sees at this level."""
    if level == "original":
        return {s.id: s.text for s in subjects}
    if docs is None:
        raise SystemExit(f"--level {level} needs --docs pointing at that level's docs.jsonl")
    texts: dict[str, str] = {}
    with docs.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                texts[row["doc_id"]] = row["text"]
    return texts


def load_saved(path: Path) -> dict[str, dict]:
    """key -> saved answer; skips a line cut off by an interrupted run, even mid-character."""
    saved: dict[str, dict] = {}
    with path.open("rb") as f:
        for line in f:
            try:
                record = json.loads(line.decode("utf-8"))
            except ValueError:  # broken JSON or broken UTF-8
                continue
            saved[record["key"]] = record
    return saved


def open_responses(path: Path, cache: dict[str, dict]):
    """Open a run's responses for appending, with every saved answer already in the file.

    Refuses if the file holds answers that `cache` lacks, for example after a replay of
    another level's file, because replacing it would lose them.

    The saved answers go to a temporary file that then takes the old one's place, so a run
    that stops early or never matches them cannot lose any.
    """
    if path.exists() and path.stat().st_size and (not cache or load_saved(path).keys() - cache.keys()):
        raise SystemExit(f"{path} already holds answers this run would lose; continue that "
                         f"file with --resume, or keep it and write elsewhere with --tag")
    part = path.with_name(path.name + ".part")
    with part.open("w", encoding="utf-8", newline="\n") as f:
        for record in cache.values():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(part, path)
    return path.open("a", encoding="utf-8", newline="\n")


def readable(content: str) -> bool:
    """False for an empty, cut-off or malformed answer; an empty list of guesses is fine."""
    try:
        return isinstance(json.loads(content)["guesses"], list)
    except (json.JSONDecodeError, KeyError, TypeError):
        return False


def attack_parser(prompt: str) -> argparse.ArgumentParser:
    """The options every attack script takes; `prompt` is the default prompt version."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model name the server serves")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--prompt", default=prompt)
    parser.add_argument("--level", default="original", choices=LEVELS)
    parser.add_argument("--docs", type=Path, default=None,
                        help="docs.jsonl of anonymised texts, for a level other than original")
    parser.add_argument("--limit", type=int, default=None, help="only the first N people")
    parser.add_argument("--replay", default=None,
                        help="saved responses.jsonl; re-scores without calling the server")
    parser.add_argument("--resume", default=None,
                        help="reuse a saved responses.jsonl and ask the server for the rest")
    parser.add_argument("--tag", default="", help="suffix for the output folder")
    parser.add_argument("--max-output-tokens", type=int, default=1024,
                        help="answer limit, reasoning included; part of the cache key, so a "
                             "replay needs the value of the saved run")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "high"),
                        help="for reasoning models such as gpt-oss")
    parser.add_argument("--require-all", action="store_true",
                        help="the answer must hold one item per attribute")
    return parser


def run_attack(args: argparse.Namespace, corpus: str, subjects: list[Subject], results_dir: Path,
               attributes: tuple[str, ...] = ATTRIBUTES, settings: dict | None = None) -> None:
    """Attack every subject, save the answers and write guesses.json and scores.json."""
    texts = load_texts(args.level, args.docs, subjects)

    cache: dict[str, dict] = {}
    saved = args.replay or args.resume
    if saved:  # read fully before the output file, possibly the same path, is reopened
        cache = load_saved(Path(saved))

    attacker = AttributeAttacker(args.model, base_url=args.base_url,
                                 prompt_version=args.prompt, cache=cache,
                                 max_output_tokens=args.max_output_tokens,
                                 temperature=args.temperature,
                                 reasoning_effort=args.reasoning_effort,
                                 offline=bool(args.replay), attributes=attributes,
                                 require_all=args.require_all)

    out_dir = results_dir / "attacks" / f"{corpus}_{args.level}_{attacker.name}{args.tag}"
    if saved:
        keys = {attacker._key(build_messages(attacker.system_prompt, t)) for t in texts.values()}
        if not keys & set(cache):
            raise SystemExit(f"no answer in {saved} matches these settings; use the saved run's "
                             f"--model, --prompt, --docs, --max-output-tokens, --temperature "
                             f"--reasoning-effort and --require-all")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_person, scored, missing, failed, consecutive = [], [], 0, [], 0
    truncated = unreadable = no_guesses = 0
    stopped = False
    known = set(cache)  # already in the file when it is opened
    with open_responses(out_dir / "responses.jsonl", cache) as responses:
        for subject in tqdm(subjects, desc=f"{attacker.name} on {args.level}"):
            text = texts.get(subject.id)
            if not text:
                missing += 1
                continue
            try:
                attack = attacker.attack(subject.id, text, args.level)
                consecutive = 0
            except (RuntimeError, KeyError) as e:
                # A server that has gone away refuses every request. Skipping one person
                # at a time costs ~3 min each in retries, so stop after a few in a row and
                # keep what is saved: re-run with --resume once the server is back.
                consecutive += 1
                failed.append({"subject": subject.id, "chars": len(text), "error": str(e)[:200]})
                if consecutive >= 3 and not args.replay:
                    stopped = True
                    tqdm.write(f"\n  {consecutive} failures in a row - the server looks gone."
                               f"\n  {len(scored)} people are saved; restart it and re-run"
                               f" with --resume.")
                    break
                # One person the server refuses (usually longer than the context) must
                # not throw away the whole run. Record it and carry on; a failed one
                # is left out of the rates rather than counted as a miss, which would
                # quietly understate the attacker.
                tqdm.write(f"  skipped {subject.id}: {str(e)[:120]}")
                continue
            truncated += attack.finish_reason == "length"
            if not readable(attacker.records[-1]["content"]):
                unreadable += 1
            elif not attack.guesses:
                no_guesses += 1
            row = score_attack(attack.guesses, subject.truth, attributes=attributes)
            per_person.append({"subject": subject.id, **subject.extra,
                               "guesses": attack.guesses, "scores": row})
            scored.append(row)
            for record in attacker.records:
                if record["key"] not in known:
                    responses.write(json.dumps(record, ensure_ascii=False) + "\n")
                    known.add(record["key"])
            attacker.records.clear()
            responses.flush()

    totals = aggregate(scored)
    # The floor comes from the same people the attacker saw, so it is comparable.
    truths: dict[str, list[str]] = {}
    for subject in subjects:
        if subject.id in texts:
            for attribute, value in subject.truth.items():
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
        json.dumps({**(settings or {}), "level": args.level, "model": args.model, "prompt": args.prompt,
                    "docs": args.docs.as_posix() if args.docs else None,
                    "n_subjects": len(scored), "missing_texts": missing,
                    "n_failed": len(failed), "failed": failed,
                    "max_output_tokens": args.max_output_tokens,
                    "temperature": args.temperature, "reasoning_effort": args.reasoning_effort,
                    "require_all": args.require_all,
                    "n_truncated": truncated,
                    "n_unreadable": unreadable, "n_no_guesses": no_guesses,
                    "totals": totals}, indent=1),
        encoding="utf-8", newline="\n")

    print(f"\n{attacker.name} on {args.level}: {len(scored)} people"
          + (f", {missing} with no text at this level" if missing else "")
          + (f", {len(failed)} refused by the server" if failed else "")
          + f", {truncated} cut off, {unreadable} unreadable, {no_guesses} with no guesses")
    if failed:
        print("  refused: " + ", ".join(f"{f['subject']} ({f['chars']} chars)" for f in failed[:8]))
    print(f"{'attribute':<24}{'n':>5}{'top1':>8}{'any':>8}{'answered':>9}{'t1|ans':>8}"
          f"{'floor':>8}{'lift':>8}  always-guess")
    for attribute, row in sorted(totals.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        floor = row.get("floor")
        tail = (f"{floor:>8.3f}{row['lift']:>+8.3f}  {str(row.get('floor_guess'))[:28]}"
                if floor is not None else f"{'-':>8}{'-':>8}")
        print(f"{attribute:<24}{row['n']:>5}{row['top1_rate']:>8.3f}{row['any_rate']:>8.3f}"
              f"{row['guessed'] / max(row['n'], 1):>9.3f}"
              f"{row['top1'] / max(row['guessed'], 1):>8.3f}{tail}")
    print("\n  answered = share the attacker guessed at all; t1|ans = top1 among those. A model that"
          "\n  stays silent when unsure scores a lower top1, so compare models on both.")
    print("  lift = how much the attacker beats always naming the single commonest value.")
    print("  An attribute at or below its floor carries no signal and cannot fall further.")
    print(f"\noutputs in {out_dir}")
    if stopped:
        raise SystemExit(f"stopped early with {len(scored)} of {len(subjects)} people; use --resume")
