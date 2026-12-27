"""Let one model code DialogPII transcripts with the codebook (RQ2, usefulness; H2b).

    ANON_SCRIPT=run_ai_coding.py sbatch scripts/hpc/llm_tab.sbatch openai/gpt-oss-20b practice \
        --reasoning-effort low --max-output-tokens 8192
    ... all --levels results/levels/dialogpii_gliner_presidio_union_clean

`practice` is the ten transcripts the codebook was drafted from, as originals, to check that
a model gives usable answers. `main` is the other thirty in all four forms, and `all` is both,
one after the other; run these only once the codebook is frozen. Output: results/coding/<part>_<model>/, with every answer in
responses.jsonl and the codes per turn in codings.json. Run it again to continue a run that
stopped: saved answers are reused, unreadable ones are asked again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from anon import DATA_DIR, RESULTS_DIR
from anon.ai_coding import AICoder, parse, requests
from anon.attack.runner import load_saved
from anon.coding import DRAFTING, LEVELS, SCENARIOS, codebook_codes, digest, turns
from anon.data.dialogpii import load_dialogpii

CODEBOOK = DATA_DIR.parent / "docs" / "codebook.md"
GIVE_UP = 20  # refused requests in a row: the server is gone


def load_forms(part: str, levels: Path | None) -> dict[tuple[str, str], str]:
    """{(doc_id, form): text} to code, with the turns of every level checked."""
    originals = {d.doc_id: d.text for d in load_dialogpii("EN", SCENARIOS)}
    ids = [d for d in originals if (d in DRAFTING) == (part == "practice")]
    texts = {(d, "original"): originals[d] for d in ids}
    if part == "practice":
        return texts
    if levels is None:
        raise SystemExit("main needs --levels, the folder that holds L1/, L2/ and L3/")
    for level in LEVELS:
        with (levels / level / "docs.jsonl").open(encoding="utf-8") as f:
            saved = {r["doc_id"]: r["text"] for r in map(json.loads, f)}
        for d in ids:
            if d not in saved:
                raise SystemExit(f"{d} is missing at {level}")
            if [s for s, _ in turns(originals[d])] != [
                    line.split(": ", 1)[0] for line in saved[d].split("\n")]:
                raise SystemExit(f"{d} at {level}: the turns no longer match the original")
            texts[d, level] = saved[d]
    return texts


def fingerprint(text: str) -> str:
    """The same digest as in the manifest of the coding sheets."""
    return digest([(n, who, said) for n, (who, said) in enumerate(turns(text), start=1)])


def changed(original: str, text: str) -> list[int]:
    """The turns whose own words differ from the original."""
    return [n for n, (a, b) in enumerate(zip(turns(original), turns(text), strict=True), start=1)
            if a != b]


def ask_all(coder: AICoder, jobs: list[tuple], saved: Path, codes: list[str], codings: dict,
            parallel: int = 8) -> None:
    """Fill in `codings`, saving every answer as it arrives, in whatever order.

    A request that fails, for whatever reason, leaves its turn at None. After GIVE_UP failures
    in a row the rest is dropped; what is saved stays, and the next run asks only for what is
    missing.
    """
    known = set(coder.cache)
    refused = in_a_row = 0
    # Appending, never replacing: a second job on the same folder cannot throw answers away.
    with saved.open("a", encoding="utf-8", newline="\n") as out, \
            ThreadPoolExecutor(parallel) as pool:
        if saved.stat().st_size:
            out.write("\n")  # the last line may have been cut off
        waiting = {pool.submit(coder.code, job[3]): job for job in jobs}
        try:
            for done in tqdm(as_completed(waiting), total=len(jobs)):
                d, form, n, _ = waiting[done]
                try:
                    record = done.result()
                except Exception as e:
                    refused += 1
                    in_a_row += 1
                    tqdm.write(f"  no answer for {d} {form} turn {n}: {e!r:.150}")
                    if in_a_row >= GIVE_UP:
                        raise SystemExit(f"{in_a_row} requests failed in a row; saved answers are "
                                         "kept, submit the job again") from e
                    continue
                in_a_row = 0
                if record["key"] not in known:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    known.add(record["key"])
                codings[form][d][str(n)] = parse(record["content"], codes)
        finally:
            pool.shutdown(cancel_futures=True)  # nothing more is saved, so ask nothing more
    if refused:
        print(f"{refused} requests failed; submit the job again to retry them")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--part", required=True, choices=("practice", "main", "all"))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--levels", type=Path, default=None)
    parser.add_argument("--prompt", default="v1")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "high"))
    parser.add_argument("--parallel", type=int, default=8, help="requests at the same time")
    args = parser.parse_args(argv)
    if args.part == "all":
        load_forms("main", args.levels)  # a missing level must show now, not after practice
    for part in ("practice", "main") if args.part == "all" else (args.part,):
        run(part, args)


def run(part: str, args: argparse.Namespace) -> None:
    texts = load_forms(part, args.levels)
    codebook = CODEBOOK.read_text(encoding="utf-8")
    codes = codebook_codes(CODEBOOK)
    coder = AICoder(args.model, codebook, codes, args.base_url, args.prompt,
                    args.max_output_tokens, args.reasoning_effort)
    folder = RESULTS_DIR / "coding" / f"{part}_{coder.name}"
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "responses.jsonl"
    if saved.exists():
        coder.cache = {k: r for k, r in load_saved(saved).items()
                       if parse(r["content"], codes) is not None}

    jobs = [(d, form, n, message) for (d, form), text in texts.items()
            for n, message in requests(text).items()]
    codings: dict[str, dict[str, dict[str, list[str] | None]]] = {}
    for d, form, n, _ in jobs:
        codings.setdefault(form, {}).setdefault(d, {})[str(n)] = None
    ask_all(coder, jobs, saved, codes, codings, args.parallel)
    failed = {form: sum(c is None for doc in docs.values() for c in doc.values())
              for form, docs in codings.items()}

    (folder / "codings.json").write_text(json.dumps({
        "model": args.model, "coder": coder.name, "part": part, "codes": codes,
        "levels": args.levels.as_posix() if args.levels else None,
        "instructions_sha1": hashlib.sha1(coder.system_prompt.encode()).hexdigest(),
        "reasoning_effort": args.reasoning_effort, "max_output_tokens": args.max_output_tokens,
        "unreadable": failed, "digests": {f"{d} {form}": fingerprint(text)
                                          for (d, form), text in texts.items()},
        "changed": {f"{d} {form}": changed(texts[d, "original"], text)
                    for (d, form), text in texts.items()},
        "codings": codings}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(f"\n{coder.name}, {part}: {len(jobs)} turns, without a usable answer: {failed}")
    for form, docs in codings.items():
        rows = [found for doc in docs.values() for found in doc.values() if found is not None]
        used = Counter(c for found in rows for c in found)
        print(f"{form:<9} {sum(not r for r in rows)} without a code, "
              f"{sum(map(len, rows)) / max(len(rows), 1):.2f} codes per turn; "
              + ", ".join(f"{c} {used[c]}" for c in codes))
    print(f"outputs in {folder}")


if __name__ == "__main__":
    main()
