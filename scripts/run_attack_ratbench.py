"""RQ2: run the attacker over RAT-Bench transcripts and score it against their profiles.

The second corpus for the attacker. SynthPAI is Reddit comments, where people rarely
name themselves; RAT-Bench is medical consultations, meetings and assistant chats, where
they often do. That is the contrast worth having: on SynthPAI L1 bought almost nothing,
and the open question is whether that was a property of the genre or of the levels.

One level per run, as for SynthPAI:

    uv run python scripts/run_attack_ratbench.py --model Llama-3.1-8B --level original
    uv run python scripts/run_attack_ratbench.py --model Llama-3.1-8B --level L3 \
        --docs results/levels/ratbench_gliner_presidio_union_nogen/L3/docs.jsonl

RAT-Bench records a census-coded attribute set of its own, and each transcript carries
only some of it, so an item is scored on the attributes its own profile holds. Its direct
identifiers (name, SSN, card, phone, address, zip, email) are not attacked: those are
detector targets. See anon.data.ratbench.ATTACK_KEYS.

Every response is saved, so `--replay` re-scores a finished run without a server.
"""

from __future__ import annotations

from anon import RESULTS_DIR
from anon.attack.attacker import RATBENCH_ATTRIBUTES
from anon.attack.runner import Subject, attack_parser, run_attack
from anon.data.ratbench import load_ratbench


def main(argv: list[str] | None = None) -> None:
    parser = attack_parser(prompt="ratbench_v1")
    parser.add_argument("--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        choices=[1, 2, 3], help="RAT-Bench difficulty grades to include")
    args = parser.parse_args(argv)
    grades = sorted(set(args.difficulty))
    people = [Subject(i.item_id, i.text, i.attack_truth(),
                      {"scenario": i.scenario, "difficulty": i.difficulty})
              for i in load_ratbench("english", difficulties=tuple(grades))[: args.limit]]
    run_attack(args, f"ratbench_d{''.join(map(str, grades))}", people, RESULTS_DIR,
               attributes=RATBENCH_ATTRIBUTES,
               settings={"corpus": "ratbench", "difficulties": grades})


if __name__ == "__main__":
    main()
