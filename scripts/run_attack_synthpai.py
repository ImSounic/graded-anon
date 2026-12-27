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

from anon import RESULTS_DIR
from anon.attack.runner import Subject, attack_parser, run_attack
from anon.data.synthpai import load_synthpai_authors


def main(argv: list[str] | None = None) -> None:
    args = attack_parser(prompt="v1").parse_args(argv)
    people = [Subject(a.author, a.text, a.attributes)
              for a in load_synthpai_authors()[: args.limit]]
    run_attack(args, "synthpai", people, RESULTS_DIR)


if __name__ == "__main__":
    main()
