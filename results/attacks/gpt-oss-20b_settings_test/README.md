# Settings test for gpt-oss-20b (27 Dec 2026)

Answers behind the strong-attacker settings in `docs/DECISIONS.md` (2026-12-27). Original SynthPAI
text, prompt v1, at most 8,192 output tokens, cluster jobs 921721 (trial) and 921722 (the rest).
These are not results: accuracy was not used to choose, and the reported run is
`synthpai_original_attack_gpt-oss-20b_v1_low`.

| File | People | Settings (effort, temperature) | Attributes answered | Cut off | Unreadable |
|---|---|---|---|---|---|
| `trial_10_people.jsonl` | 10 | default, 0 | 53% | 3 | 3 |
| `settings_30_people.jsonl.gz` | 30 | low, 0 | 94% | 0 | 0 |
| | 30 | default, 1 | 82% | 0 | 0 |
| | 3 (cut off in the trial) | default, 0 | 33% | 2 | 2 |
| `settings_300_people.jsonl.gz` | 300 | low, 0 | 91% | 0 | 0 |
| | 300 | default, 1 | 84% | 0 | 1 |

In the `settings_*` files, `setting` is effort:temperature and `reasoning` is what the model wrote
before its answer. The requests in them ran 24 at a time, the trial one at a time.
