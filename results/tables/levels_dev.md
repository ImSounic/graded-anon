# Levels L1–L3 on TAB dev (both halves)

L1 and L3 run locally; L2 on the cluster (Qwen/Qwen3.5-9B, vLLM, prompt `generalise_v1`,
L40S), slurm jobs 871957 and 871959 (gold spans) and 871993 and 871994 (LLM spans), 2026-12-04,
with the L2 check of DECISIONS 2026-12-04; replayed on 2026-12-06 with the stricter check of
DECISIONS 2026-12-06, which changed no answer. Spans: `gold` = first annotator;
`llm` = `llm_Qwen3.5-9B_v3_doc_filt` (the replayed spans, with salvaged items).

## Direct entities against TAB coreference (first annotator, 141 per half)

| Spans | dev_tune consistent | dev_calib consistent | Note |
|---|---|---|---|
| gold | 141 | 141 | L1, L2, L3 identical; on dev_tune 2 tokens cover two TAB entities where TAB splits one name |
| llm | 134 | 132 | every other entity has a mention the LLM did not find (partly masked) |

## L2: indirect identifiers generalised versus removed

| Spans | Split | Mentions generalised | Distinct details generalised | Model s/doc |
|---|---|---|---|---|
| gold | dev_tune | 2,355 / 2,539 (92.8%) | 2,027 / 2,145 (94.5%) | 14.3 |
| gold | dev_calib | 2,207 / 2,369 (93.2%) | 1,908 / 2,022 (94.4%) | 13.1 |
| llm | dev_tune | 2,692 / 2,985 (90.2%) | 2,054 / 2,256 (91.0%) | 14.8 |
| llm | dev_calib | 2,524 / 2,865 (88.1%) | 1,989 / 2,195 (90.6%) | 14.2 |

A distinct detail is one generalisation request (same normalised text and type in one
document). The rest are removed as in L3 because the answer failed the check.

Rejected answers with gold spans (distinct detail–answer pairs, replayed):

| Reason | dev_tune | dev_calib |
|---|---|---|
| repeats the detail (often a date returned unchanged) | 35 | 48 |
| shares a capitalised word with another detail of the document ("a town in Germany" where "Germany" is a detail) | 64 | 43 |
| shares a capitalised word with the detail itself ("Viborg, Denmark" -> "a town in Denmark") | 11 | 18 |

Known problems, not caught by the check:
- Answers do not always fit the sentence: "on 15 October 2004" -> "on 2004" (001-83927).
- Answers are not always true: "City Court of Hobro" (Denmark) -> "a court in Sweden". A hand
  check of a sample is planned.
