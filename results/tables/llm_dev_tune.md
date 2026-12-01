# LLM detector on TAB dev_tune (63 documents)

Qwen/Qwen3.5-9B (bf16, vLLM 0.34.0), 400-token sentence-aligned chunks, temperature 0, thinking
off, on hpc-node31 (RTX PRO 6000 Blackwell), 2026-11-28. Slurm jobs: v1 858542, v2 858607,
v3 858706. Every LLM row is a local `--replay` of the saved responses with the final code
(adds WP; `_doc` = document-wide masking, `_filt` = generic-term filter; output cut off at the
length limit keeps its complete items, and a string listed twice in one chunk counts once).

| System | ER_di | ER_qi | Token R | Token P | Token F1 | WP |
|---|---|---|---|---|---|---|
| GLiNER (350 tokens, threshold 0.3) | 0.940 | 0.779 | 0.856 | 0.503 | 0.634 | 0.572 |
| v1, chunk only | 0.879 | 0.851 | 0.862 | 0.661 | 0.748 | 0.696 |
| v1, document-wide | 0.893 | 0.861 | 0.875 | 0.647 | 0.744 | 0.686 |
| v1, document-wide, filtered | 0.893 | 0.860 | 0.875 | 0.701 | 0.778 | 0.735 |
| v2, document-wide | 0.963 | 0.835 | 0.873 | 0.549 | 0.674 | 0.605 |
| v2, document-wide, filtered | 0.963 | 0.835 | 0.872 | 0.656 | 0.749 | 0.695 |
| **v3, document-wide, filtered** | **0.982** | 0.843 | 0.868 | 0.698 | 0.773 | **0.738** |

GLiNER is its `tab_dev_gliner_t0.3` run restricted to the same 63 documents. All five baselines
on both dev halves are in [`baselines_vs_llm_dev.md`](baselines_vs_llm_dev.md).

| Run health (202 chunks) | v1 | v2 | v3 |
|---|---|---|---|
| chunks cut off at the output limit (items salvaged) | 0 | 4 | 0 |
| items listed | 2,900 | 3,851 | 3,090 |
| distinct per chunk | 2,811 | 3,337 | 2,992 |
| dropped by the generic-term filter | 180 | 300 | 192 |
| unmatched (of kept entities) | 0.3% | 3.7% | 1.3% |
| spans added document-wide | 366 | 440 | 396 |
| model seconds per document | 14.7 | 17.9 | 14.9 |

## Missed direct identifiers

DIRECT gold mentions not fully masked, counted over all annotators (758 in total; CODE and
DATETIME are always covered, so all misses are PERSON):

| | v1 chunk only | v3 doc + filter |
|---|---|---|
| not fully masked | 99 | 25 |
| of which the protected person | 95 | 21 |
| never listed in any chunk | 67 | 11 |
| listed in another chunk | 32 | 14 |

- v1 often left out the protected person's own name after being told it ("Mr David Shireby", in
  the opening sentence). v2 and v3 tell it to list that name.
- Chunks are detected independently, so a name listed in one chunk was missed in others;
  document-wide masking fixes these. Some remaining "listed elsewhere" cases are other forms of the
  name ("Mr O’Halloran" when only "Mr Gerard O'Halloran" was listed) or annotation boundaries: the
  gold mention "Mrs Willis's" includes the possessive, and only "Mrs Willis" is masked.
- Mr Richard Cross (001-82601) is still never listed by v3.

## What each change did

- **Document-wide masking:** a string listed in any chunk is masked at every occurrence, ignoring
  whitespace and quote style; case may differ only between a name and its all-capitals title form.
- **Prompt v2** (always list the protected person's name) raised ER_di to 0.963 but made the model
  list "the applicant" as the person (about 300 spans with no gold match) and other generic terms,
  and loop on one name until the output limit in 4 chunks.
- **Generic-term filter:** drops listed roles, institutions and legal references ("the applicant",
  "the Government", "Court", "Convention", "Article 6 § 1", "Rule 59"). Every gold mention these
  overlap is annotated NO_MASK. It adds about 0.05 token precision to v1 and 0.11 to v2.
- **Prompt v3** (list each form of the name once, not role words; never repeat an item): no loops on dev_tune (3 on dev_calib, below),
  ER_di 0.982, and the best WP. ER_qi is 0.017 below v1.

v1's examples ("Mr Cengiz Polat", "no. 40593/04") come from dev_tune document 001-83927; v2's and
v3's are made up and occur nowhere in TAB.

Confidence (`p_first`) on the 3-document v1 smoke run: 0.46–1.00, median 0.965. The type and
DIRECT/QUASI scores are ≥ 0.99 for 84% and 96% of spans and carry little signal.

## v3 on dev_calib (64 documents)

Slurm job 858773, same GPU and settings; WP from a local replay. These documents were not used
for any tuning above.

| Split | ER_di | ER_qi | Token R | Token P | Token F1 | WP |
|---|---|---|---|---|---|---|
| dev_tune (63) | 0.982 | 0.843 | 0.868 | 0.698 | 0.773 | 0.738 |
| dev_calib (64), cut-off chunks lost | 0.959 | 0.855 | 0.883 | 0.693 | 0.776 | 0.727 |
| **dev_calib (64), items salvaged** | **0.985** | 0.855 | 0.885 | 0.693 | 0.777 | 0.728 |

- 3 of 191 chunks hit the 2,048-token output limit, each repeating one item: "Sean Marc
  Taylor-Sabori" 89 times (001-60696), "Mr Jørgen Kristiansen" 81 times and "J" 101 times
  (001-159211). Before the cut the output is well formed, so its complete items are kept.
  The loops listed only 1, 2 and 2 distinct items: the name, "no. 1176/10", "Ms A" and "J".
- DIRECT gold mentions not fully masked: 30 of 692 when those chunks were lost, 15 with the
  items salvaged. Of the 15, 9 are application number 47114/99 (001-60696), which the looping
  chunk never reached.

## Do the scores rank spans?

A span counts as correct when it overlaps a gold DIRECT or QUASI mention of any annotator. Some
"wrong" spans may be identifiers the annotators left out, so these numbers are a lower bound.

| v3 doc + filter | spans | correct | AUROC `p_first` | AUROC `p_mean` | AUROC `p_min` |
|---|---|---|---|---|---|
| dev_tune, all spans | 3,697 | 82.9% | 0.602 | 0.653 | 0.606 |
| dev_tune, document-wide spans | 396 | 67.7% | 0.540 | 0.552 | 0.544 |
| dev_calib, all spans | 3,605 | 82.6% | 0.639 | – | – |
| dev_calib, document-wide spans | 390 | 59.0% | 0.694 | – | – |

Dropping repeated items removed 241 duplicate spans on dev_tune (`p_first` AUROC 0.594 with
them). On dev_calib, spans with `p_first` ≥ 0.99 (31% of spans) are
91.5% correct, against 78.8% below that. The ranking is weak, which matters for routing spans
to review in RQ1.

## Does agreement with other detectors rank spans better?

`scripts/span_agreement.py`: for each v3 span, whether GLiNER, spaCy RoBERTa, spaCy lg and
Presidio default (their runs on the same documents) mark an overlapping span. Same notion of
correct as above. The logistic combination (logit `p_first`, document-wide flag, four agreement
flags) is fitted on dev_tune and evaluated on dev_calib.

| AUROC | dev_tune | dev_calib (held out) |
|---|---|---|
| `p_first` alone | 0.602 | 0.639 |
| agrees with GLiNER / spaCy RoBERTa / spaCy lg | 0.571 / 0.533 / 0.544 | 0.565 / 0.568 / 0.609 |
| agrees with Presidio default | 0.738 | 0.730 |
| number of baselines that agree (0–4) | 0.752 | 0.758 |
| number of baselines, ties broken by `p_first` | 0.778 | 0.786 |
| logistic combination | 0.806 (fitted) | **0.791** |

| dev_calib, baselines agreeing | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| share of spans | 1.9% | 4.0% | 9.5% | 29.0% | 55.7% |
| correct | 43.3% | 41.3% | 67.1% | 73.3% | 94.4% |

- Agreement ranks spans much better than the model's own probability, and the gain holds on the
  held-out half. Presidio carries most of it (logistic weight +2.10 against +0.96 for GLiNER and
  +0.16 for logit `p_first`): Presidio marks names, dates and places in standard forms, which
  annotators mark consistently, so this partly measures how annotatable a span is, not only
  whether it is risky.
- Using it costs no model calls: the baselines take 0.04–1.4 s per document.
- Missed identifiers are a separate problem from ranking listed spans. On dev_calib only one
  DIRECT gold mention (offsets unique over annotators) is touched by no LLM span (47114/99), but
  558 QUASI mentions are. Each NER baseline finds about half of those (GLiNER 297, spaCy lg 304)
  at the cost of 1,466–2,326 extra candidate spans; Presidio finds 181 with 347 extra.
