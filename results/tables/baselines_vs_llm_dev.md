# Baselines and the LLM detector on TAB dev (same documents)

Official TAB `evaluation.py`; WP uses bert-base-uncased. Baselines run 2026-11-29 on the laptop
with `scripts/run_baseline_tab.py <detector> --split dev_tune|dev_calib` and the settings of
[`baselines_tab_test.md`](baselines_tab_test.md). The LLM rows are the v3 runs in
[`llm_dev_tune.md`](llm_dev_tune.md) (cluster, RTX PRO 6000 Blackwell).

## dev_tune (63 documents; LLM prompts and settings were tuned here)

| System | ER_di | ER_qi | Token R | Token P | Token F1 | WP | s/doc |
|---|---|---|---|---|---|---|---|
| Presidio default | 0.467 | 0.704 | 0.719 | 0.763 | 0.740 | 0.789 | 0.09 |
| Presidio + ORG | 0.467 | 0.740 | 0.787 | 0.514 | 0.622 | 0.583 | 0.09 |
| spaCy RoBERTa NER, mask all | 0.970 | 0.813 | 0.878 | 0.432 | 0.579 | 0.497 | 1.44 |
| spaCy lg NER, mask all | 0.721 | 0.843 | 0.883 | 0.439 | 0.586 | 0.508 | 0.04 |
| GLiNER PII, threshold 0.3 | 0.940 | 0.779 | 0.856 | 0.503 | 0.634 | 0.572 | 0.22 |
| **Qwen3.5-9B v3, document-wide, filtered** | **0.982** | 0.843 | 0.868 | 0.698 | **0.773** | 0.738 | 14.9 |

## dev_calib (64 documents; not used for any tuning)

| System | ER_di | ER_qi | Token R | Token P | Token F1 | WP | s/doc |
|---|---|---|---|---|---|---|---|
| Presidio default | 0.438 | 0.741 | 0.745 | 0.744 | 0.744 | 0.773 | 0.07 |
| Presidio + ORG | 0.453 | 0.794 | 0.829 | 0.531 | 0.647 | 0.602 | 0.07 |
| spaCy RoBERTa NER, mask all | 0.969 | 0.815 | 0.877 | 0.422 | 0.570 | 0.486 | 1.38 |
| spaCy lg NER, mask all | 0.736 | 0.879 | 0.906 | 0.443 | 0.595 | 0.515 | 0.04 |
| GLiNER PII, threshold 0.3 | 0.949 | 0.836 | 0.889 | 0.509 | 0.647 | 0.579 | 0.20 |
| **Qwen3.5-9B v3, document-wide, filtered** | **0.985** | 0.855 | 0.885 | 0.693 | **0.777** | 0.728 | 14.9 |

Reading:
- The LLM has the highest ER_di and token F1 on both halves. Against spaCy RoBERTa, the only
  baseline with similar direct-identifier recall, its token precision is 0.26–0.27 higher.
- Presidio default keeps the highest precision and WP but misses more than half of the direct
  identifiers, so it is not a usable anonymiser on its own.
- ER_qi is close between systems: the LLM ties spaCy lg on dev_tune (0.843) and is 0.024 below
  it on dev_calib (0.879).
- The two halves give the same ranking. Most columns agree within 0.03; ER_qi differs by up to
  0.06 (Presidio + ORG, GLiNER), so dev_calib has somewhat easier quasi-identifiers. The LLM
  moves no more than the baselines, so tuning on dev_tune did not visibly overfit.
- Seconds per document are not comparable across rows: baselines ran on the laptop (CPU or
  an 8 GB GPU), the LLM on a cluster GPU, and the LLM is still roughly 10–400× slower.
