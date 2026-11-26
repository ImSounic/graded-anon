# M0: Presidio baseline on TAB test (127 documents)

Run 2026-11-26 on the laptop (CPU for Presidio, GPU for the BERT weighting), Presidio analyzer 2.2.362, spaCy 3.8.18 with en_core_web_lg 3.8.0, official TAB `evaluation.py`. Paper numbers: Pilán et al. (2022).

| System | ER_di ours / paper | ER_qi ours / paper | Token P ours / paper | WP ours / paper | s/doc |
|---|---|---|---|---|---|
| Presidio default | 0.486 / 0.460 | 0.764 / 0.758 | 0.752 / 0.761 | 0.780 / 0.790 | 0.07 |
| Presidio + ORG | 0.489 / 0.463 | 0.812 / 0.802 | 0.516 / 0.542 | 0.587 / 0.609 | 0.07 |

All differences are 0.03 or less, which is consistent with newer Presidio and spaCy versions than the paper used. Baseline reproduced.
