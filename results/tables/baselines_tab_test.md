# Baselines on TAB test (127 documents)

Run 2026-11-26 on the laptop. Official TAB `evaluation.py`; WP uses bert-base-uncased.
Paper numbers: Pilán et al. (2022), Table 7 (test set). Versions: Presidio analyzer 2.2.362,
spaCy 3.8.18 (en_core_web_lg / en_core_web_trf 3.8.0), GLiNER 0.2.30 with `urchade/gliner_multi_pii-v1`.

| System | ER_di ours / paper | ER_qi ours / paper | Token R | Token P ours / paper | Token F1 | WP ours / paper | s/doc |
|---|---|---|---|---|---|---|---|
| Presidio default | 0.486 / 0.460 | 0.764 / 0.758 | 0.756 | 0.752 / 0.761 | 0.754 | 0.780 / 0.790 | 0.07 |
| Presidio + ORG | 0.489 / 0.463 | 0.812 / 0.802 | 0.836 | 0.516 / 0.542 | 0.638 | 0.587 / 0.609 | 0.07 |
| spaCy RoBERTa NER, mask all (paper's "Neural NER") | 0.968 / 0.940 | 0.868 / 0.874 | 0.905 | 0.429 / 0.441 | 0.582 | 0.493 / 0.515 | 1.40 |
| spaCy lg NER, mask all | 0.744 | 0.874 | 0.899 | 0.436 | 0.587 | 0.506 | 0.03 |
| GLiNER PII, threshold 0.4 (picked on dev) | 0.857 | 0.780 | 0.858 | 0.518 | 0.646 | 0.585 | 0.20 |
| GLiNER PII, threshold 0.5 (default) | 0.781 | 0.752 | 0.834 | 0.534 | 0.651 | 0.599 | 0.20 |

All reproduced rows are within 0.03 of the paper, consistent with newer library versions.

Notes
- spaCy NER masks all 18 OntoNotes labels; CARDINAL only when it has at least four digits (as in the paper).
- GLiNER uses 16 prompt labels covering TAB's 8 entity types (`src/anon/detectors/gliner_detector.py`), run over sentence-aligned chunks of at most 250 words.
- GLiNER threshold sweep on dev (no WP): token F1 0.642 / 0.651 / 0.648 / 0.646 / 0.642 at 0.3 / 0.4 / 0.5 / 0.6 / 0.7; ER_di falls from 0.958 to 0.579 over the same range.
- The paper's R_di+qi column is not shown: our token recall is about 0.05 above it for both Presidio rows, so it is probably defined differently from the scorer's `token_recall`. To check before the paper uses it.

Reading: no baseline gets both. The high-recall NER rows mask so much harmless text that token precision falls to about 0.43; Presidio keeps precision but misses half the direct identifiers. This is the trade-off calibrated review (RQ1) targets.
