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
| GLiNER PII, threshold 0.3, 350-token chunks (picked on dev) | 0.901 | 0.790 | 0.867 | 0.509 | 0.642 | 0.576 | 0.26 |
| **Qwen3.5-9B v3, document-wide, filtered** (LLM detector, frozen 2026-12-09) | **0.997** | 0.847 | 0.884 | 0.690 | **0.775** | 0.728 | 26.2 |

The LLM row was run once on 2026-12-09 on the cluster (job 883658, one NVIDIA L40; vLLM) with the settings frozen in DECISIONS 2026-12-09; WP comes from a local replay of the saved responses. Its s/doc is the model time on the L40; the dev runs used an RTX PRO 6000 Blackwell (14.9 s/doc), so the two timings are not comparable. The Presidio default run was repeated on 2026-12-10 only to save its spans for routing; its masks are identical to the 26 Nov run.

All reproduced rows are within 0.03 of the paper, consistent with newer library versions.

Notes
- spaCy NER masks all 18 OntoNotes labels; CARDINAL only when it has at least four digits (as in the paper).
- GLiNER uses 16 prompt labels covering TAB's 8 entity types (`src/anon/detectors/gliner_detector.py`), run over sentence-aligned chunks of at most 350 GLiNER tokens (words and punctuation marks, counted with GLiNER's own splitting rule), so nothing is truncated at its 384-token limit.
- Chunk size and threshold were chosen on dev by token F1, ties broken by ER_di. Dev sweep (ER_di / token F1):

  | chunk \ threshold | 0.3 | 0.4 | 0.5 | 0.6 |
  |---|---|---|---|---|
  | 60 tokens | 0.917 / 0.549 | 0.856 / 0.566 | 0.795 / 0.579 | 0.725 / 0.589 |
  | 120 tokens | 0.984 / 0.600 | 0.981 / 0.606 | 0.971 / 0.614 | 0.955 / 0.624 |
  | 200 tokens | 0.978 / 0.615 | 0.967 / 0.624 | 0.927 / 0.633 | 0.844 / 0.638 |
  | 350 tokens | 0.945 / 0.641 | 0.879 / 0.640 | 0.747 / 0.641 | 0.661 / 0.641 |

  Shorter chunks find more direct identifiers but mask more harmless text, so chunk size is a recall/precision knob, not a free improvement.
- An earlier GLiNER run counted whitespace words instead of GLiNER tokens, so some chunks went over 384 tokens and were cut off; those numbers were discarded.
- The paper's R_di+qi column is not shown: our token recall is about 0.05 above it for both Presidio rows, so it is probably defined differently from the scorer's `token_recall`. To check before the paper uses it.

Reading: no baseline gets both. The high-recall NER rows mask so much harmless text that token precision falls to about 0.43; Presidio keeps precision but misses half the direct identifiers. This is the trade-off calibrated review (RQ1) targets.
