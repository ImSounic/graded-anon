# Graded Anonymisation of Research Text with Local Language Models

**Authors:** Sounic Akkaraju, Anusha Alagawadi, Gopi Kiran Vadlapudi · Supervisor: Minsi Li · Advanced Project in NLP, University of Twente · Proposal, November 2026

## Abstract

Researchers who share interview transcripts must remove identifying information, cannot send such data to commercial AI services, and still spend much time checking automatic output. We build a fully local pipeline that masks identifiers it is confident about and sends only uncertain cases to a human, with a statistical bound on how many identifiers are missed. We measure how much review this saves compared with rule-based, NER and LLM detectors alone. We then offer three anonymisation levels and measure privacy against two offline attackers, and usefulness as whether researchers still assign the same thematic codes to the anonymised transcripts.

## 1. Introduction

*Direct identifiers* (a name, an email address) identify a person on their own; *indirect identifiers* (age, occupation, town) do so only in combination. Rule-based and NER tools miss context-dependent identifiers; large language models (LLMs) handle context better, but sending participant data to external providers conflicts with the GDPR, so only small open-weight LLMs on local hardware are an option. No tool is perfect, so a human still checks the output; the open question is how much checking is needed, and with what guarantee.

**Main question:** How well can locally run models support researchers in anonymising textual research data?

- **RQ1 (calibrated review):** Can a local detection pipeline send only its uncertain decisions to a human reviewer while guaranteeing, at a chosen level, the expected share of identifiers that are missed, and how much review does this save compared with rule-based/NER tools, local LLMs and a hybrid used alone?
- **RQ2 (anonymisation levels):** Do three levels (L1: replace direct identifiers with consistent tokens; L2: additionally generalise risky indirect identifiers; L3: additionally remove all indirect identifiers) give a clear trade-off between privacy and usefulness for qualitative analysis, and does that trade-off hold for a weaker and a stronger attacker?

**What we will make (technology):** a local pipeline that detects identifiers, routes uncertain ones to a reviewer, applies a chosen level with consistent pseudonyms and writes a decision log, with a small demo. **What we will find out (research):** an evaluation answering RQ1 and RQ2. We use only public or synthetic data and English text; Dutch is an optional extension.

## 2. Related work

**Benchmarks and tools.** The Text Anonymization Benchmark (TAB; Pilán et al., 2022) provides court cases in which annotators marked each entity as a direct identifier, an indirect identifier or neither, with metrics for missed identifiers and over-masking. RAT-Bench (Krčo et al., 2026) already compares NER tools (Presidio, GLiNER) with LLM anonymisers, including local Llama models, by LLM re-identification risk: LLMs trade off privacy and utility better at higher cost, but indirect identifiers remain largely unprotected by every tool. Papadopoulou et al. (2022) mask spans until an estimated risk falls below a threshold, which inspires our levels. LLMs infer personal attributes from text (Staab et al., 2024) and can act as anonymisers (Staab et al., 2025); Li et al. (2026) show that re-identification scores depend on which attacker model is used. **Guarantees and usefulness.** Conformal risk control (Angelopoulos et al., 2024) bounds the expected value of a loss, such as the share of missed items, from a calibration set. Huang et al. (2026) apply conformal methods to audit re-identification risk after release, not to decide what to mask or what a human should check. For interview data, Adeseye et al. (2026) anonymise transcripts with local Llama and Phi models and judge usefulness by whether sentiment is preserved.

**Gap.** No existing tool tells a researcher which parts of the output still need checking while bounding how much is missed, and no study measures usefulness the way qualitative researchers do: whether the same themes are coded after anonymisation.

## 3. Method

**Data.** All public or synthetic. *TAB* (1,268 court cases; development set split for tuning and calibration, test set run once). *DialogPII* (Roller et al., 2026): synthetic interviews and dialogues with labelled identifiers, for detection and thematic coding. *RAT-Bench* (English) and *SynthPAI* (Yukhymenko et al., 2024): synthetic profiles with known attributes, for the attacks.

**Detectors (RQ1).** Presidio with added pattern rules, spaCy NER, GLiNER (Zaratiana et al., 2024); two open-weight instruction LLMs (Qwen3.5-9B, Gemma 4 12B), run quantised on one GPU and returning exact spans and types as constrained JSON; and a hybrid in which rules and NER propose spans and the LLM classifies each as direct, indirect or not an identifier.

**Calibrated routing (RQ1).** Each candidate span gets a confidence score (LLM token probability, agreement between detectors). Confident spans are masked or kept automatically; the rest go to a reviewer. Using conformal risk control on the calibration split, we set the thresholds so that the expected share of missed gold identifiers stays below a chosen level α. We first check whether the LLM confidences are calibrated. On the test set we report, for each α, the review load (spans routed, converted to minutes by timing ourselves on a sample) and whether the bound holds. The bound covers annotated identifiers, not re-identification itself.

**Levels and evaluation (RQ2).** L1–L3 are applied to the routed output; generalisation (L2) uses the LLM to replace a detail with a truthful, vaguer description ("Enschede" → "a Dutch city"). *Privacy*: accuracy of two offline attackers from other model families, a weaker one (Llama-3.1-8B) and a stronger one (gpt-oss-20b), at inferring the known profile attributes, plus RAT-Bench's re-identification rate; we report whether the ordering of levels is the same for both attackers. *Usefulness*: about 30 DialogPII interview transcripts are coded with a shared codebook. For each transcript, one team member codes the original and another codes an anonymised version, so nobody codes the same transcript twice. Agreement with the original's codes (Cohen's κ) is compared with our agreement when both code originals (the ceiling). Over-masking is TAB's weighted precision; all results get 95% bootstrap confidence intervals.

## 4. Planning

Budget: 140 hours per student, including report and presentation. Weeks assume a 23 November start and a Christmas break.

| Week | Activity | Milestone |
|---|---|---|
| 1 (23 Nov) | Set up repository, models and data; reproduce the Presidio result on TAB | Baseline reproduced |
| 2 (30 Nov) | Run detectors on the TAB development set; extract confidence scores | |
| 3 (7 Dec) | Hybrid; calibration check; conformal routing on the calibration split; draft codebook | |
| 4 (14 Dec) | Freeze configurations; run TAB test, DialogPII, RAT-Bench | **RQ1 results** |
| 5 (4 Jan) | Implement L1–L3 and the decision log; anonymise the coding transcripts | |
| 6 (11 Jan) | Run both attackers; thematic coding; demo | **RQ2 results** |
| 7–8 (18 Jan) | Write report, draft to supervisor; revise; presentation | **Final report and talk** |

Roles: baselines, calibration and statistics; LLM pipeline, levels and log; attackers and coding (all three code). If behind, we drop RAT-Bench, then the weaker attacker, then the demo interface, before any core result.

## References

- Adeseye, A., et al. (2026). Local language models for context-aware adaptive anonymization of sensitive text. arXiv:2601.14683.
- Angelopoulos, A. N., et al. (2024). Conformal risk control. *ICLR 2024*.
- Huang, S., et al. (2026). Conformal privacy auditing: Calibrated re-identification attacks with statistical guarantees. arXiv:2609.21340.
- Krčo, N., et al. (2026). RAT-Bench: A comprehensive benchmark for text anonymization. arXiv:2602.12806.
- Li, Z., Wen, J., & Li, T. (2026). LLM anonymization against agentic re-identification. arXiv:2605.30848.
- Papadopoulou, A., et al. (2022). Neural text sanitization with explicit measures of privacy risk. *AACL-IJCNLP 2022*.
- Pilán, I., et al. (2022). The Text Anonymization Benchmark (TAB). *Computational Linguistics*, 48(4).
- Roller, R., et al. (2026). DialogPII: A multilingual dataset of synthetic dialog transcripts to detect personal information. arXiv:2606.30312.
- Staab, R., et al. (2024). Beyond memorization: Violating privacy via inference with large language models. *ICLR 2024*.
- Staab, R., et al. (2025). Large language models are advanced anonymizers. *ICLR 2025*.
- Yukhymenko, H., et al. (2024). A synthetic dataset for personal attribute inference. *NeurIPS 2024 Datasets and Benchmarks*.
- Zaratiana, U., et al. (2024). GLiNER: Generalist model for named entity recognition using bidirectional transformer. *NAACL 2024*.
