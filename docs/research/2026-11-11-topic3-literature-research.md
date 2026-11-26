# Privacy-Preserving AI Tools for Research Data Anonymisation: research and plan

Prepared 2026-11-11 by the `auditor` subagent (web research) for Topic 3, AP in NLP, University of Twente. Supervisor: Minsi Li.

**How to read this.** Each reference in the final list is tagged `[opened]` (the primary page or PDF was read) or `[snippet]` (only a search-result summary was seen; check before citing numbers). `[recent]` marks 2024–2026 sources. Lines starting "Judgement:" are opinion, not sourced fact. TAB numbers come from the arXiv PDF (2202.00443); the journal version may differ slightly.

**Bottom line.** The well-supported gap is not "detect names with an LLM". It is quasi-identifiers, graded anonymisation levels, and documented decisions, in Dutch, on interview-style text, with a small local model. Published evidence says a zero-shot local 8B model is not clearly better than good NER on explicit identifiers, and that no current tool reduces indirect-identifier risk much. That makes a three-way comparison (NER vs local LLM vs hybrid) a real question, not a foregone conclusion.

## 1. Concepts & legal frame

- **Personal data** (GDPR Art. 4(1)) is information relating to an identified or identifiable person, directly or indirectly (GDPR Art. 4).
- **Direct identifiers** identify alone (name, BSN, e-mail). **Quasi-identifiers** identify in combination with background knowledge (age, job, place, dates). TAB's working definition: quasi-identifiers must be plausibly "publicly available knowledge" and jointly sufficient to re-identify (Pilán et al. 2022, §4.2).
- **Anonymous** (Recital 26): judged against "all the means reasonably likely to be used", considering cost, time and technology. Anonymous data falls outside the GDPR.
- **Pseudonymisation** (Art. 4(5)): data cannot be attributed to a person without separately kept additional information. It remains personal data. Keeping the original or a key file means the data is pseudonymised, not anonymous (EUR guidance; UT GDPR FAQ).
- **Art. 89**: research needs safeguards and data minimisation; pseudonymise where the purpose allows, and use non-identifying processing where possible. Member States may limit rights under Arts. 15, 16, 18 and 21 for research.
- **WP29 Opinion 05/2014 (WP216)** is the standard reference for the singling-out, linkability and inference criteria. The document's existence was confirmed, but not those sections.
- **Recent developments** [recent]: EDPB Guidelines 01/2025 on pseudonymisation went to consultation in January 2025. After CJEU *EDPS v SRB* (C-413/23 P, 4 Sep 2025), which takes a contextual view of identifiability, the EDPB is reassessing them. Final status is unverified.
- **Dutch and UT guidance**:
  - UT Data Stewards, "Research Data Pseudonymisation and Anonymisation: A Practical Guide" (Zenodo, v1.0, Oct 2025, CC BY 4.0) [recent]. It covers textual data and shows how techniques affect usability. The landing pages name no text tools or LLMs.
  - DANS guidebook on making qualitative data reusable (2023), with a decision tree.
  - LCRDM guide on pseudonymisation and key files (2019).
  - EUR "Methods for anonymising qualitative data": prefer pseudonyms or generic descriptors over blanking, coarsen indirect identifiers, keep an anonymisation log.
  - UK Data Service: the same rules, plus "keep processing local" and "always review automated output".

Judgement: for the report, call the system's output "de-identified / risk-reduced". Whether it is legally anonymous is a contextual determination that no tool can certify.

## 2. Text de-identification state of the art

**TAB (Pilán et al. 2022, Computational Linguistics 48(4))** is the key benchmark.
- 1,268 English ECHR cases, split 1,014 / 127 / 127; dev and test average about 4.3 annotators per document.
- 155,006 mentions in 8 categories: PERSON, CODE, LOC, ORG, DEM, DATETIME, QUANTITY, MISC.
- Each mention is DIRECT (4.4%), QUASI (63.4%) or NO_MASK, with confidential attributes and co-reference links.
- MIT licence; corpus and `evaluation.py` are on GitHub.
- Subjectivity is measured: annotators masked 67.9% of entities on average (SD 8.3%); exact-span agreement on identifier type is κ 0.46 and α 0.68.
- Metrics:
  - `ER_di` and `ER_qi`: entity-level recall on direct and quasi identifiers. An entity counts only if all its mentions are masked; micro-averaged over annotators.
  - `WP_di+qi`: token precision weighted by BERT information content, as the utility proxy.

| System (TAB test) | ER_di | ER_qi | Token P | WP |
|---|---|---|---|---|
| RoBERTa NER (OntoNotes), mask all entities | 0.940 | 0.874 | 0.441 | 0.515 |
| Presidio default | 0.460 | 0.758 | 0.761 | 0.790 |
| Presidio + ORG | 0.463 | 0.802 | 0.542 | 0.609 |
| Longformer fine-tuned on TAB | 1.000 | 0.916 | 0.836 | 0.850 |

- Presidio missed court case numbers, which are direct identifiers.
- Generic NER over-masks: more than half its masks were unnecessary.
- The hardest categories are MISC, DEM and ORG, which are not classic named entities.

**Tools**

| Tool | What it is | Notes |
|---|---|---|
| Microsoft Presidio | Regex/checksum recognisers plus NER (spaCy default), custom recognisers | English out of the box; other languages need configured models and recognisers. No official Dutch recogniser pack found. |
| Philter (Norgeot et al. 2020) | Rule and statistical clinical filter | Self-reported recall 99.92% on i2b2 2014; a later third-party study reports 0.918 [snippet]. |
| scrubadub, UniNER, GLiNER, Textwash, Azure | Evaluated in RAT-Bench (section 3) | — |
| GLiNER (Zaratiana et al., NAACL 2024) [recent] | Zero-shot span NER with a small encoder | GLiNER2-PII (2026 preprint): 0.3B parameters, 42 PII types, multilingual [recent]. |
| OpenAI Privacy Filter (Apr 2026) [recent] | Open-weight token classifier, Apache 2.0 | About 1.5B parameters and 8 span categories per secondary coverage [snippet]. |
| i2b2/UTHealth 2014 | Clinical de-id shared task | 10 teams; best entity-level micro F about 0.964 [snippet]. |

**Dutch**
- **DEDUCE** (Menger et al. 2018): rule-based, Dutch clinical text, GPL-3.0. Original validation: P 0.814 / R 0.916 / F1 0.862 on UMC Utrecht notes [snippet]. v3.0.0 detects names, locations, institutions, dates, ages, BSN, IDs, phone, e-mail and URLs. The author says it reduces risk and does not produce anonymous data.
- **Trienes et al. 2020** (originally a UT MSc thesis, with Nedap): 1,260 Dutch records. DEDUCE "fails to generalize"; BiLSTM-CRF was strong across domains. Code is in `nedap/deidentify`; whether the data is public is unverified.
- **Textwash**: English and Dutch models, 13 categories including OCCUPATION and OTHER_IDENTIFYING_ATTRIBUTE, local, GPL-3.0. Development has moved to a "Pro" product.
- **Dutch NER** on CoNLL-2002: RobBERT v2 89.1 F1, BERTje 88.3, an XLM-R fine-tune 90.6 [snippet]. spaCy `nl_core_news_*` was not checked.
- **Miranda et al. 2026** (ClinicalNLP@LREC) [recent]: DP vs NER vs LLMs on 102 private Dutch ICU notes. DP alone substantially reduces utility; LLM redaction before DP gave the best trade-off. Per-model details are from a secondary review.

## 3. LLM-based anonymisation

**Threat.** Staab et al. (ICLR 2024) showed LLMs infer personal attributes from Reddit text at up to 85% top-1 and 95% top-3, at about 100× lower cost than humans. Anonymisers of the time were ineffective against this.

**Adversarial anonymisation** (Staab et al., ICLR 2025) [recent]. An adversary LLM infers attributes and an anonymiser LLM rewrites, for up to 5 rounds.
- Azure's PII tool reduced adversary accuracy from 86.7% to 66.3%; GPT-4 feedback-guided anonymisation reached 41.6%.
- Llama-3.1-70B closely matched GPT-4, and all local models tested beat Azure.
- A fine-tuned 4-bit Llama-3.1-8B approached the 70B model.
- Limit: no guarantee against a stronger adversary.

**How LLMs compare with NER (all [recent])**
- **RAT-Bench** (Krčo et al. 2026, preprint; data at HF `imperial-cpg/rat-bench`) measures re-identification success after anonymisation, lower being better:

| Tool | Explicit, easy | Explicit, hard | Implicit |
|---|---|---|---|
| No anonymisation | 100 | 98 | 32 |
| Azure | 22 | 33 | 21 |
| Presidio | 41 | 77 | 30 |
| Textwash | 39 | 55 | 32 |
| GLiNER | 67 | 71 | 28 |
| GPT-4.1 (PII-Purifier prompt) | 26 | 58 | 19 |
| Llama-3.1-8B (PII-Purifier prompt) | 37 | 72 | 21 |
| Llama-3.1-8B (Rescriber prompt) | 36 | 63 | 25 |

  - Implicit-identifier risk barely moves for any tool.
  - Presidio collapses outside English: 88% (Spanish) and 86% (Chinese) vs 48% (English) on easy identifiers.
- **Indirect identifiers** (Baroud et al. 2025, preprint): nine categories on 100 MIMIC-III summaries. Fine-tuned BERT reached micro F1 0.85 (macro 0.55). Zero-shot local LLMs: Qwen2.5-14B 0.51, Mistral-7B 0.25, Llama-3.1-8B 0.13. LLMs broke output format and hallucinated.
- **Span recall is not protection** (Oh et al., ACL 2026, SPIA): TAB Longformer has ER_di 0.997 but subject-level protection (CPR) of only 0.330 on TAB.
- **Local LLMs, clinical**: LLM-Anonymizer with Llama-3 70B removed 98.05% of PII characters on 100 German letters (preprint figure [snippet]; final version in NEJM AI 2025). A fine-tuned GLiNER beat zero-shot Llama-3.3-70B, 0.980 vs 0.778 F1 (LOGICAL, 2025 [snippet]).
- **Evaluation critique**: Aghakasiri et al. (EMNLP 2025) find LLM de-id studies use inconsistent metrics and that span metrics miss LLMs silently altering content.
- **Rewriting with local models**: Pilán et al. 2024 (preprint) use Mistral-7B on TAB to generalise spans truthfully, then attack each candidate. Utility beats suppression at under 1 percentage point extra re-identification risk. RUPTA (Yang et al., ACL 2025) optimises privacy and utility jointly and distils to small models.
- **Interview transcripts**:
  - Li 2026 (preprint): a web-search agent linked 6 of 24 sampled scientist interviews in Anthropic's public Interviewer dataset to specific publications.
  - AURA (Li et al. 2026, preprint): mask-then-reconstruct on those transcripts; reports the lowest agentic re-identification among non-DP methods. Specific counts are [snippet].
  - SFAA (Adeseye et al., ICAI'25): local Phi and LLaMA on 82 + 93 interviews, choosing among substitution, rewriting, generalisation and suppression by risk level. Phi found over 91% of sensitive items. Evaluation is weak: no public gold standard.
  - Rescriber (CHI 2025): Llama3-8B rated about on par with GPT-4o for user-led minimisation [snippet].

Judgement, synthesising the above:
1. For explicit PII in standard formats, small fine-tuned encoders match or beat zero-shot LLMs and are far cheaper.
2. LLMs help most on non-standard and contextual identifiers and on rewriting.
3. A zero-shot 8B local model is roughly at good-NER level, not above it.
4. Indirect identifiers remain unsolved for every tool.

## 4. Re-identification risk & anonymisation levels for text

- **Privacy models adapted to text** (reviewed in Lison et al., ACL 2021): k-safety and k-confusability (k-anonymity analogues), t-plausibility (generalise so at least t documents map to the output), and C-sanitise (mutual-information bound from web co-occurrence). The position paper argues for explicit disclosure-risk measures beyond sequence labelling.
- **Explicit risk in the pipeline**:
  - Papadopoulou et al. (AACL 2022): recogniser, then risk estimate per span or combination, then an optimiser that masks until risk is under a threshold. The threshold is a natural "level" control.
  - Their 2023 preprint compares five risk indicators on TAB: LM probability, span classification, sequence labelling, perturbation, web search.
- **Risk is not recall**: Manzanares-Salor et al. (DMKD 2024) [recent] evaluate anonymised text with a re-identification classifier and find substantial residual risk for most methods.
- **A number a human can read**: BRANCH (Zheng et al., NeurIPS 2025) [recent, snippet] has an LLM factorise disclosed attributes into a Bayesian network and estimate k, the number of people matching. It is correct about 73% of the time, and variance signals unreliability.
- **Inference beyond spans**: Xin et al. 2025 show sanitised text still leaks through linkage with auxiliary information.
- **Differential privacy for text**:
  - Word-level mechanisms have weak guarantees and poor output quality (Mattern et al. 2022).
  - Document-level rewriting exists: DP-BART (2023) and DP-Prompt (2023).
  - Empirically, the DP-style TEM mechanism left 88% re-identification on RAT-Bench explicit identifiers, and DP alone "substantially reduces utility" on Dutch notes (Miranda et al. 2026).
- Judgement: DP is a poor fit for qualitative research. It randomises wording, so quotes are no longer truthful. Its guarantee is about output distributions, not "this participant is unidentifiable". Useful epsilons are large. Mention it and exclude it.
- **Explaining or grading risk to a human**: this is thin.
  - UK Data Service says levels depend on risk and impact [snippet].
  - The UT guide shows usability effects of techniques.
  - SFAA picks a strategy by risk level.
  - BRANCH gives k; Staab's adversary gives reasoning text.
  - No evaluated tool was found that offers a researcher several anonymisation levels with per-identifier rationale and combination-level risk.

## 5. Qualitative-research tools

| Tool | Automation | Gap |
|---|---|---|
| UK Data Service text anonymisation helper | Word macro; highlights capitalised words and numbers | No detection logic, replacement or log. |
| QualiAnon (Qualiservice Bremen; open source; manual v1.3, 2023) | Semi-automatic; user marks text, category lists drive consistent replacement | Detection is manual. FORS 2026 notes "tool still under development". |
| Textwash | Automatic ML tagger, English and Dutch, local | Fixed categories; no risk or levels; 47% residual explicit re-identification in RAT-Bench. |
| FAMTAFOS (NWO-funded, Tilburg/UCL) | Semi-automatic desktop app, English and Dutch; "validated with motivated intruder test" per FORS | No repository or paper found; unverified beyond FORS and EUR mentions. |
| Presidio | Automatic | Predefined identifier list; needs programming. |
| ATLAS.ti, NVivo, MAXQDA | Manual, per FORS 2026 [recent] | MAXQDA's "Anonymize Projects" only strips segments the user has already coded (2022 help page). MAXQDA 27 "local AI" appeared only in a search title; unverified. |
| ARX, Amnesia, sdcMicro | k-anonymity, l-diversity, t-closeness with risk and utility views | Tabular only. ARX is the model for "compare options and see risk" that text tools lack. |

Gaps these leave (judgement):
1. No support for quasi-identifier combinations.
2. No graded levels or side-by-side comparison.
3. Decision logs are manual.
4. Almost no Dutch evaluation.
5. No published accuracy on interview-style text for most tools.

## 6. Running LLMs privately

- **Runtimes**:
  - Ollama: simplest; defaults to 4-bit GGUF.
  - llama.cpp: JSON-schema and GBNF-constrained output.
  - vLLM: GPU server, OpenAI-compatible, structured outputs. Its `guided_*` fields were removed in v0.12 [snippet].
- **Hardware**: an 8B model at Q4_K_M is about 5 GB of weights and 6–7 GB with 8K context (third-party figures [snippet]). 7–14B quantised models are realistic on a 16 GB laptop or a single 12–24 GB GPU.
- **UT options**:
  - BMS Lab "BDSi Local AI cluster": six AMD Strix Halo workstations with chat UI, API and bare-metal access, including offline isolation. The page lists Gemma 4 and "Qwen 2.6". It does not state student eligibility or personal-data rules; ask bdsi@utwente.nl.
  - UT-JupyterLab: free for staff and students, has GPU nodes, "not suitable for serious computational tasks" [snippet].
  - EEMCS-HPC cluster: student partition for course work [snippet].
- **National**:
  - SURF AI-Hub / WiLLMa: pilot LLM API on SURF infrastructure, per the SoDa guide. The SURF wiki page needs a login, so models and terms are unverified.
  - Snellius and Research Cloud: via NWO Small Compute, normally through a supervisor [snippet].
  - GPT-NL: beta with launch partners since Feb 2026; no public weights confirmed [snippet].
- Judgement: use no real personal data in this project. Infrastructure then matters only for showing the pipeline runs fully offline on modest hardware. Report tokens per second and memory.

## 7. Datasets usable without real private data

| Dataset | Content | Licence / access | Fit |
|---|---|---|---|
| TAB | 1,268 ECHR cases; direct/quasi labels; multiple annotators | MIT | Primary benchmark. Real public persons; an LLM may have memorised cases. |
| Wikipedia biographies (Papadopoulou et al. 2022) | 553 summaries, TAB-style labels | Repo `anthipapa/textanonymization`; licence unverified | Out-of-domain check. |
| SPIA [recent] | 675 docs (TAB + PANORAMA), subject-level PII | Repo `maisonOP/spia`; licence unstated | Inference-based evaluation. |
| RAT-Bench [recent] | Synthetic texts from planted profiles; direct and indirect; English, Spanish, Chinese | HF; licence unverified | Re-identification risk metric; method to copy for Dutch. |
| SynthPAI [recent] | 7,823 synthetic Reddit comments with attribute labels | CC BY-NC-SA 4.0 | Attribute-inference adversary. |
| DialogPII [recent] | Synthetic dialogues, 11 languages (not Dutch), 8 scenarios incl. interviews, 19 entity types | CC BY 4.0 | Closest to transcripts. |
| Nemotron-PII [recent] | 100k synthetic English records, 55+ types | CC BY 4.0 [snippet] | Direct PII only. |
| ai4privacy open-pii-masking-500k | 580k rows, 8 languages incl. Dutch | CC BY 4.0 | Dutch direct PII; template-like text. |
| ai4privacy pii-masking-300k / 400k | Includes Dutch (300k) | Custom: academic non-commercial, no redistribution | Usable with care. |
| Anthropic Interviewer [recent] | 1,250 real consented interviews | CC BY per README, MIT in metadata [snippet] | Real interview style, no PII labels. Do not attempt re-identification; consult ethics. |
| i2b2/n2c2 2014; MIMIC-III | Clinical | Individual DUA; credentialing and training | Too slow for one quarter. |
| Dou et al. 2024 self-disclosure corpus | 4.8K Reddit spans | Restricted to approved researchers | Optional. |

Other leads seen only as snippets: the Kaggle PII essays, SPY, and PII-TRACE.

Verified gap: no public Dutch corpus was found with direct and quasi-identifier labels for interview-style text.

## 8. Research gaps & candidate research questions

Gaps:
- (a) Local small LLM vs NER on quasi-identifiers under TAB's privacy metrics.
- (b) Dutch.
- (c) Interview genre.
- (d) Levels plus explanation.
- (e) Automatic decision logs.

**RQ1 (required comparison).** How do rule/NER tools, a quantised local LLM, and hybrids compare at detecting direct and quasi-identifiers?
- Method: zero- and few-shot prompts with JSON-schema output of exact substrings plus type; offsets recovered by string match. Hybrids:
  - (i) union of NER and LLM spans;
  - (ii) NER proposes, LLM classifies DIRECT / QUASI / NO_MASK;
  - (iii) LLM handles only non-named categories (DEM, MISC).
- Baselines: Presidio, spaCy NER, GLiNER or GLiNER2-PII, Textwash, OpenAI Privacy Filter. Published Longformer numbers are the supervised reference.
- Data: TAB dev for tuning, TAB test (127 docs) once.
- Metrics: ER_di, ER_qi, WP, token P/R, per-category false negatives, seconds per document, bootstrap confidence intervals.
- Risk: output-format failures; ECHR memorisation.

**RQ2 (quasi-identifier risk).** Given gold spans, can a local LLM decide which quasi-identifiers must be masked, and does its explanation match annotators?
- Method: classify TAB spans QUASI vs NO_MASK with document context. Optionally add a BRANCH-style k estimate.
- Baselines: mask-all; majority class per category; published indicators from Papadopoulou et al. 2023.
- Metrics: F1 against each annotator (micro-averaged), compared with the human ceiling (κ about 0.46).
- Risk: label subjectivity. Report against multiple annotators, never a single gold.

**RQ3 (levels).** Do three levels give a monotone, useful privacy–utility curve?
- Levels: L1 direct identifiers to consistent tokens; L2 adds generalisation of high-risk quasi-identifiers; L3 suppresses all quasi-identifiers.
- Method: build on RQ1's best detector; LLM generalisation as in Pilán et al. 2024.
- Privacy metric: offline LLM adversary inferring planted attributes or matching to a closed candidate set, on synthetic profiles with known truth.
- Utility metric: WP, embedding similarity, and preservation of themes or sentiment by an LLM judge with a small human check.
- Risk: adversary and judge are LLMs (circularity). Use a different model family from the anonymiser.

**RQ4 (documentation).** Can the pipeline emit an anonymisation log (span, category, direct/quasi, action, replacement, reason) that is consistent and judged useful?
- Metrics: schema validity; pseudonym consistency against TAB entity IDs; two raters scoring rationale correctness on about 100 items with κ.
- Risk: small human evaluation; rationales may be plausible but not the real reason.

**RQ5 (Dutch transfer).** How much does each approach degrade from English to Dutch interview-style text?
- Data: self-built synthetic Dutch and English transcripts, 40–60 each, from planted profiles (RAT-Bench method), with gold labels by construction, a manually verified subset and double annotation.
- Baselines: Textwash-NL, Presidio with a Dutch spaCy model, DEDUCE (out of domain), multilingual GLiNER.
- Risk: synthetic text is cleaner than real speech; a generator/detector from the same model family inflates scores.

## 9. Recommended direction

**Scope (judgement).** RQ1 as the backbone, RQ5 as its second test bed, and a reduced RQ3. The log from RQ4 comes for free as the structured output and is reported descriptively. The deliverable is a local, human-in-the-loop assistant plus an evaluation, with the claim limited to "which approach finds what, at what cost, at which level".

**Alternatives rejected**
- Full adversarial anonymisation as in Staab: cost multiplies by rounds, it needs 70B-class models to shine, and it rewrites quotes.
- Fine-tuning a detector: the Longformer result already exists, and it leaves no time for the harder parts.
- DP rewriting: see section 4.
- Real UT interview data: needs ethics and DPIA lead time.
- Web-search re-identification attacks: ethically unsuitable against real people.

**Plan (10 weeks; for 8, drop week 9 and the English half of the synthetic set)**
1. Read the core set: Lison 2021, Pilán 2022, Staab 2025, RAT-Bench, Baroud 2025. Write a no-real-personal-data statement. Run TAB `evaluation.py` and reproduce the Presidio row.
2. Add the remaining baselines on TAB dev. Build the harness: metrics, bootstrap, per-category errors.
3. Stand up local serving with 2–3 models in the 4–14B range. Implement JSON-schema output and span alignment. Run zero- and few-shot on dev.
4. Build the three hybrids. Do error analysis. Freeze configurations.
5. Build the synthetic Dutch and English interview set. Adapt TAB's guidelines. Double-annotate a subset.
6. Run TAB test and the synthetic set once. Produce the RQ1 and RQ5 tables.
7. Implement levels L1–L3, consistent tokens, generalisation and the log schema.
8. Run the offline adversary and utility metrics. Plot the privacy–utility curve.
9. Small human rating of rationales and usefulness. Ablations. Cost and latency table.
10. Write the report with a limitations section and a minimal demo.

**Main risks**
- **No annotated Dutch interview data.** Mitigation: the synthetic set. State the limitation plainly.
- **Subjective quasi-identifier labels.** Mitigation: TAB's multi-annotator metrics and reporting the human ceiling.
- **Small-model reliability.** Baroud et al. saw format breaks and hallucinated spans. Mitigation: constrained decoding and substring-only outputs.
- **Memorisation of ECHR cases.** Mitigation: report the synthetic set alongside TAB.
- **LLM-as-adversary or judge circularity.** Mitigation: different model family plus a small human check.
- **Compute.** 127 documents of about 1.4k tokens is small. Only iterative methods are costly.
- **Fast-moving 2026 preprints.** Several are unreviewed; re-check before citing numbers.

## Key references

**Law and guidance**
- GDPR Art. 4 (definitions), 2016. https://gdpr-info.eu/art-4-gdpr/ [opened]
- GDPR Art. 89, 2016. https://gdpr-info.eu/art-89-gdpr/ [opened]
- GDPR Recital 26, 2016. https://gdpr-text.com/read/recital-26/ [snippet]
- Article 29 WP, Opinion 05/2014 on Anonymisation Techniques (WP216), 2014. https://ec.europa.eu/justice/article-29/documentation/opinion-recommendation/files/2014/wp216_en.pdf [snippet]
- EDPB stakeholder discussion paper on Guidelines 01/2025 after *EDPS v SRB*, Dec 2025 [recent]. https://www.edpb.europa.eu/system/files/2025-12/stakeholder-event-20251212-discussion-paper_en.pdf [snippet]
- CJEU C-413/23 P commentary, Inside Privacy, 2025 [recent]. https://www.insideprivacy.com/eu-data-protection/eu-court-of-justice-clarifies-the-concept-of-personal-data-in-the-context-of-a-transfer-of-pseudonymized-data-to-third-parties/ [snippet]
- Li, Nazareth, Nikuze (UT Data Stewards). Research Data Pseudonymisation and Anonymisation: A Practical Guide, v1.0, 2025, Zenodo [recent]. https://zenodo.org/records/17492062 [opened]
- UT BMS Datalab announcement of the guide. https://www.utwente.nl/en/bms/datalab/research-data-and-privacy/anonymizationguide/ [opened]
- UT GDPR FAQ. https://www.utwente.nl/en/cyber-safety/privacy/faq-gdpr-index/faq_gdpr_general [snippet]
- EUR, Methods for anonymising qualitative data. https://www.eur.nl/en/research/research-services/research-data-management/anonymisation-research-data/qualitative-data [opened]
- UK Data Service, Anonymisation for text data. https://ukdataservice.ac.uk/learning-hub/data-producer-support/preparing-data-for-sharing-and-reuse/anonymising-data-and-protecting-participants/anonymisationfortextdata/ [opened]
- DANS guidebook on reusable qualitative data, 2023 (news item). https://vu.nl/en/news/2023/making-qualitative-data-reusable-dans-publishes-a-guidebook-with-tips [snippet]
- LCRDM, Pseudonymization and key files, 2019. https://zenodo.org/records/3571046 [snippet]
- FORS, A Practical Guide to Anonymisation Tools, 2026 [recent]. https://forscenter.ch/wp-content/uploads/2026/02/a-practical-guide-to-anonymisation-tools.pdf [opened]

**Benchmarks, NER and rule-based**
- Pilán, Lison, Øvrelid, Papadopoulou, Sánchez, Batet. The Text Anonymization Benchmark (TAB). Computational Linguistics 48(4), 2022. https://aclanthology.org/2022.cl-4.19/ ; https://arxiv.org/abs/2202.00443 ; https://github.com/NorskRegnesentral/text-anonymization-benchmark [opened]
- Lison, Pilán, Sánchez, Batet, Øvrelid. Anonymisation Models for Text Data. ACL 2021. https://aclanthology.org/2021.acl-long.323/ [snippet]
- Papadopoulou, Lison, Øvrelid, Pilán. Bootstrapping Text Anonymization Models with Distant Supervision. LREC 2022. https://arxiv.org/pdf/2205.06895v1.pdf [snippet]
- Microsoft Presidio documentation. https://microsoft.github.io/presidio/supported_entities [snippet]
- Norgeot et al. Philter. npj Digital Medicine, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7156708 [snippet]
- Stubbs, Kotfila, Uzuner. Overview of the 2014 i2b2/UTHealth de-identification task. JBI, 2015. https://dblp.uni-trier.de/rec/journals/jbi/StubbsKU15.html [snippet]
- Zaratiana, Tomeh, Holat, Charnois. GLiNER. NAACL 2024 [recent]. https://aclanthology.org/2024.naacl-long.300 [snippet]
- Zaratiana, Lewis, Hurn-Maloney. GLiNER2-PII. arXiv 2026 [recent]. https://arxiv.org/abs/2605.09973 [opened]
- OpenAI. Introducing OpenAI Privacy Filter, 2026 [recent]. https://openai.com/index/introducing-openai-privacy-filter/ [snippet]
- Vats et al. REDACT multilingual PII benchmark. arXiv 2026 [recent]. https://arxiv.org/abs/2606.19881 [opened]
- Menger, Scheepers, van Wijk, Spruit. DEDUCE. Telematics and Informatics 35(4), 2018. https://researchinformation.umcutrecht.nl/en/publications/deduce-a-pattern-matching-method-for-automatic-de-identification-/ [snippet]; code https://github.com/vmenger/deduce [opened]
- Trienes, Trieschnigg, Seifert, Hiemstra. Comparing Rule-based, Feature-based and Deep Neural Methods for De-identification of Dutch Medical Records. HSDM@WSDM 2020. https://arxiv.org/abs/2001.05714 [opened]; thesis https://essay.utwente.nl/essays/78039 ; code https://github.com/nedap/deidentify [snippet]
- Delobelle et al. RobBERT, 2020. https://arxiv.org/pdf/2001.06286 [snippet]
- Miranda et al. Differentially Private De-identification of Dutch Clinical Notes. ClinicalNLP 2026 [recent]. https://arxiv.org/abs/2604.21421 [opened]; https://aclanthology.org/2026.clinicalnlp-1.13/ [snippet]

**LLM-based anonymisation and risk**
- Staab, Vero, Balunović, Vechev. Beyond Memorization. ICLR 2024 [recent]. https://arxiv.org/abs/2310.07298 [opened]
- Staab, Vero, Balunović, Vechev. Large Language Models are Advanced Anonymizers. ICLR 2025 [recent]. https://arxiv.org/abs/2402.13846 [opened]
- Krčo, Yao, Meeus, de Montjoye. RAT-Bench. arXiv 2026 [recent]. https://arxiv.org/abs/2602.12806 [opened]
- Oh et al. Subject-level Inference for Realistic Text Anonymization Evaluation (SPIA). ACL 2026 [recent]. https://arxiv.org/abs/2604.21211 [opened]
- Baroud, Raithel, Möller, Roller. Beyond De-Identification: Indirect Identifiers in Medical Texts. arXiv 2025 [recent]. https://arxiv.org/abs/2502.13342 [opened]
- Aghakasiri et al. Not What the Doctor Ordered. EMNLP 2025 [recent]. https://arxiv.org/abs/2509.14464 [opened]
- Liu et al. DeID-GPT. arXiv 2023. https://arxiv.org/abs/2303.11032 [opened]
- Wiest et al. LLM-Anonymizer. NEJM AI 2(4), 2025 [recent]. https://ai.nejm.org/doi/pdf/10.1056/AIdbp2400537 ; preprint https://medrxiv.org/content/10.1101/2024.06.11.24308355v1.full-text [snippet]
- Pissarra et al. LLMs for Clinical Text Anonymization: A Comparative Study. PrivateNLP 2024 [recent]. https://aclanthology.org/2024.privatenlp-1.8 [snippet]
- LOGICAL (GLiNER PII removal), arXiv 2025 [recent]. https://www.arxiv.org/abs/2510.19346 [snippet]
- Pilán, Manzanares-Salor, Sánchez, Lison. Truthful Text Sanitization Guided by Inference Attacks. arXiv 2024 [recent]. https://arxiv.org/abs/2412.12928 [opened]
- Yang, Zhu, Gurevych. Robust Utility-Preserving Text Anonymization Based on LLMs (RUPTA). ACL 2025 [recent]. https://arxiv.org/pdf/2407.11770 [snippet]
- Papadopoulou, Yu, Lison, Øvrelid. Neural Text Sanitization with Explicit Measures of Privacy Risk. AACL 2022. https://aclanthology.org/2022.aacl-main.18 [snippet]
- Papadopoulou et al. Neural Text Sanitization with Privacy Risk Indicators. arXiv 2023. https://arxiv.org/abs/2310.14312 [opened]
- Manzanares-Salor, Sánchez, Lison. Evaluating the disclosure risk of anonymized documents via a re-identification attack. DMKD 38, 2024 [recent]. https://nr.no/en/publication/2295881 [snippet]
- Zheng et al. Probabilistic Reasoning with LLMs for Privacy Risk Estimation (BRANCH). NeurIPS 2025 [recent]. https://arxiv.org/abs/2503.09674v5 [snippet]
- Xin et al. A False Sense of Privacy. arXiv 2025 [recent]. https://arxiv.org/abs/2504.21035 [snippet]
- Morris, Chiu, Zabih, Rush. Unsupervised Text Deidentification. Findings of EMNLP 2022. https://aclanthology.org/2022.findings-emnlp.352 [snippet]
- Dou et al. Reducing Privacy Risks in Online Self-Disclosures. ACL 2024 [recent]. https://arxiv.org/abs/2311.09538v3 [snippet]
- Zhou, Xu, Wu, Li. Rescriber. CHI 2025 [recent]. https://arxiv.org/abs/2410.11876v1 [snippet]
- Li. Agentic LLMs as Powerful Deanonymizers. arXiv 2026 [recent]. https://arxiv.org/abs/2601.05918 [opened]
- Li, Wen, Li. LLM Anonymization Against Agentic Re-Identification (AURA). arXiv 2026 [recent]. https://arxiv.org/abs/2605.30848 [opened]
- Adeseye, Isoaho, Virtanen, Tahir. Local Language Models for Context-Aware Adaptive Anonymization of Sensitive Text. ICAI'25 [recent]. https://arxiv.org/abs/2601.14683 [opened]
- Mattern, Weggenmann, Kerschbaum. The Limits of Word Level Differential Privacy. Findings of NAACL 2022. https://arxiv.org/pdf/2205.02130 [snippet]
- Igamberdiev, Habernal. DP-BART. Findings of ACL 2023. https://arxiv.org/pdf/2302.07636 [snippet]
- Utpala, Hooker, Chen. DP-Prompt. EMNLP 2023 (main or Findings unverified). https://arxiv.org/html/2310.16111v2 [snippet]

**Qualitative-research tools**
- QualiAnon. https://github.com/pangaea-data-publisher/qualianon ; manual https://media.suub.uni-bremen.de/handle/elib/7310 [snippet]
- Kleinberg, Davies, Mozes. Textwash. arXiv 2022. https://arxiv.org/abs/2208.13081 ; https://github.com/maximilianmozes/textwash [opened]
- FAMTAFOS slides, 2023. https://zenodo.org/records/10044509 [snippet]
- MAXQDA "Anonymize Projects" (2022 help). https://www.maxqda.com/help-mx22/reports/save-project-anonymized [snippet]
- Amnesia (OpenAIRE). https://www.openaire.eu/amnesia-guide [snippet]
- ARX. https://arx.deidentifier.org/ (URL from memory, not fetched)

**Infrastructure**
- UT BMS Lab, BDSi Local AI cluster. https://www.utwente.nl/en/bmslab/infohub/local-ai-cluster/ [opened]
- UT-JupyterLab wiki. https://jupyter.wiki.utwente.nl/ [snippet]
- UT EEMCS-HPC wiki. https://hpc.wiki.utwente.nl/eemcs-hpc [snippet]
- SoDa Guide to LLM Computing Infrastructure in the Netherlands (SURF AI-Hub / WiLLMa). https://sodascience.github.io/soda_llm_infra_guide/institutional-resources/apis/ [opened]
- VU RDM handbook, Research Cloud access via NWO Small Compute. https://rdm.vu.nl/tools/researchcloud/cost_access.html [snippet]
- GPT-NL beta report, Feb 2026 [recent]. https://www.cio-platform.nl/en/weblog/nieuws-extern-detailpagina/2026/02/26/dutch-gpt-nl-is-ready-for-use-the-only-language-model-that-complies-with-the-gdpr [snippet]
- vLLM structured outputs. https://docs.vllm.ai/en/latest/features/structured_outputs/ [snippet]
- llama.cpp grammars. https://www.mintlify.com/ggml-org/llama.cpp/advanced/grammars [snippet]
- Ollama VRAM guide (third party). https://localllm.in/blog/ollama-vram-requirements-for-local-llms [snippet]
- Vanroy. Fietje: An open, efficient LLM for Dutch. arXiv 2024 [recent]. https://arxiv.org/pdf/2412.15450 [snippet]

**Datasets**
- SynthPAI (Yukhymenko et al. 2024) [recent]. https://huggingface.co/datasets/RobinSta/SynthPAI [snippet]
- DialogPII (Roller et al. 2026) [recent]. https://arxiv.org/abs/2606.30312 ; https://zenodo.org/records/20863452 [opened]
- Nemotron-PII [recent]. https://huggingface.co/blog/nvidia/nemotron-pii [snippet]
- ai4privacy open-pii-masking-500k. https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy [opened]
- ai4privacy pii-masking-400k licence. https://huggingface.co/datasets/ai4privacy/pii-masking-400k/blob/main/LICENSE [opened]
- Anthropic Interviewer dataset [recent]. https://huggingface.co/datasets/Anthropic/AnthropicInterviewer [snippet]
- n2c2 data sets. https://n2c2.dbmi.hms.harvard.edu/data-sets [snippet]
- MIMIC-III. https://physionet.org/content/mimiciii/1.4/ [snippet]
- Kaggle PII essays (Learning Agency Lab). https://the-learning-agency.com/the-cutting-ed/article/scrubbing-personally-identifiable-information-from-large-scale-datasets/ [snippet]
- SPY dataset (NAACL SRW 2025) [recent]. https://github.com/LogicZMaksimka/SPY_Dataset [snippet]
- PII-TRACE, arXiv 2026 [recent]. https://arxiv.org/html/2609.22200 [snippet]
