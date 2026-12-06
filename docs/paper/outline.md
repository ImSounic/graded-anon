# Paper Outline: Graded Anonymisation of Research Text with Local Language Models

Produced with `academic-paper` v3.3.1, **outline-only** mode (academic-pipeline v3.24.4, Stage 2, direct, no Socratic dialogue), 2026-11-19. Revised 2026-11-19 for the reframed RQs and 2026-11-26 for the course reporting rules (`docs/course/reporting-and-assessment.md`).
Inputs: `docs/proposal/proposal.md` (authoritative scope), `docs/DECISIONS.md`, `docs/research/*`. Phase 1 (literature search) skipped: the sources come from the existing research report plus four papers verified on 2026-11-19 (checkpoint rule 5).

**Writing style:** every paragraph follows the supervisor's guidance in [`writing-guidance.md`](writing-guidance.md): a plain topic sentence without citation, then cited evidence (parallel, serial or hierarchical), linked to the paragraphs around it.

**No experiments have been run.** Every result-dependent statement below is a *planned claim* with its hypothesis and the evidence that would confirm or refute it. Nothing here may be written as a finding until the evidence exists.

## Paper Configuration Record (Phase 0, filled from known inputs; correct anything wrong)

| Field | Value | Status |
|---|---|---|
| Paper type | Empirical NLP study + system description (IMRaD / conference pattern) | from proposal |
| Discipline | NLP; privacy-preserving NLP | known |
| Venue | UT Advanced Project in NLP final report | known |
| Format / length | Two-column ACL style (acl-style-files, `\aclfinalcopy`), **max 12 pages incl. references**, appendices excluded; ~7,000 words body | course doc (`docs/course/reporting-and-assessment.md`) |
| Citation format | ACL natbib (author–year), complete bibliographic details | course doc (ACL template) |
| Output format | Markdown now; LaTeX later | default |
| Language | English; abstract English only | default |
| Authors | Sounic Akkaraju, Anusha Alagawadi, Gopi Kiran Vadlapudi; supervisor Minsi Li | known |
| Existing materials | Literature research, dataset survey, model shortlist, proposal | known |
| Review criteria | Course assessment aspects: methods, related work, readability, argumentation, ethics, process, complexity, results (see mapping below) | course doc |
| Budget | 140 h per student incl. report and presentation; 8 weeks | DECISIONS 2026-11-19 |
| Deadlines | Draft Fri 15 Jan 2027; final Fri 29 Jan 2027 | course doc |

## Overview

The paper starts from a practical fact: no anonymisation tool is perfect, so researchers check the output by hand, and nobody has measured how much checking is needed or what it guarantees. It sets up the problem (direct vs indirect identifiers; why cloud LLMs are off-limits), positions the work against RAT-Bench, which already compares NER and LLM anonymisers, and against conformal methods and qualitative-data anonymisation. It then presents a fully local pipeline that masks what it is confident about, sends only uncertain spans to a reviewer under a calibrated bound on missed identifiers, applies one of three anonymisation levels and writes a decision log. RQ1 measures how much review the routing saves and whether the bound holds. RQ2 measures the privacy–usefulness trade-off of the levels, with privacy tested by a weak and a strong offline attacker and usefulness measured as agreement on thematic codes. The discussion turns results into guidance and states what a tool cannot certify (legal anonymity).

Structure pattern: **the course's expected structure** (abstract, introduction, related work, data/resources, method, evaluation/results, discussion with ethics, conclusion, references, AI statement), which is a conference IMRaD variant.

## Research questions (from the proposal)

- **Main:** How well can locally run models support researchers in anonymising textual research data?
- **RQ1 (calibrated review):** Can a local detection pipeline send only its uncertain decisions to a human reviewer while guaranteeing, at a chosen level α, the expected share of identifiers that are missed, and how much review does this save compared with rule-based/NER tools, local LLMs and a hybrid used alone?
- **RQ2 (anonymisation levels):** Do L1 (direct → consistent tokens), L2 (+ generalise all indirect identifiers) and L3 (+ remove all indirect identifiers) give a clear trade-off between privacy and usefulness for qualitative analysis, and does it hold for a weaker and a stronger attacker?

## Detailed Outline

### Abstract (~150 words)
**Purpose:** problem, approach, main numbers, take-away.
**Content:** written last (W8); one sentence each for problem, method, RQ1 result (review saved at a given α, bound held or not), RQ2 result (privacy and coding agreement per level), implication.
**Evidence needed:** final RQ1 and RQ2 headline numbers.

### 1. Introduction (~750 words)
**Purpose:** motivate the problem and state contributions.
**Serves:** framing (main question).
- 1.1 Research data contain personal information; researchers must remove, replace or generalise it before sharing (UT Data Stewards guide; UK Data Service).
- 1.2 Direct vs indirect identifiers; indirect ones identify in combination and are the hard part (TAB definition; RAT-Bench: indirect identifiers stay largely unprotected by every tool).
- 1.3 LLMs could help, but sending participant data to commercial providers conflicts with the GDPR and confidentiality → local open-weight models.
- 1.4 No tool is perfect, so a human checks the output; the open questions are how much checking is needed, with what guarantee, and whether the anonymised data still supports the same analysis.
- 1.5 RQs and contributions:
  - C1: calibrated routing of uncertain spans to a reviewer with a conformal bound on missed identifiers, and a measurement of the review it saves over NER, LLMs and a hybrid used alone.
  - C2: an evaluation of three anonymisation levels against a weak and a strong offline attacker, with usefulness measured as thematic-coding agreement.
  - C3: an open, fully local pipeline with consistent pseudonyms and a decision log.
**Sources:** Pilán et al. 2022; Krčo et al. 2026; Staab et al. 2024; UT Data Stewards 2025.
**Transition:** what has been tried → Section 2.

### 2. Related Work (~1,000 words)
**Purpose:** definitions and positioning; establish the gap.
**Serves:** framing.
- 2.1 Anonymisation vs pseudonymisation under the GDPR (Recital 26, Art. 4(5)), kept short (one paragraph); a tool can reduce risk but cannot certify legal anonymity.
- 2.2 Text de-identification tools and benchmarks: Presidio, NER, GLiNER, Textwash; TAB and its metrics; over-masking by generic NER.
- 2.3 LLMs and privacy: attribute inference (Staab et al. 2024); LLM anonymisers (Staab et al. 2025); **RAT-Bench already compares NER and LLM anonymisers, including local Llama, by re-identification risk** (Krčo et al. 2026) — state this plainly, it is why RQ1 is not a plain tool comparison; local-LLM results on indirect identifiers (Baroud et al. 2025); attacker dependence of re-identification scores (Li, Wen & Li 2026).
- 2.4 Risk-based and graded sanitisation: Papadopoulou et al. 2022 (mask until risk < threshold); truthful generalisation (Pilán et al. 2024).
- 2.5 Guarantees: conformal risk control (Angelopoulos et al. 2024) bounds an expected loss such as a miss rate from a calibration set; conformal privacy auditing (Huang et al. 2026) bounds re-identification after release but does not decide what to mask or what a human checks.
- 2.6 Qualitative-data anonymisation and usefulness: SFAA with local Llama/Phi on interviews, usefulness judged by sentiment preservation (Adeseye et al. 2026); UK Data Service guidance on over/under-anonymisation.
- 2.7 What makes our work different (the course asks for this explicitly). Gap: no tool tells a researcher which output still needs checking while bounding how much is missed; no study measures usefulness as whether the same themes are coded after anonymisation.
**Planned claim (literature, not ours):** generic NER over-masks and Presidio misses many direct identifiers on TAB (Pilán et al. 2022, Table numbers) — verify every number before citing.
**Sources:** Lison et al. 2021; Pilán et al. 2022; Zaratiana et al. 2024; Kleinberg et al. 2022; Staab et al. 2024, 2025; Krčo et al. 2026; Li, Wen & Li 2026; Papadopoulou et al. 2022; Pilán et al. 2024; Baroud et al. 2025; Angelopoulos et al. 2024; Huang et al. 2026; Adeseye et al. 2026.
**Transition:** the gap defines what we build and measure → Section 3.

### 3. Data and Resources (~800 words)
**Purpose:** what data and resources we used, where they come from, how they were labelled and by whom (the course lists this as its own section).
**Serves:** RQ1, RQ2; assessment aspects *methods* and *ethics* (licences).
- 3.1 TAB: 1,268 English ECHR judgments (Introduction + Statement of Facts only); labelled by 12 law students (University of Oslo) in five steps (entity type; direct / quasi / no-mask; confidential attributes; coreference; pairwise review); one person to protect per document; splits 1,014 / 127 / 127, dev and test with about 4.3 annotators per document; MIT licence; memorisation caveat.
- 3.2 DialogPII (English part): LLM-drafted dialogues, manually curated and localised; text-to-speech then Whisper gives ASR transcripts; 19 entity types projected automatically then corrected by hand; 8 scenarios; CC BY 4.0. Used for detection and as the coding transcripts.
- 3.3 RAT-Bench (English): profiles sampled from US Census microdata (PUMS), kept only if near-unique; synthetic direct identifiers; GPT-4.1 writes medical-appointment, chatbot or meeting texts; explicit-easy / explicit-hard / implicit levels; labels by construction; MIT on the HF card.
- 3.4 SynthPAI: LLM agents with synthetic profiles commenting in a simulated Reddit; 7,823 comments, 300 authors; attributes labelled by humans; CC BY-NC-SA 4.0 (non-commercial coursework use is allowed).
- 3.5 Our own derived data: the calibration split of TAB dev; anonymised L1–L3 versions; codebook and thematic codes on ~30 DialogPII transcripts; timing sample of ~100 routed spans. No new data about real people is collected; coding and timing are done by the authors themselves.
- 3.6 Models and tools as resources: Presidio, spaCy, GLiNER; Qwen3.5-9B, Gemma 4 12B; attackers Llama-3.1-8B and gpt-oss-20b; licences listed.
**Table 1:** datasets (source, genre, size, labels, who labelled, licence, use).
**Table 2:** models and tools (size, licence, memory, role).
**Transition:** how we use them → Section 4.

### 4. Method (~1,500 words) — *technology pillar*
**Purpose:** describe the system and the evaluation protocol precisely enough to replicate.
**Serves:** C1, C3; RQ1, RQ2.
- 4.1 Design constraints: offline, open weights, ≤ 16 GB memory, no data leaves the machine.
- 4.2 Pre-processing and splits: TAB train unused except for prompt examples (if any); TAB dev split into a tuning part and a calibration part; TAB test run once; DialogPII and RAT-Bench used only for testing; tokenisation and offset handling.
- 4.3 Detection components: rules/patterns for structured identifiers; spaCy NER; GLiNER; LLM detector with constrained JSON output (exact substring + type + direct/indirect); offset recovery by string matching.
- 4.4 Hybrid H-verify: rules/NER propose spans, the LLM classifies each as DIRECT / INDIRECT / NO_MASK.
- 4.5 Confidence scores and routing: per-span score from LLM token probability and detector agreement; two thresholds (auto-mask, auto-keep), the band between goes to the reviewer; thresholds chosen by conformal risk control (Angelopoulos et al. 2024) on the calibration split for a target α. Gold spans no detector proposed count as misses with score 0. Short, readable explanation of the guarantee and its exchangeability assumption.
- 4.6 Reviewer interface: list of routed spans in context with accept/reject; used for timing and for the demo.
- 4.7 Anonymisation levels L1–L3; consistent pseudonyms via entity grouping; L2 generalisation by LLM prompt with truthfulness constraint.
- 4.8 Decision log schema: span, category, direct/indirect, confidence, routed (y/n), action, replacement, reason, source component.
- 4.9 Evaluation protocol:
  - Routing: α grid (e.g. 0.01, 0.02, 0.05, 0.10); ideal reviewer simulated with gold labels; minutes per routed span from timing the authors on ~100 spans; "review saved" vs checking every span a single detector proposes; repeated random calibration/test splits.
  - Privacy: both attackers infer SynthPAI attributes per level; RAT-Bench re-identification rate.
  - Usefulness: deductive codebook drafted on separate transcripts; each transcript coded in original form by one author and in one anonymised version (L1/L2/L3, rotated) by another; a subset coded twice in original form gives the inter-coder ceiling.
  - Metrics: RQ1 — empirical miss rate vs α, review load vs α, expected calibration error; TAB ER_di, ER_qi, WP; DialogPII entity F1; RAT-Bench leakage; seconds/doc, memory, JSON failure rate. RQ2 — attacker accuracy (both attackers), re-identification rate, TAB WP, Cohen's κ vs ceiling.
  - Statistics: bootstrap 95% CIs, paired bootstrap; temperature 0; frozen configs; hardware.
**Figure 1:** pipeline diagram (input → detectors → confidence → route: auto-mask / review / auto-keep → level selector → output + log).
**Figure 0 (on page 1 or in §4.7):** one short synthetic passage shown as original, L1, L2 and L3 (the course asks for examples and illustrations).
**Evidence needed:** working implementation (W1–W4); example log excerpt (synthetic text only).
**Transition:** → Section 5.

### 5. Results: Calibrated Review (RQ1) (~900 words)
**Purpose:** answer RQ1.
**Serves:** RQ1.
- 5.1 Are the confidences calibrated? *Planned claim H1a:* raw LLM span confidences are miscalibrated but rank spans well enough for conformal thresholding. **Evidence:** reliability diagram (Figure 2), expected calibration error per detector.
- 5.2 Does the bound hold? *Planned claim H1c:* on TAB test the empirical miss rate stays ≤ α across α and across repeated splits. **Evidence:** Table 4 (target α vs observed miss rate, with CIs). Report the smallest α that is feasible at all (limited by what no detector proposes).
- 5.3 How much review is saved? *Planned claim H1b:* at α = 0.05, routing needs clearly fewer reviewed spans (and minutes) than checking the full output of any single detector. **Evidence:** Figure 3 (review minutes per document vs α, one curve per scoring source) and Table 4.
- 5.4 Detectors alone (the baseline the routing is built on): TAB test ER_di, ER_qi, WP per system; DialogPII F1 and RAT-Bench leakage; cost. **Evidence:** Table 3, Table 5.
- 5.5 Error analysis: what is auto-kept wrongly (categories, e.g. MISC, DEM, ORG), what is routed, hallucinated spans. **Evidence:** 30–50 sampled errors, categorised.
**Figure 2:** reliability diagram of span confidences.
**Figure 3:** review load vs α curve.
**Table 3:** TAB test detection results per system, with CIs.
**Table 4:** routing results per α (observed miss rate, spans routed, minutes per document).
**Table 5:** DialogPII F1, RAT-Bench leakage, cost per system.
**If hypotheses fail:** report as found; e.g. "confidences too poor to save review at α = 0.05" or "the bound is only feasible at large α because detectors jointly miss many indirect identifiers" are valid results.
**Transition:** the routed output at a chosen α feeds RQ2.

### 6. Results: Anonymisation Levels (RQ2) (~700 words)
**Purpose:** answer RQ2.
**Serves:** RQ2.
- 6.1 Privacy per level. *Planned claim H2a:* attacker accuracy falls L1 > L2 > L3 for both attackers; the strong attacker is more accurate at every level. **Evidence:** SynthPAI accuracy vs unanonymised baseline, both attackers; RAT-Bench re-identification. Report explicitly whether the ordering of levels changes between attackers.
- 6.2 Usefulness per level. *Planned claim H2b:* coding agreement with the original falls L1 > L2 > L3, and L2 stays close to the inter-coder ceiling. **Evidence:** κ per level vs ceiling, with CIs; TAB WP as over-masking measure.
- 6.3 Decision-log checks: schema validity %, pseudonym consistency against TAB coreference.
**Figure 4:** privacy–usefulness curve (x: attacker accuracy, y: coding κ; points L0 = original, L1, L2, L3; one line per attacker).
**Table 6:** per-level numbers (both attackers, κ, WP).
**If not monotone:** analyse why (e.g. generalisation leaks via context; codes depend on details L3 removes).
**Transition:** what this means for researchers → Section 7.

### 7. Discussion (~900 words)
**Purpose:** interpret results; practical guidance; limits.
**Serves:** main question.
- 7.1 What researchers should use when: which α and level for which data-sharing setting (derived from results; no claim before results).
- 7.2 What the guarantee does and does not mean: it bounds missed *annotated* identifiers under exchangeability with the calibration data, not re-identification risk; real transcripts may differ from TAB.
- 7.3 The decision log and routed-span list as support for documentation duties.
- 7.4 Error analysis summary: kinds of errors and explanations (the course asks for this explicitly), with pointers to §5.5.
- 7.5 Limitations: TAB is legal text and possibly memorised by LLMs; the simulated reviewer is ideal; synthetic data is cleaner than real transcripts; coding by the team, not by domain researchers; small coding sample; English only; a tool cannot certify legal anonymity.
- 7.6 Ethics: no real personal data; licences respected (SynthPAI non-commercial); attackers only on synthetic profiles; dual use of the attackers; risk of over-trusting a guarantee that covers annotated identifiers only; a tool cannot certify legal anonymity.
- 7.7 What we would do differently with more time or resources; future work: combinatorial (joint) quasi-identifier risk; web-search attackers on real data with ethics approval; Dutch (RAT-Bench Dutch subset); calibration on real interview data.
**Transition:** → Conclusion.

### 8. Conclusion (~250 words)
Answer the main question in one paragraph; restate contributions; one-line outlook.

### References
ACL natbib; complete bibliographic details for every entry (venue, volume, pages or arXiv ID). References count towards the 12 pages.

### AI statement (mandatory, at the end of the report)
Required by the course even if no AI is used. State honestly which AI tools were used and for what (for example literature search, planning, coding assistance, language editing), and that the authors checked all content, claims and references. Note: this is separate from the git rule about commit messages; the report itself must disclose AI use.

### Appendices (not counted in the 12 pages)
Prompts, JSON schema, codebook, hyperparameters, extra per-category tables, ethics/data statement details, author contributions.

## Assessment mapping (course aspects → where the paper shows them)

| Aspect | Where |
|---|---|
| Methods (appropriate, correctly applied, evaluated) | §3, §4, §4.9; CIs and repeated splits |
| Related work (concise, motivates us, complete details) | §2, References |
| Readability and organisation (replicable) | Course structure; §4 precise enough to replicate; Figure 0 example; appendices |
| Argumentation and discussion (critical attitude) | §2.7, §5 "if hypotheses fail", §7 |
| Ethical aspects (citations, licences, privacy, consent) | §3 licences, §3.5 no human-subject data, §7.6, AI statement |
| Process (planning, independence, handling feedback) | Draft on 15 Jan; supervisor feedback handled in W7; `docs/DECISIONS.md` as a log |
| Complexity for 5 EC | Two RQs with a novel routing method plus coding study |
| Results (system quality) | §5, §6; demo in the presentation |

## Figure and table plan

| # | Item | Section | Produced in week | Source of data |
|---|---|---|---|---|
| F0 | Example passage at L0–L3 | 1 or 4 | W3 | own pipeline, synthetic text |
| F1 | Pipeline diagram with routing | 4 | W3 | design |
| T1 | Datasets | 3 | W1 | dataset survey |
| T2 | Models and tools | 3 | W2 | model shortlist |
| F2 | Reliability diagram | 5 | W3 | RQ1 runs (calibration split) |
| T3 | TAB test detection results | 5 | W4 | RQ1 runs |
| T4 | Routing results per α | 5 | W4 | RQ1 runs |
| F3 | Review load vs α | 5 | W4 | RQ1 runs + timing sample |
| T5 | DialogPII, RAT-Bench, cost | 5 | W4 | RQ1 runs |
| T6 | Per-level privacy and usefulness | 6 | W5 | RQ2 runs + coding |
| F4 | Privacy–usefulness curve | 6 | W5 | RQ2 runs + coding |

## Evidence Map

| Section | Sources / evidence | Evidence type | Serves |
|---|---|---|---|
| 1 Introduction | UT Data Stewards 2025; Pilán et al. 2022; Krčo et al. 2026; Staab et al. 2024 | Context, problem framing | framing |
| 2.1 | GDPR Recital 26, Art. 4(5); WP29 Opinion 05/2014 | Legal definitions | framing |
| 2.2 | Pilán et al. 2022; Lison et al. 2021; Zaratiana et al. 2024; Kleinberg et al. 2022; Presidio docs | Prior tools and benchmark | framing |
| 2.3 | Staab et al. 2024, 2025; Krčo et al. 2026; Baroud et al. 2025; Li, Wen & Li 2026 | LLM privacy findings; attacker dependence | framing, RQ2 |
| 2.4 | Papadopoulou et al. 2022; Pilán et al. 2024 | Risk-based/graded methods | RQ2 |
| 2.5 | Angelopoulos et al. 2024; Huang et al. 2026 | Statistical guarantees | RQ1 |
| 2.6 | Adeseye et al. 2026; UK Data Service | Qualitative-data anonymisation, usefulness | RQ2 |
| 3 | Dataset papers and cards (Pilán et al. 2022; Roller et al. 2026; Krčo et al. 2026; Yukhymenko et al. 2024); model cards | Data description, licences | RQ1, RQ2 |
| 4 | Own implementation; Angelopoulos et al. 2024 | System and protocol | C1, C3 |
| 5 | Own RQ1 experiments + timing sample | Quantitative results | RQ1 |
| 6 | Own RQ2 experiments + thematic coding | Quantitative results | RQ2 |
| 7 | Own results + prior work above | Comparison, interpretation | main question |

Citations to verify before drafting (not yet checked against the source): Baroud et al. 2025, Pilán et al. 2024, UT Data Stewards 2025, WP29 Opinion 05/2014 section contents. Checked 2026-11-19 against arXiv/ICLR pages: Angelopoulos et al. 2024, Huang et al. 2026, Li, Wen & Li 2026, Adeseye et al. 2026.

## Word Count Summary

Budget: 12 two-column ACL pages including references. Roughly 1.5 pages of references and 2–2.5 pages of figures and tables leave about 8.5 pages of text, about 7,000 words. Move anything extra to the appendices.

| Section | Target words |
|---|---|
| Abstract | 150 |
| 1 Introduction | 750 |
| 2 Related Work | 1,000 |
| 3 Data and Resources | 800 |
| 4 Method | 1,500 |
| 5 Results RQ1 | 900 |
| 6 Results RQ2 | 700 |
| 7 Discussion (incl. ethics) | 900 |
| 8 Conclusion | 250 |
| AI statement | 100 |
| **Total (body)** | **~7,050** |

## Mapping to the 8-week schedule

| Week | Experiments / build | Writing |
|---|---|---|
| W1 (23 Nov) | Repo, models, data; reproduce Presidio on TAB | §2 from the research report; ACL template set up |
| W2 (30 Nov) | Detectors on TAB dev; confidence scores; L1–L3 prototype | §3 data (T1, T2) |
| W3 (7 Dec) | Hybrid; calibration; conformal routing; L1–L3 + log; codebook; attacker setup | §4 method; F0, F1, F2 |
| W4 (14 Dec) | Freeze; TAB test, DialogPII, RAT-Bench; anonymise coding transcripts | §5 tables/figures (T3–T5, F3) |
| W5 (4 Jan) | Both attackers; thematic coding; demo | §6 (T6, F4); §7 |
| W6 (11 Jan) | Error analysis only | Full draft incl. abstract, §8, AI statement → **submit Fri 15 Jan** |
| W7 (18 Jan) | Fixes from feedback | Revise |
| W8 (25 Jan) | — | Final polish, page check (≤ 12) → **submit Fri 29 Jan**; presentation |

Writing starts in W1 so that only results sections remain at the end.

