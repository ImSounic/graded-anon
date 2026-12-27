# Project plan: Graded anonymisation of research text with local models

AP in NLP, University of Twente, Topic 3. Supervisor: Minsi Li.
Last updated 2026-11-19. Aligned with the proposal (`proposal/proposal.md`) and the paper outline (`paper/outline.md`).

Background: [research report](research/2026-11-11-topic3-literature-research.md) · [dataset survey](research/2026-11-18-dataset-survey.md) · [model shortlist](research/2026-11-18-open-weight-llm-shortlist.md) · [decisions](DECISIONS.md) · [paper outline](paper/outline.md)

## 0. Requirements

| # | Requirement | Source |
|---|---|---|
| R1 | 140 h per student, including report and presentation; 3 students; ~8 weeks | Course brief; DECISIONS |
| R2 | Graded on report with evaluation; covers technology + research pillars | Course brief |
| R3 | English core; Dutch only as optional extension | DECISIONS 2026-11-18 |
| R4 | No real personal data | DECISIONS 2026-11-11 |
| R5 | Local open-weight models only | Topic sheet |
| R6 | Proposal (1.5–2 pages) due Fri 20 Nov to Canvas and supervisor | Course brief |
| R7 | Report draft due **Fri 15 Jan 2027**; final version due **Fri 29 Jan 2027** | Reporting and assessment doc |
| R8 | Two-column ACL style (acl-style-files, `\aclfinalcopy` uncommented), **max 12 pages incl. references**, appendices excluded | Reporting and assessment doc |
| R9 | Expected sections: abstract, introduction, related work, data/resources, method, evaluation/results, discussion (incl. errors, limitations, ethics), conclusion, references, **AI statement (mandatory)** | Reporting and assessment doc |
| R10 | Graded on: methods, related work, readability, argumentation, ethics (citations, licences, privacy), process (planning, independence, handling feedback), complexity for 5 EC, results; presentation may influence the grade | Reporting and assessment doc |

**Still to confirm:** presentation date; compute access. Full course text: `course/reporting-and-assessment.md`.

## 1. Research questions

- **Main:** How well can locally run models support researchers in anonymising textual research data?
- **RQ1 (calibrated review):** route only uncertain spans to a human, with a conformal-risk-control bound on the expected share of missed identifiers; measure review load saved vs NER/rules, local LLMs and a hybrid used alone.
  - H1a: LLM span confidences are miscalibrated out of the box but usable after conformal thresholding.
  - H1b: at α = 0.05, routing needs clearly fewer reviewed spans than checking the output of any single detector.
  - H1c: the bound holds on the TAB test set (empirical miss rate ≤ α).
- **RQ2 (levels):** L1 (direct → consistent tokens), L2 (+ generalise all indirect identifiers), L3 (+ remove all indirect identifiers).
  - H2a: attacker success falls L1 > L2 > L3, for both the weak and the strong attacker.
  - H2b: thematic-coding agreement with the original falls L1 > L2 > L3; L2 stays close to the inter-coder ceiling.

## 2. Data, systems, metrics

| | Choice |
|---|---|
| Data | TAB (dev tune, test once) · DialogPII English · RAT-Bench English · SynthPAI |
| Baselines | Presidio (+ custom rules) · spaCy NER mask-all · GLiNER |
| LLMs | Qwen3.5-9B · Gemma 4 12B (4-bit, one runtime) |
| Hybrid | H-verify (rules/NER propose, LLM classifies) |
| Routing | Confidence per span (token probability, detector agreement); conformal risk control on a TAB dev calibration split |
| Attackers | Llama-3.1-8B (weak) · gpt-oss-20b (strong); both different families from the anonymisers |
| RQ1 metrics | Review load (spans, minutes) vs α; empirical miss rate vs bound; calibration error; TAB ER_di, ER_qi, WP; DialogPII F1; RAT-Bench leakage; s/doc, memory |
| RQ2 metrics | SynthPAI attacker accuracy (both attackers); RAT-Bench re-identification; WP; thematic-coding agreement (κ) of three AI coders on 30 DialogPII transcripts vs their own ceiling, checked against three people on 6 of them (agreed by Minsi, DECISIONS 2026-12-27) |
| Statistics | Bootstrap 95% CIs; paired bootstrap; temperature 0; frozen configs |

## 3. Hour budget per student (140 h)

| Block | Hours |
|---|---|
| Setup, reading, proposal | 20 |
| RQ1 build and experiments | 40 |
| RQ2 build and experiments | 30 |
| Report writing | 30 |
| Presentation | 10 |
| Buffer | 10 |

## 4. Roles

| Role | Owns |
|---|---|
| P1 Evaluation & calibration | Repo, loaders, TAB evaluation, Presidio/spaCy/GLiNER, conformal routing, statistics, tables |
| P2 LLM pipeline | Serving, prompts, constrained JSON, confidence scores, hybrid, levels L1–L3, decision log, demo |
| P3 Privacy & usefulness | DialogPII/RAT-Bench/SynthPAI pipelines, both attackers, codebook and coding design (all three code) |

Two students: P1 also takes the content evaluation, P2 takes the attacker.

## 5. Schedule (8 weeks; draft due Fri 15 Jan, final Fri 29 Jan; Christmas break between W4 and W5)

| Week | Build / experiments | Writing | Milestone |
|---|---|---|---|
| W1 (23 Nov) | Repo, runtime, models, data; reproduce Presidio on TAB | §2 related work; T1 | **M0** baseline reproduced |
| W2 (30 Nov) | P1/P2: detectors on TAB dev, confidence scores. P2 starts L1–L3 prototype | Data section; T1, T2 | |
| W3 (7 Dec) | P1: hybrid, calibration check, conformal routing. P2: L1–L3 + decision log. P3: attacker setup, codebook | Method section | |
| W4 (14 Dec) | Freeze configs; TAB test, DialogPII, RAT-Bench; anonymise coding transcripts; first attacker runs | RQ1 tables/figures | **M1** RQ1 results |
| W5 (4 Jan) | Both attackers on L1–L3; thematic coding (all three); demo | RQ2 results; discussion | **M2** RQ2 results (Fri 8 Jan); no new experiments after this |
| W6 (11 Jan) | Error analysis only | Full draft; AI statement | **Draft submitted Fri 15 Jan** |
| W7 (18 Jan) | Fixes from supervisor feedback | Revise | |
| W8 (25 Jan) | — | Final polish; presentation | **M3 final report Fri 29 Jan**; presentation |

## 6. Cut lines

If behind at M1 or M2, drop in this order: RAT-Bench → weak attacker → demo UI (keep CLI). Never drop: TAB test results, conformal routing with its review-load curve, L1–L3 with one attacker and the coding agreement.

## 7. Dutch extension (optional)

With the draft due 15 Jan there is little room. Only if M1 is met early and the team agrees: evaluate the frozen RQ1 systems on the RAT-Bench Dutch subset (100 rows) in W5 and report as a short transfer subsection; otherwise it goes to future work. Details: dataset survey §5.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Compute access unclear | Everything fits 16 GB at 4-bit; ask about UT clusters in W1 |
| LLM JSON breaks / hallucinated spans | Constrained decoding; substring-only output; report failure rate |
| LLMs memorised ECHR cases (inflates TAB) | Report synthetic sets alongside TAB |
| Indirect-identifier labels are subjective | TAB multi-annotator metrics; report human agreement as ceiling |
| Attacker circularity | Attackers from different families than the anonymisers |
| Coders remember originals | Nobody codes the same transcript twice; AI coders get every request without memory of other forms |
| LLM confidences unusable | Fall back to detector agreement as the score; report calibration either way |
| Hours run out | Writing starts W1; cut list in §6 |
| Draft deadline (15 Jan) only one week after the break | Levels built in W2–W3 in parallel with RQ1; attackers set up before the break |
| Report over 12 pages | Prompts, codebook, extra tables in appendices (not counted) |

## 9. Reproducibility

One git repo: `data/` (download scripts only), `src/`, `configs/` (frozen YAML), `results/`, `paper/`. Pin model repo, quantisation file and runtime version. Fixed seeds; result files record config hash. Decisions go in `DECISIONS.md`.
