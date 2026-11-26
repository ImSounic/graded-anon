# Dataset survey for the anonymisation project (English core)

Compiled 2026-11-18 from a verified web survey (subagent; each dataset page opened). `[v]` = read on the official page (HF card, GitHub, Zenodo, arXiv, publisher). `[u]` = unverified (search snippet, secondary source, or inference). Suitability ratings are judgement. Scope follows `docs/DECISIONS.md`: English only for the core; Dutch is an optional extension (section 5).

## 1. Recommended set

| Use | Dataset | Why |
|---|---|---|
| **RQ1 main benchmark** | **TAB** | Only well-known English gold standard with DIRECT / QUASI / NO_MASK labels, coreference, multiple annotators, MIT licence |
| **RQ1 interview-style test** | **DialogPII** (English part) | Synthetic medical interviews, therapy, police reports etc., with ASR transcripts; quasi-type entities (profession, age, relations, locations); CC BY 4.0 |
| **RQ1 + RQ2 with known truth** | **RAT-Bench** (English part) | Planted profiles with separate direct and indirect identifier lists; includes a meeting-transcript scenario; re-identification metric; MIT on HF card |
| **RQ2 attacker test** | **SynthPAI** | Standard attribute-inference set: synthetic profiles (age, sex, location, education, occupation, income, relationship) with human-checked labels; CC BY-NC-SA 4.0 (fine for coursework) |
| **RQ2 subject-level leakage** | **SPIA** | Measures whether per-person attributes still leak after anonymisation; built on TAB + synthetic PANORAMA; MIT / CC BY 4.0; swap its API judge for a local model |

With this set the core project needs **no manual labelling**: TAB is expert-labelled, the rest are labelled by construction.

## 2. Full table

| Dataset | Size | Languages | Licence | Access | Real / synthetic | RQ1 | RQ2 |
|---|---|---|---|---|---|---|---|
| TAB | 1,268 ECHR cases [v] | EN | MIT [v] | Open, GitHub [v] | Real, public court text | **High** | Medium |
| Wikipedia biographies (Papadopoulou et al. 2022) | 553 summaries [v] | EN | No licence stated [v] | Open, GitHub [v] | Real, public | Medium-High | Low |
| SPIA | 675 docs, 1,712 subjects, 7,040 PIIs [v] | EN [u] | Code MIT; TAB part MIT; PANORAMA part CC BY 4.0 [v] | Open, GitHub [v] | Mixed | Medium | **High** |
| RAT-Bench | 900 rows [v] | EN 300, NL 100, ES 100, SR 100 [v] | MIT on HF card [v]; none in GitHub repo [v] | Open, HF [v] | Synthetic | Medium-High | **High** |
| SynthPAI | 7,823 comments, ~300 profiles [v] | EN | CC BY-NC-SA 4.0 [v] | Open, HF [v] | Synthetic | Low | **High** |
| PANORAMA | 384,789 samples, 9,674 profiles [v] | EN [u] | CC BY 4.0 [v] | Gated HF [v] | Synthetic | Low-Medium | Medium |
| DialogPII | ~147 dialogs per language, 11 languages, no Dutch [v; total is arithmetic] | Multi | CC BY 4.0 [v] | Open, Zenodo [v] | Synthetic | **High** | Medium |
| Nemotron-PII | 100k records [v] | EN | CC BY 4.0 [v] | Open, HF [v] | Synthetic | Medium-High | Low |
| Gretel pii-masking-en-v1 | ~50k / 5k / 5k [v] | EN | Apache 2.0 [v] | Open, HF [v] | Synthetic | Medium | Low |
| ai4privacy pii-masking-400k | 406,896 rows [v] | 6 incl. NL | Custom, academic non-commercial, no redistribution [v] | Open [v] | Synthetic | Medium | Low |
| ai4privacy open-pii-masking-500k | 580,227 rows [v] | 8 incl. NL | **Inconsistent** (cc-by-4.0 tag vs Llama licence in body) [v] | Open [v] | Synthetic | Medium | Low |
| REDACT | 13,427 records, 51 types [v] | 25 variants incl. NL [v] | Custom terms [v] | Gated HF [v] | Synthetic | Medium-High | Low |
| PII-TRACE | 500 conversations released [v] | EN (release) | MIT [v] | Open, HF [v] | Synthetic | Medium | Low |
| SPY | 4,491 medical + 4,197 legal [v] | EN | CC BY 4.0 on HF [v] | Open, needs `trust_remote_code` [v] | Synthetic | Low-Medium | Low |
| PIILO (Kaggle PII Data Detection) | ~22,000 essays [v] | EN | CC BY 4.0 [v] | Kaggle [v link] | Real essays, surrogate PII [u] | Medium | Low |
| Anthropic Interviewer | 1,250 transcripts [v] | EN | Inconsistent (MIT tag vs CC-BY in body) [v] | Open, HF [v] | **Real people** | Low | Medium (style/utility only) |
| MediaSum | ~463.6k broadcast interviews [v] | EN | "Research purpose only" [v] | Open [v] | Real, public figures | Low | Low |
| PersonalReddit (Staab et al.) | — | EN | — | **Not released** [v] | — | — | — |
| n2c2/i2b2 2014, MIMIC | — | EN | DUA / credentialed [v/u] | Slow approval | Real clinical | Low (feasibility) | Low |

## 3. Notes on the recommended datasets

- **TAB** ([GitHub](https://github.com/NorskRegnesentral/text-anonymization-benchmark)): `identifier_type` DIRECT / QUASI / NO_MASK; `entity_id` gives coreference; train/dev/test JSON plus the official `evaluation.py`. Caveat: ECHR judgments are public on HUDOC, so LLMs may have memorised them; report a synthetic set alongside.
- **DialogPII** ([Zenodo 20863452](https://zenodo.org/records/20863452), arXiv 2606.30312): written dialogs plus ASR transcripts; 19 entity types; annotation guidelines included. Paper was under review [u].
- **RAT-Bench** ([HF](https://huggingface.co/datasets/imperial-cpg/rat-bench), [GitHub](https://github.com/imperial-aisp/rat-bench)): columns `profile`, `direct_identifiers`, `indirect_identifiers`, `difficulty`, `scenario`. Re-identification is scored against US census (PUMS) data; the full census file is a separate download, and the 100-row sample gives inaccurate scores [v]. Textwash and other baselines included.
- **SynthPAI** ([HF](https://huggingface.co/datasets/RobinSta/SynthPAI)): no span-level PII labels, so not for RQ1; ideal for the RQ2 attacker that infers planted attributes.
- **SPIA** ([GitHub](https://github.com/maisonOP/spia), ACL 2026): 15 categories split CODE / NON-CODE (roughly direct / quasi); default pipeline uses API models but supports Ollama.

## 4. Datasets to avoid or use with care

- **Real-people sets** (Anthropic Interviewer, MediaSum): conflict with the "no real personal data" decision. Use only as style or utility reference, never as a re-identification target.
- **ai4privacy**: short template-like text with visible label noise; restrictive or inconsistent licences.
- **Gretel finance multilingual**: labels were produced by GLiNER, so it is not a gold standard.
- **Clinical sets**: approval time does not fit one quarter.

### Leads not confirmed

DB-bio (RUPTA paper), RedactionBench (arXiv 2606.18782), PIIBench (arXiv 2604.15776), PII-Bench (arXiv 2502.18545), PANORAMA-Plus, UK Data Service QualiBank teaching subsets, unreleased synthetic interview corpora, multilingual PII-TRACE.

## 5. Dutch extension (optional, after English is done)

From a second verified survey (2026-11-18). Same `[v]`/`[u]` convention.

**Key finding: no public Dutch corpus exists with direct + quasi identifier labels on interview or dialogue text** (searched HF, ACL Anthology, arXiv, shared tasks, INT, DANS). A synthetic Dutch interview set would fill a real gap.

**RAT-Bench has a Dutch subset (resolved 2026-11-18):** the HF dataset has configs `english` (300), `dutch` (100, train split), `spanish` (100), `serbian` (100) and `public information utility` (300); MIT licence [v]. The paper describes EN/ES/ZH, so the HF release is newer than the paper. Its re-identification metric is based on US census data, so it means less for Dutch personas.

### Labelled Dutch data (all limited)

| Resource | What | Licence / access | Verdict |
|---|---|---|---|
| ai4privacy pii-masking-400k (NL) | 38,916 short synthetic snippets, 17 classes [v] | Custom, academic [v] | Usable for direct-identifier checks; not dialogue |
| ai4privacy open-pii-masking-500k (NL) | 26,628 rows, incl. AGE, SEX, CITY [v] | Conflicting licence on card [v] | Same; cite exact release |
| Gretel finance multilingual | Finance docs incl. Dutch [v] | Apache 2.0 [v] | Wrong genre; GLiNER-made labels |
| NUT corpus (Trienes et al. 2020, Nedap/UT) | 1,260 Dutch care records, 16 PHI tags incl. Profession, Age [v] | Data **cannot be shared** [v]; code, models, surrogate generator MIT [v] | Reuse the tag schema, surrogate module and models only |
| DEDUCE regression cases | Small unit-test snippets [v] | GPL-3.0 [v] | Wrapper sanity check only |
| DRAGON Task 25 | Dutch clinical anonymisation benchmark [v] | Sequestered (submit code, never see data) [v] | Not practical |
| rechtspraak.nl Open Data | >800k pseudonymised rulings, placeholders like [eiser], [adres], [BSN] [v] | CC0 / public domain [v]; API, max 10 req/s [v] | Fill placeholders with Faker surrogates → gold direct-identifier spans in real Dutch prose (judgement) |
| CoNLL-2002 Dutch | NER, Flemish news [v] | "unknown" on card [v] | Plain NER baseline |
| SoNaR-1 | 1M words, 6 NE types [v] | INT non-commercial, personal licence per student, no redistribution [v] | Optional richer NER |

### Resources for building the synthetic Dutch set

- **Method:** copy RAT-Bench (planted profiles; explicit-easy / explicit-hard / implicit levels; transcript scenarios), localised.
- **Direct identifiers:** Faker `nl_NL` (names, addresses, 06-numbers, IBAN, BSN that passes the 11-proef) [v]; no Dutch job provider [v].
- **Quasi-identifier distributions:** CBS StatLine open data (Dutch stand-in for US census data); CC BY 4.0 site-wide [v], per-table [u].
- **Style reference:** CGN (Corpus Gesproken Nederlands), components a (conversations), b (interviews), f (broadcast interviews) [v]; free INT non-commercial licence per student; use for style statistics only, never redistribute.
- **Validation method:** Kuan, Parikh, van den Heuvel, LREC 2026, synthetic Dutch medical conversations: native-speaker ratings plus turn-taking metrics; synthetic dialogue tends to have overly regular turn-taking [v].
- **Label schema:** direct/quasi split whose fine tags map to NUT/deidentify and DEDUCE categories, so all tools are scored on the same labels.

### Dutch-capable local models (EuroEval Dutch leaderboard, conll_nl NER F1) [v]

| Model | conll_nl F1 |
|---|---|
| Gemma 4 12B-it | 76.7 |
| Qwen3.5-9B-Base | 73.1 |
| Ministral 3 14B Base | 72.8 |
| Ministral 3 8B Instruct | 67.5 |
| Qwen3.5-9B (instruct) | 62.9 |
| Llama-3.1-8B-Instruct | 61.7 |

GEITje-7B was withdrawn after a BREIN request [v]; do not use. Fietje 2 (2.7B, CC BY-NC) is too small for generation. GPT-NL weights are under a controlled licence on request.

### Not recommended

Oral-history collections (DANS, Getuigenverhalen): real people, mostly restricted. Homed-Nivel transcriptions: access unclear.

### Leads not confirmed

Meddies-PII (arXiv 2609.12544), MultiCoNER v1 Dutch, Dutch HR de-identification (van Toledo et al. 2020), AgentDoxx (arXiv 2610.05586), Adeseye et al. interview data, OPUS OpenSubtitles Dutch, SoNaR Nieuwe Media Corpus.
