# Graded anonymisation of research text with local language models

Advanced Project in NLP, University of Twente (Topic 3). Sounic Akkaraju, Anusha Alagawadi, Gopi Kiran Vadlapudi; supervisor Minsi Li.

Plan and scope: [`docs/PLAN.md`](docs/PLAN.md) · decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md) · paper outline: [`docs/paper/outline.md`](docs/paper/outline.md) · course rules: [`docs/course/reporting-and-assessment.md`](docs/course/reporting-and-assessment.md)

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.
**Windows, or setting up from scratch: [`docs/SETUP.md`](docs/SETUP.md)** has the full
walkthrough and the traps.

```bash
uv sync --extra bert --extra baselines   # + PyTorch (TAB weighted precision), spaCy RoBERTa, GLiNER
scripts/download_data.sh      # public datasets into data/raw (not committed)
```

### Running it without the cluster

Nothing in the code needs the cluster; only new LLM runs need a GPU. Two things are not in
the repo:

- **Data**: `scripts/download_data.sh` fetches TAB. Without bash (Windows), run
  `git clone --depth 1 https://github.com/NorskRegnesentral/text-anonymization-benchmark data/raw/tab`.
- **Saved outputs**: the detector spans (`results/runs/`) and the anonymised texts
  (`results/levels/`) are ignored by git. Ask Sounic for the zip and unzip it in the repo root.

With both in place, everything except new LLM runs works on a laptop without a GPU: the
baselines (GLiNER is slow on CPU), scoring, `route_tab.py`, and `apply_levels.py` for L1 and
L3, or L2 with `--replay`. For new LLM runs, use `llama-server` on your own GPU (below) or ask
Sounic to run them on the cluster.

Jupyter: `uv sync` installs `ipykernel`; choose `.venv` as the notebook's kernel and
`from anon.data.tab import load_tab` works in a cell.

## Baselines on TAB

```bash
uv run python scripts/run_baseline_tab.py presidio_default --split test
uv run python scripts/run_baseline_tab.py presidio_with_org --split test
uv run python scripts/run_baseline_tab.py spacy_trf --split test
uv run python scripts/run_baseline_tab.py spacy_lg --split test
uv run python scripts/run_baseline_tab.py gliner --split test --threshold 0.3
```

Outputs go to `results/runs/` (ignored by git); the summary table is [`results/tables/baselines_tab_test.md`](results/tables/baselines_tab_test.md). Add `--split dev_tune` or `--split dev_calib` for the dev halves; the comparison with the LLM detector on them is [`results/tables/baselines_vs_llm_dev.md`](results/tables/baselines_vs_llm_dev.md).

## LLM detector

Talks to any OpenAI-compatible server: `llama-server` on a laptop for development, vLLM on the
EEMCS-HPC cluster for reported runs ([`scripts/hpc/llm_tab.sbatch`](scripts/hpc/llm_tab.sbatch)).
The model returns strings under a JSON schema, which are matched back to the text; token
log-probabilities give each span a confidence for routing. Prompts are versioned in
`src/anon/llm/prompts/`.

Laptop (Arch): install the runtime once, then start a server (downloads ~5.7 GB the first time):

```bash
sudo pacman -S llama-cpp ggml-cuda
```

```bash
llama-server -hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M --port 8080 -c 16384 -ngl 99 --jinja
```

Then, in another terminal:

```bash
uv run python scripts/run_llm_tab.py --model qwen3.5-9b --part dev_tune --limit 3 --no-bert --prompt v3
```

Strings the model lists are masked everywhere in the document (`_doc` runs); add `--chunk-only`
to mask them only in the chunk that listed them. Generic roles and legal references the model
lists ("the applicant", "Article 6 § 1") are dropped (`_filt` runs); `--no-filter` keeps them.
Reported runs are on the cluster (`docs/HPC.md`).

TAB dev is split once into `dev_tune` (63 docs, prompts and settings) and `dev_calib`
(64 docs, conformal calibration only); the split is in `data/splits/tab_dev_split.json`.

## Anonymisation levels

[`scripts/apply_levels.py`](scripts/apply_levels.py) turns detected spans into anonymised text
at three levels and writes a decision log with one line per span (overlapping spans count
as one):

- **L1**: direct identifiers become consistent tokens ("[PERSON_1]"); indirect ones stay.
- **L2**: as L1, and every indirect identifier gets a truthful, vaguer description from the
  LLM ("Enschede" -> "a city in the Netherlands").
- **L3**: as L1, and every indirect identifier is replaced by its type ("[LOC]").

```bash
uv run python scripts/apply_levels.py --part dev_tune --spans gold --levels L1 L3 --limit 5
```

`--spans` is `gold` (one TAB annotator's mentions) or a detector run name such as
`llm_Qwen3.5-9B_v3_doc_filt`. L2 needs a server (`--model`, `--base-url`) or `--replay` of a
saved `responses.jsonl` (`--resume` finishes an interrupted run); on the cluster:
`ANON_SCRIPT=apply_levels.py sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B dev_tune --spans gold --levels L2`.
Outputs go to `results/levels/` (not committed). The script also reports whether each direct
entity got one token, using TAB's coreference.

## The other corpora

`run_baseline_corpus.py` is `run_baseline_tab.py` for any corpus, scoring with the same
official TAB scorer:

```bash
uv run python scripts/run_baseline_corpus.py gliner --corpus dialogpii --threshold 0.3
uv run python scripts/run_baseline_corpus.py presidio_default --corpus ratbench_d1
uv run python scripts/run_baseline_corpus.py gliner --corpus synthpai --no-score
```

`--corpus synthpai` always needs `--no-score`: SynthPAI has author profiles but nobody
marked where in the text those facts show through, so there is nothing to score against.
Its job is the attacker. `ratbench_d1` is the one RAT-Bench slice worth scoring, 100
transcripts whose planted values appear word for word 89% of the time; that 89% is a
ceiling on recall and has to be reported next to any number from it.

`--rescore` recomputes the metrics from saved spans without rerunning the detector, which
takes seconds instead of an hour.

Precision is **not** comparable between TAB and DialogPII. TAB has a third label, NO_MASK,
for details explicitly marked as not needing hiding, and a detector that masks them is
penalised. DialogPII has no such label, so almost anything a detector flags counts as
correct, which moves weighted precision from around 0.50 to around 0.85 on its own.

## Levels on any corpus

```bash
uv run python scripts/apply_levels_corpus.py --corpus synthpai --spans gliner_t0.3 \
    --levels L1 L2 L3 --model Llama-3.1-8B --base-url http://127.0.0.1:8080/v1
```

Detectors other than the LLM return an entity type and nothing else, so
`anon.anonymise.identifier_type` decides DIRECT or QUASI before the levels run. This is
load-bearing: `merge_units` treats an unset identifier type as DIRECT, so feeding raw
baseline spans to the levels makes every unit DIRECT and L1, L2 and L3 come out
byte-identical.

## The attacker (RQ2)

Guesses eight attributes of a SynthPAI author from their comments and scores the guesses
against the true profile. One level per run:

```bash
uv run python scripts/run_attack_synthpai.py --model Llama-3.1-8B --level original
uv run python scripts/run_attack_synthpai.py --model Llama-3.1-8B --level L3 \
    --docs results/levels/synthpai_gliner_t0.3/L3/docs.jsonl
```

`--resume <responses.jsonl>` finishes an interrupted run from the cache; `--replay` scores a
saved run without touching a server.

Read the **lift** column, not accuracy. Each attribute also gets a floor: the accuracy of
always naming the commonest value, under the same matching rules. The attacker scores 0.783
on sex, which sounds like a bad leak until you see the floor is 0.500, and 0.207 on
education, which sounds safe until you see the floor is 0.453 and the attacker is therefore
0.247 *behind* a model that never reads the text. An attribute at or below its floor carries
no signal and cannot be protected further.

Results for all four conditions are committed under `results/attacks/`.

### A server note

llama.cpp's host prompt cache grows across a few hundred requests and eventually takes the
GPU out of memory mid-run. Pass `--cache-ram 0`:

```bash
llama-server -hf bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:IQ4_XS \
    --port 8080 -c 8192 -ngl 99 --jinja --cache-ram 0
```

## GUI

```bash
uv sync --extra gui
uv run python app/gui.py          # http://127.0.0.1:7860
```

Three screens: detect, then review only the units conformal routing is unsure about with the
clock running, then L1, L2 and L3 together. The level is chosen after review because review
answers whether a unit is an identifier at all, which is the same question at every level.
The review timer is the H1b review-load measurement.

Two things to know before reading its output. The routing score follows what is running:
agreement needs most of the five RQ1 detectors to mean anything and is noise with one or
two, so the LLM's own token probability is used whenever the LLM detector is on. And direct
identifiers bypass agreement routing by default, because an email or a phone number is found
by Presidio's patterns and nothing else, so it scores low and would be filed as not worth
reviewing precisely because it is unambiguous.

L2 needs a running server; L1 and L3 do not.

## Cleaning spans, combining detectors, and measuring guarantees

Six scripts added 24–27 December. Each writes a new run or results file rather than editing
an existing one, so every input stays reproducible.

**Drop role words from a detector run.** Dialogue corpora break span detectors: RAT-Bench
transcripts are speaker turns, so 55% of GLiNER's spans there are "doctor", "patient", "I"
and the like, and because PERSON maps to DIRECT the levels pseudonymise all of them.

```bash
uv run python scripts/filter_generic_spans.py --corpus ratbench --spans gliner_t0.3
# -> results/runs/ratbench_gliner_t0.3_nogen/   use as --spans gliner_t0.3_nogen
```

It refuses to write if it drops any value RAT-Bench planted. Do not use it on DialogPII,
whose gold annotates professions and relations as entities (see DECISIONS, 24 December);
`clean_dialogpii_spans.py` is the version for that corpus.

**Merge two detector runs.** GLiNER misses 93% of SSNs and every card number on RAT-Bench;
Presidio catches both. The union is the configuration we report there.

```bash
uv run python scripts/run_baseline_corpus.py presidio_default --corpus ratbench --no-score
uv run python scripts/union_spans.py --corpus ratbench \
    --runs gliner_t0.3 presidio_default --name gliner_presidio_union
uv run python scripts/filter_generic_spans.py --corpus ratbench --spans gliner_presidio_union
```

**Attack RAT-Bench.** Nine census attributes, five per transcript, scored against
per-attribute floors. Needs a server for anything but `--replay`.

```bash
uv run python scripts/run_attack_ratbench.py --model Llama-3.1-8B --level original
uv run python scripts/run_attack_ratbench.py --model Llama-3.1-8B --level L3 \
    --docs results/levels/ratbench_gliner_presidio_union_nogen/L3/docs.jsonl
```

**Does a guarantee survive a change of genre?** Applies TAB-calibrated thresholds to another
corpus, then recalibrates on it. Reports the base risk and marks an α below it infeasible
rather than failed.

```bash
uv run python scripts/route_transfer.py                        # TAB -> DialogPII
uv run python scripts/route_transfer.py --target ratbench_d1
```

**How much do the labelling choices decide?** Re-measures the base risk and each detector's
gold coverage under four definitions of what counts as an identifier, on DialogPII and on
TAB using TAB's own `NO_MASK` annotations.

```bash
uv run python scripts/mapping_sensitivity.py
```

**What does each guarantee cost in review?** Thirteen α values, 30 random half-splits,
calibrated on one half and measured on the other.

```bash
uv run python scripts/review_cost_curve.py
```

All six are CPU-only except the attacker.

## Thematic coding (RQ2, usefulness)

Does a transcript still get the same themes after anonymisation? Three AI coders (open models)
code 30 DialogPII transcripts in every form, and three people code six of them to check the AI
coders. Codes and rules: `docs/codebook.md`.

```bash
# the levels, from the GLiNER and Presidio spans (L2 needs a server, see docs/HPC.md)
uv run python scripts/run_baseline_corpus.py gliner --corpus dialogpii --threshold 0.3
uv run python scripts/run_baseline_corpus.py presidio_default --corpus dialogpii
uv run python scripts/union_spans.py --corpus dialogpii \
    --runs gliner_t0.3 presidio_default --name gliner_presidio_union
uv run python scripts/clean_dialogpii_spans.py --spans gliner_presidio_union
uv run python scripts/apply_levels_corpus.py --corpus dialogpii \
    --spans gliner_presidio_union_clean --levels L1 L3

uv run python scripts/make_coding_sheets.py --pilot    # data/coding/pilot/<name>.xlsx
uv run python app/coding_page.py <name> --pilot        # fill in a sheet in the browser
uv run python scripts/coding_agreement.py --pilot      # agreement per code and pair

# after the codebook is frozen
uv run python scripts/make_coding_sheets.py --sample   # data/coding/sample/<name>.xlsx
uv run python app/coding_page.py <name> --sample
# scripts/run_ai_coding.py runs on the cluster, see docs/HPC.md
uv run python scripts/ai_coding_agreement.py results/coding/practice_* --practice  # which models take part
uv run python scripts/ai_coding_agreement.py results/coding/main_*          # agreement per level
uv run python scripts/ai_coding_agreement.py results/coding/main_* --human  # AI coders vs people
```

Make the sheets once, on one computer, and commit them: `manifest.json` beside them is
the key the analysis uses. A started sheet is not overwritten, but the script only sees the
computer it runs on.

## Layout

```
src/anon/data/       dataset loaders (TAB, DialogPII, SynthPAI, RAT-Bench)
src/anon/detectors/  detectors with a shared Span type (Presidio, spaCy NER, GLiNER, LLM)
                     plus generic_mentions: role words and pronouns to drop
src/anon/anonymise/  levels L1–L3, LLM generaliser for L2, decision log
src/anon/llm/        chat client and versioned prompts
src/anon/attack/     attribute-inference attacker and its scoring, incl. guessing floors
src/anon/coding.py   thematic coding: who codes what, the sheets, Cohen's kappa
src/anon/ai_coding.py  the AI coders: instructions from the codebook, one turn per request
src/anon/routing/    candidate units, scorers, conformal risk control
src/anon/eval/       wrapper around TAB's official evaluation.py; pseudonym consistency check
scripts/             runnable experiments, data download, HPC job scripts
app/                 local Gradio GUI (detect, review, levels)
results/tables/      summarised results that go into the paper
docs/                plan, decisions, proposal, paper outline, research notes
```

## Data

Only public or synthetic data. TAB (MIT), DialogPII (CC BY 4.0), RAT-Bench (MIT), SynthPAI (CC BY-NC-SA 4.0). Data is downloaded, never committed, except the coding sheets in `data/coding/`, which hold DialogPII transcripts in original and anonymised form (Zenodo 20863452, CC BY 4.0).
