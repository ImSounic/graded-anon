# Graded anonymisation of research text with local language models

Advanced Project in NLP, University of Twente (Topic 3). Sounic Akkaraju, Anusha Alagawadi, Gopi Kiran Vadlapudi; supervisor Minsi Li.

Plan and scope: [`docs/PLAN.md`](docs/PLAN.md) · decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md) · paper outline: [`docs/paper/outline.md`](docs/paper/outline.md) · course rules: [`docs/course/reporting-and-assessment.md`](docs/course/reporting-and-assessment.md)

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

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

## Layout

```
src/anon/data/       dataset loaders (TAB so far)
src/anon/detectors/  detectors with a shared Span type (Presidio, spaCy NER, GLiNER, LLM)
src/anon/anonymise/  levels L1–L3, LLM generaliser for L2, decision log
src/anon/llm/        chat client and versioned prompts
src/anon/eval/       wrapper around TAB's official evaluation.py; pseudonym consistency check
scripts/             runnable experiments, data download, HPC job scripts
results/tables/      summarised results that go into the paper
docs/                plan, decisions, proposal, paper outline, research notes
```

## Data

Only public or synthetic data. TAB (MIT), DialogPII (CC BY 4.0), RAT-Bench (MIT), SynthPAI (CC BY-NC-SA 4.0). Data is downloaded, never committed.
