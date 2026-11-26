# Graded anonymisation of research text with local language models

Advanced Project in NLP, University of Twente (Topic 3). Sounic Akkaraju, Anusha Alagawadi, Gopi Kiran Vadlapudi; supervisor Minsi Li.

Plan and scope: [`docs/PLAN.md`](docs/PLAN.md) · decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md) · paper outline: [`docs/paper/outline.md`](docs/paper/outline.md) · course rules: [`docs/course/reporting-and-assessment.md`](docs/course/reporting-and-assessment.md)

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync --extra bert --extra baselines   # + PyTorch (TAB weighted precision), spaCy RoBERTa, GLiNER
scripts/download_data.sh      # public datasets into data/raw (not committed)
```

## Baselines on TAB

```bash
uv run python scripts/run_baseline_tab.py presidio_default --split test
uv run python scripts/run_baseline_tab.py presidio_with_org --split test
uv run python scripts/run_baseline_tab.py spacy_trf --split test
uv run python scripts/run_baseline_tab.py spacy_lg --split test
uv run python scripts/run_baseline_tab.py gliner --split test --threshold 0.3
```

Outputs go to `results/runs/` (ignored by git); the summary table is [`results/tables/baselines_tab_test.md`](results/tables/baselines_tab_test.md).

## Layout

```
src/anon/data/       dataset loaders (TAB so far)
src/anon/detectors/  detectors with a shared Span type (Presidio, spaCy NER, GLiNER)
src/anon/eval/       wrapper around TAB's official evaluation.py
scripts/             runnable experiments and data download
results/tables/      summarised results that go into the paper
docs/                plan, decisions, proposal, paper outline, research notes
```

## Data

Only public or synthetic data. TAB (MIT), DialogPII (CC BY 4.0), RAT-Bench (MIT), SynthPAI (CC BY-NC-SA 4.0). Data is downloaded, never committed.
