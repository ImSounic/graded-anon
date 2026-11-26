# Graded anonymisation of research text with local language models

Advanced Project in NLP, University of Twente (Topic 3). Sounic Akkaraju, Anusha Alagawadi, Gopi Kiran Vadlapudi; supervisor Minsi Li.

Plan and scope: [`docs/PLAN.md`](docs/PLAN.md) · decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md) · paper outline: [`docs/paper/outline.md`](docs/paper/outline.md) · course rules: [`docs/course/reporting-and-assessment.md`](docs/course/reporting-and-assessment.md)

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync --extra bert          # dependencies, spaCy models, PyTorch for TAB's weighted precision
scripts/download_data.sh      # public datasets into data/raw (not committed)
```

## Reproduce the Presidio baseline on TAB (milestone M0)

```bash
uv run python scripts/run_presidio_tab.py --split test --variant default
uv run python scripts/run_presidio_tab.py --split test --variant with_org
```

Outputs go to `results/runs/` (ignored by git); summarised numbers are kept in `results/tables/`.

## Layout

```
src/anon/data/       dataset loaders (TAB so far)
src/anon/detectors/  detectors with a shared Span type (Presidio so far)
src/anon/eval/       wrapper around TAB's official evaluation.py
scripts/             runnable experiments and data download
results/tables/      summarised results that go into the paper
docs/                plan, decisions, proposal, paper outline, research notes
```

## Data

Only public or synthetic data. TAB (MIT), DialogPII (CC BY 4.0), RAT-Bench (MIT), SynthPAI (CC BY-NC-SA 4.0). Data is downloaded, never committed.
