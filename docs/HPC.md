# Running on the UT EEMCS-HPC cluster

Reported LLM runs happen here (see DECISIONS 2026-11-26, compute). Laptop runs are for development only.

## One-time setup (per user, on the head node)

```bash
ssh <s-number>@hpc-head1.ewi.utwente.nl
curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh   # uv in ~/.local/bin
export PATH=$HOME/.local/bin:$PATH HF_HOME=$HOME/hf_cache
```

Copy the project from a laptop (the repo has no shared remote yet):

```bash
rsync -az --delete --exclude .venv --exclude data/raw --exclude results/runs ./ hpc:projects/ap-nlp/
```

Then on the cluster:

```bash
cd ~/projects/ap-nlp && uv sync && scripts/download_data.sh   # project env, no PyTorch
uv venv -p 3.12 ~/vllm-env && uv pip install -p ~/vllm-env vllm  # separate env: vLLM pins its own PyTorch
uvx --from huggingface_hub hf download Qwen/Qwen3.5-9B          # ~19 GB into ~/hf_cache
```

## Running

```bash
cd ~/projects/ap-nlp
sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B dev_tune --limit 3
squeue -u $USER
```

The job log is `slurm-anon-llm-<jobid>.out` in the project folder; the vLLM server log is `results/runs/vllm-<jobid>.log`. Outputs land in `results/runs/tab_<part>_llm_<model>_<prompt>/`.

The project env on the cluster has no PyTorch, so runs there skip TAB's BERT-weighted precision (WP). To add it, copy the run folder back and re-score it locally without calling a model:

```bash
rsync -az hpc:projects/ap-nlp/results/runs/<run>/ results/runs/<run>/
uv run python scripts/run_llm_tab.py --model Qwen/Qwen3.5-9B --part dev_tune --replay results/runs/<run>/responses.jsonl
```

## Notes

- Jobs go to partition `main`, which admits every account. `students` only admits the Slurm account `students`, which our s-number accounts may not have (check with `sacctmgr show assoc user=$USER`). The job asks for one Lovelace GPU (L40 or L40S, 48 GB) so all reported timings come from one GPU class.
- Qwen3.5 and Gemma 4 are vision-language models; the job turns image and video inputs off (`--limit-mm-per-prompt`) so no memory goes to the vision encoder.
- To verify: whether vLLM's default `raw_logprobs` mode reports probabilities before or after the JSON grammar mask. It matters most for the enum fields (type, DIRECT/QUASI); the span-text score (`p_first`) is little affected because the grammar allows almost any token inside a string.
