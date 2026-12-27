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

Then on the cluster head node (it has internet; compute nodes do not):

```bash
cd ~/projects/ap-nlp && scripts/download_data.sh
uvx --from huggingface_hub hf download Qwen/Qwen3.5-9B   # ~19 GB into ~/hf_cache
scripts/hpc/build_envs.sh                                # vLLM + project envs -> ~/envs/*.tar.zst
```

Why the archives: importing Python packages from an environment on the NFS home took about
30 minutes per job (file-by-file network latency), and compute nodes cannot install from
PyPI. `build_envs.sh` builds both environments on the head node's `/local/$USER/anon` with
the system Python and packs them; each job unpacks them to the same path on its node.
Rebuild the archives after changing `uv.lock` or the vLLM version.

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

### The strong attacker (RQ2)

```bash
hf download openai/gpt-oss-20b --exclude "original/*" --exclude "metal/*"   # ~13 GB, head node
ANON_SCRIPT=run_attack_synthpai.py sbatch scripts/hpc/llm_tab.sbatch openai/gpt-oss-20b original --max-output-tokens 8192 --reasoning-effort low
```

The second argument is the level; L1-L3 also need `--docs results/levels/<run>/<level>/docs.jsonl`.
gpt-oss reasons before it answers and the limit covers both, so 1,024 tokens is too few. At its
default effort it can repeat itself until the limit, so use `--reasoning-effort low` (DECISIONS
2026-12-27). A replay or resume needs the same limit, effort and temperature. Download without `--revision`: a pinned download
leaves no `refs/main`, and the offline compute nodes then cannot find the model.

## Notes

- Jobs go to partition `dmb` (Sounic's research-group account). `students` only admits the Slurm account `students` and `main` had multi-day queues. The job asks for one Lovelace GPU (L40 or L40S, 48 GB) so all reported timings come from one GPU class; smoke tests can override with `--gres=gpu:1 --constraint="l40|l40s|a40|rtx6000pro"`.
- On `dmb`, batch jobs that request no GPU are killed at start (exit signal 53); `srun` without a GPU works.
- The home quota counts files as well as bytes; environments and caches use many files.
- Qwen3.5 and Gemma 4 are vision-language models; the job turns image and video inputs off (`--limit-mm-per-prompt`) so no memory goes to the vision encoder.
- To verify: whether vLLM's default `raw_logprobs` mode reports probabilities before or after the JSON grammar mask. It matters most for the enum fields (type, DIRECT/QUASI); the span-text score (`p_first`) is little affected because the grammar allows almost any token inside a string.
