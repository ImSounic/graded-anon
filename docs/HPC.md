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
rsync -az --exclude .venv --exclude data/raw --exclude results ./ hpc:projects/ap-nlp/
```

Do not add `--delete`: results that exist only on the cluster would be removed. The folders under
`results/levels/` that a job reads go up separately, for example:

```bash
rsync -azR --ignore-existing results/levels/dialogpii_gliner_presidio_union_clean hpc:projects/ap-nlp/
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

### The attackers on SynthPAI and RAT-Bench (RQ2)

One job per model runs the original text and L1-L3 (DECISIONS 2026-12-27):

```bash
hf download openai/gpt-oss-20b --exclude "original/*" --exclude "metal/*"   # ~13 GB, head node
hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"         # ~16 GB, needs Meta's approval
export ANON_SCRIPT=run_attack_synthpai.py ANON_LEVELS=results/levels/synthpai_gliner_t0.3
sbatch --time=01:45:00 scripts/hpc/llm_tab.sbatch openai/gpt-oss-20b all --prompt v2 --max-output-tokens 8192 --reasoning-effort low
sbatch --time=03:30:00 scripts/hpc/llm_tab.sbatch meta-llama/Llama-3.1-8B-Instruct all --prompt v2 --max-output-tokens 8192 --require-all
unset ANON_SCRIPT ANON_LEVELS   # or the next detector job runs the attack script
```

For RAT-Bench, set `ANON_SCRIPT=run_attack_ratbench.py`, `--prompt ratbench_v2` and
`ANON_LEVELS=results/levels/ratbench_gliner_presidio_union_nogen` (DECISIONS 2026-12-26). The level
files are not in git; `docs` in a run's `scores.json` says which ones it read.

`--require-all` makes the answer hold every attribute. Llama-3.1-8B needs it: with compact JSON it
otherwise answers with an empty list for everyone.

For one level, give it instead of `all`; L1-L3 then also need `--docs <folder>/<level>/docs.jsonl`.
gpt-oss reasons before it answers and the limit covers both, so 1,024 tokens is too few. At its
default effort it can repeat itself until the limit, so use `--reasoning-effort low`. A replay or
resume needs the same prompt, limit, effort, temperature and `--require-all`. Download without `--revision`: a
pinned download leaves no `refs/main`, and the offline compute nodes then cannot find the model.

### L2 for the thematic coding (DialogPII)

Copy the cleaned spans and the English dialogs up first, then:

```bash
ANON_SCRIPT=apply_levels_corpus.py sbatch --time=01:15:00 scripts/hpc/llm_tab.sbatch \
    Qwen/Qwen3.5-9B dialogpii --spans gliner_presidio_union_clean --levels L2
```

The texts end up in `results/levels/dialogpii_gliner_presidio_union_clean/L2/`.

### The AI coders (RQ2, usefulness)

Only once the codebook is frozen (`docs/codebook.md`). `all` runs the ten practice transcripts and
then the thirty of the study; `practice` without `--levels` only tries a model:

```bash
export ANON_SCRIPT=run_ai_coding.py LV=results/levels/dialogpii_gliner_presidio_union_clean
sbatch scripts/hpc/llm_tab.sbatch meta-llama/Llama-3.1-8B-Instruct all --levels $LV
sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B all --levels $LV
sbatch scripts/hpc/llm_tab.sbatch openai/gpt-oss-20b all --levels $LV --reasoning-effort low --max-output-tokens 8192
unset ANON_SCRIPT LV
```

Submit a job again to continue a run that stopped. Then copy the outputs and the L2 texts back;
the analysis checks that people and models had the same texts:

```bash
rsync -az hpc:projects/ap-nlp/results/coding/ results/coding/
L2=results/levels/dialogpii_gliner_presidio_union_clean/L2 && rsync -az hpc:projects/ap-nlp/$L2/ $L2/
```

`scripts/ai_coding_agreement.py results/coding/practice_* --practice` then decides which models take
part; the main analysis refuses to run before that, or with other models.

## Notes

- Jobs go to partition `dmb` (Sounic's research-group account). `students` only admits the Slurm account `students` and `main` had multi-day queues. The job asks for one Lovelace GPU (L40 or L40S, 48 GB) so all reported timings come from one GPU class; smoke tests can override with `--gres=gpu:1 --constraint="l40|l40s|a40|rtx6000pro"`.
- On `dmb`, batch jobs that request no GPU are killed at start (exit signal 53); `srun` without a GPU works.
- The home quota counts files as well as bytes; environments and caches use many files.
- Qwen3.5 and Gemma 4 are vision-language models; the job turns image and video inputs off (`--limit-mm-per-prompt`) so no memory goes to the vision encoder.
- To verify: whether vLLM's default `raw_logprobs` mode reports probabilities before or after the JSON grammar mask. It matters most for the enum fields (type, DIRECT/QUASI); the span-text score (`p_first`) is little affected because the grammar allows almost any token inside a string.
