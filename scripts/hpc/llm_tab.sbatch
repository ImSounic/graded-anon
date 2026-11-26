#!/usr/bin/env bash
# Run the LLM detector on TAB on the UT EEMCS-HPC cluster: start vLLM on one GPU,
# run scripts/run_llm_tab.py against it, stop the server.
#
#   sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B dev_tune
#   sbatch scripts/hpc/llm_tab.sbatch google/gemma-4-12B-it test
#
# One-time setup in the cluster home (see docs/HPC.md):
#   uv in ~/.local/bin; project at ~/projects/ap-nlp with `uv sync` (no extras: no PyTorch,
#   so runs here use --no-bert and WP is added later by replaying on a machine with it);
#   vLLM in its own environment ~/vllm-env; weights in $HF_HOME (default ~/hf_cache).
#SBATCH --job-name=anon-llm
#SBATCH --partition=main  # `students` only admits the students account; main admits all
#SBATCH --gres=gpu:lovelace:1  # L40 or L40S (48 GB): one GPU class for comparable timings
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out  # in the submit directory: Slurm does not create folders

set -euo pipefail
MODEL=${1:?model id, e.g. Qwen/Qwen3.5-9B}
PART=${2:-dev_tune}
shift $(( $# < 2 ? $# : 2 ))
VLLM_ENV=${VLLM_ENV:-$HOME/vllm-env}
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
export HF_HOME=${HF_HOME:-$HOME/hf_cache}
export PATH=$HOME/.local/bin:$PATH

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/runs

"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len 16384 \
  --gpu-memory-utilization 0.90 --seed 0 --max-logprobs 5 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  > "results/runs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

READY=0
for _ in $(seq 1 180); do  # wait up to 15 minutes for the model to load
  if curl -sf "http://localhost:$PORT/health" > /dev/null; then READY=1; break; fi
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; see results/runs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 5
done
[ "$READY" = 1 ] || { echo "vLLM not ready after 15 min; see results/runs/vllm-$SLURM_JOB_ID.log"; exit 1; }

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
uv run python scripts/run_llm_tab.py --model "$MODEL" --part "$PART" \
  --base-url "http://localhost:$PORT/v1" --no-bert "$@"
