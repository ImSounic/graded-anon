#!/usr/bin/env bash
# Run the LLM detector on TAB on the UT EEMCS-HPC cluster: start vLLM on one GPU,
# run scripts/run_llm_tab.py against it, stop the server.
#
#   sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B dev_tune
#   sbatch scripts/hpc/llm_tab.sbatch google/gemma-4-12B-it test
#
# NOT YET TESTED ON THE CLUSTER. Before the first run, check on the cluster:
#   - the partition name (sinfo) and whether --gres=gpu:1 is how GPUs are requested;
#   - vLLM installed in its own environment, e.g.  uv venv ~/vllm-env && uv pip install -p ~/vllm-env vllm
#   - HF_HOME points to a disk with room for the weights (about 18-24 GB per model).
#SBATCH --job-name=anon-llm
#SBATCH --partition=students
#SBATCH --gres=gpu:1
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

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/runs

"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len 16384 \
  --gpu-memory-utilization 0.90 --seed 0 --max-logprobs 5 \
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
  --base-url "http://localhost:$PORT/v1" "$@"
