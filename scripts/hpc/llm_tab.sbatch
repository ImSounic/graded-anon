#!/usr/bin/env bash
# Run the LLM detector on TAB on the UT EEMCS-HPC cluster: start vLLM on one GPU,
# run scripts/run_llm_tab.py against it, stop the server.
#
#   sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B dev_tune
#   sbatch scripts/hpc/llm_tab.sbatch google/gemma-4-12B-it test
#
# One-time setup (see docs/HPC.md): weights in $HF_HOME (default ~/hf_cache), and the two
# environment archives in ~/envs built by scripts/hpc/build_envs.sh on the head node.
# Compute nodes have no internet and importing from NFS is very slow, so each job unpacks
# the archives to the node's local disk (kept there for later jobs on the same node).
# The project env has no PyTorch, so runs here use --no-bert; WP is added by replaying.
#SBATCH --job-name=anon-llm
#SBATCH --partition=dmb  # see DECISIONS 2026-11-27; `students` only admits the students account
#SBATCH --gres=gpu:lovelace:1  # L40 or L40S (48 GB): one GPU class for comparable timings
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out  # in the submit directory: Slurm does not create folders

set -euo pipefail
MODEL=${1:?model id, e.g. Qwen/Qwen3.5-9B}
PART=${2:-dev_tune}
shift $(( $# < 2 ? $# : 2 ))
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
export HF_HOME=${HF_HOME:-$HOME/hf_cache}
export PATH=$HOME/.local/bin:$PATH
# Compute nodes may have no internet: use only the weights already in $HF_HOME
# (download them on the head node first). UTF-8 so vLLM's log banner does not crash logging.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8

# vLLM writes the date into gpt-oss's system prompt; fix it so runs on different days match.
export VLLM_SYSTEM_START_DATE=2026-12-27

cd "${SLURM_SUBMIT_DIR:-.}"
if [ "$PART" = all ]; then  # fail now, not after the model has loaded
  for L in L1 L2 L3; do
    F=${ANON_LEVELS:?set it for level all}/$L/docs.jsonl
    [ -s "$F" ] || { echo "missing or empty: $F (level files are not in git)"; exit 1; }
  done
fi
mkdir -p results/runs
echo "node $(hostname), job $SLURM_JOB_ID, model $MODEL, part $PART"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

LOCAL=/local/$USER/anon  # must match build_envs.sh: the environments contain this path
mkdir -p "$LOCAL"
unpack() {  # unpack $HOME/envs/$1.tar.zst unless this node already has that version
  local src=$HOME/envs/$1.tar.zst stamp=$LOCAL/$1.stamp
  if [ ! -f "$stamp" ] || [ "$src" -nt "$stamp" ]; then
    rm -rf "${LOCAL:?}/$1" && zstd -dc "$src" | tar -C "$LOCAL" -xf - && touch "$stamp"
  fi
}
( flock 9; unpack vllm-env; unpack project-env ) 9> "$LOCAL/.unpack.lock"
echo "environments ready after $SECONDS s"

# Vision-language models: keep the image and video encoders off. gpt-oss is text only.
SERVE=()
[[ "$MODEL" == */gpt-oss-* ]] || SERVE=(--limit-mm-per-prompt '{"image": 0, "video": 0}')
# The attackers' and AI coders' JSON is compact: with free whitespace Llama-3.1-8B wrote blanks until the token
# limit for 8 of 300 people. Not for the detector, whose settings are frozen (DECISIONS 2026-12-09).
[[ "${ANON_SCRIPT:-}" == run_attack_* || "${ANON_SCRIPT:-}" == run_ai_coding.py ]] && SERVE+=(--structured-outputs-config
  '{"backend": "xgrammar", "disable_any_whitespace": true}')
"$LOCAL/vllm-env/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len 16384 \
  --gpu-memory-utilization 0.90 --seed 0 --max-logprobs 5 ${SERVE[@]+"${SERVE[@]}"} \
  > "results/runs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

READY=0
for _ in $(seq 1 360); do  # up to 30 min: the first start also compiles kernels
  if curl -sf "http://localhost:$PORT/health" > /dev/null; then READY=1; break; fi
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; see results/runs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 5
done
[ "$READY" = 1 ] || { echo "vLLM not ready after 30 min; see results/runs/vllm-$SLURM_JOB_ID.log"; exit 1; }
echo "vLLM ready after $SECONDS s"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
# ANON_SCRIPT picks another script that takes --model/--part/--base-url, e.g.
#   ANON_SCRIPT=apply_levels.py sbatch scripts/hpc/llm_tab.sbatch Qwen/Qwen3.5-9B dev_tune --levels L2
# The attack scripts take a level where the others take a part:
#   ANON_SCRIPT=run_attack_synthpai.py sbatch scripts/hpc/llm_tab.sbatch openai/gpt-oss-20b original
# With level "all" and ANON_LEVELS=<folder holding L1/, L2/ and L3/> they run all four levels:
#   ANON_LEVELS=results/levels/synthpai_gliner_t0.3 ANON_SCRIPT=run_attack_synthpai.py \
#     sbatch scripts/hpc/llm_tab.sbatch openai/gpt-oss-20b all --prompt v2
SCRIPT=${ANON_SCRIPT:-run_llm_tab.py}
EXTRA=()
[ "$SCRIPT" = run_llm_tab.py ] && EXTRA=(--no-bert)
PART_FLAG=--part
[[ "$SCRIPT" == run_attack_* ]] && PART_FLAG=--level
run() {
  "$LOCAL/project-env/bin/python" "scripts/$SCRIPT" --model "$MODEL" "$PART_FLAG" "$@" \
    --base-url "http://localhost:$PORT/v1" ${EXTRA[@]+"${EXTRA[@]}"}
}
if [[ "$SCRIPT" == run_attack_* && "$PART" == all ]]; then
  FAILED=0  # one level failing must not cost the others
  run original "$@" || FAILED=1
  for L in L1 L2 L3; do run "$L" --docs "$ANON_LEVELS/$L/docs.jsonl" "$@" || FAILED=1; done
  exit $FAILED
fi
run "$PART" "$@"
