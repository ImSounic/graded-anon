#!/usr/bin/env bash
# Build the vLLM and project environments on the head node's local disk and pack each
# into one archive in $HOME/envs. Compute nodes have no internet, and importing from
# an environment on NFS takes ~30 min (thousands of small files), so jobs unpack these
# archives to the same path on the node's /local instead (see llm_tab.sbatch).
#
#   cd ~/projects/ap-nlp && scripts/hpc/build_envs.sh
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
VLLM_VERSION=${VLLM_VERSION:-0.34.0}
LOCAL=/local/$USER/anon                 # same path on head and compute nodes
PY=/usr/bin/python3.12                  # system Python, present on every node
export UV_CACHE_DIR=$LOCAL/uv-cache
mkdir -p "$LOCAL" "$HOME/envs"

rm -rf "$LOCAL/vllm-env"
uv venv -q -p "$PY" "$LOCAL/vllm-env"
uv pip install -q --compile-bytecode -p "$LOCAL/vllm-env" "vllm==$VLLM_VERSION"

rm -rf "$LOCAL/project-env"
UV_PROJECT_ENVIRONMENT="$LOCAL/project-env" uv sync -q --frozen --compile-bytecode -p "$PY"

for env in vllm-env project-env; do
  tar -C "$LOCAL" -cf - "$env" | zstd -q -T0 -3 -f -o "$HOME/envs/$env.tar.zst"
done
uv lock --check -q 2>/dev/null; sha1sum uv.lock | cut -c1-12 > "$HOME/envs/project-env.lock"
ls -la "$HOME/envs"
