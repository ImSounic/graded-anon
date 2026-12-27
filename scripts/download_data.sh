#!/usr/bin/env bash
# Download the public datasets into data/raw (not committed; see .gitignore).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw

# TAB (MIT licence): corpus JSON files and the official evaluation.py
if [ ! -d data/raw/tab ]; then
  git clone --depth 1 https://github.com/NorskRegnesentral/text-anonymization-benchmark data/raw/tab
fi
echo "TAB ready in data/raw/tab"

# DialogPII (CC BY 4.0): synthetic dialogs with per-turn PII offsets, 11 languages
if [ ! -d data/raw/dialogpii ]; then
  curl -L -o /tmp/DialogPII.zip \
    "https://zenodo.org/records/20863452/files/DialogPII.zip?download=1"
  mkdir -p data/raw/dialogpii
  unzip -q /tmp/DialogPII.zip -d data/raw/dialogpii
  rm /tmp/DialogPII.zip
fi
echo "DialogPII ready in data/raw/dialogpii"

# SynthPAI (CC BY-NC-SA 4.0) and RAT-Bench (MIT), both from the Hugging Face hub
for spec in "RobinSta/SynthPAI:synthpai" "imperial-cpg/rat-bench:rat-bench"; do
  repo="${spec%%:*}"; dir="${spec##*:}"
  if [ ! -d "data/raw/$dir" ]; then
    uv run --with huggingface-hub python -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], repo_type='dataset', local_dir=sys.argv[2])
" "$repo" "data/raw/$dir"
  fi
  echo "$repo ready in data/raw/$dir"
done
