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
