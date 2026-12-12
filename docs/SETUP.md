# Setting up the repo

Written for Windows, because that is where the traps are. Linux and macOS are at the
bottom and take about five minutes.

Nothing here needs the cluster. Only *new* LLM runs need a GPU, and a laptop GPU is enough
for development-sized runs.

## 1. Install uv

[uv](https://docs.astral.sh/uv/) manages the Python version and the environment. Python
3.12 is pinned in `.python-version`; uv fetches it for you.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

It installs to `%USERPROFILE%\.local\bin`. **A shell that was already open will not see it.**
Open a new PowerShell window, or prepend it for the current one:

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
```

## 2. Clone

```powershell
git clone https://github.com/ImSounic/graded-anon.git
cd graded-anon
```

## 3. Keep the environment out of OneDrive

Skip this if the repo is not inside a OneDrive folder.

The environment is about 5 GB of files that change constantly. Inside OneDrive it is
uploaded continuously, and OneDrive's file locking makes installs fail at random. Put it
elsewhere and point a junction at it:

```powershell
mkdir "$env:USERPROFILE\dev\venvs\graded-anon"
cmd /c mklink /J .venv "$env:USERPROFILE\dev\venvs\graded-anon"
```

Everything afterwards behaves as if `.venv` were a normal folder.

## 4. Install the dependencies

```powershell
uv sync --extra bert --extra baselines
```

`bert` brings PyTorch, needed for TAB's weighted precision. `baselines` brings spaCy's
RoBERTa model and GLiNER. Add `--extra gui` if you want the local GUI. The first run
downloads a few GB and takes a while.

## 5. Get the data

`scripts/download_data.sh` needs bash. If you have Git Bash, `bash scripts/download_data.sh`
is the whole step. Otherwise do the four by hand into `data/raw/`:

```powershell
git clone --depth 1 https://github.com/NorskRegnesentral/text-anonymization-benchmark data/raw/tab
```

DialogPII is a zip from Zenodo record 20863452, unpacked into `data/raw/dialogpii`.
SynthPAI and RAT-Bench come from the Hugging Face hub:

```powershell
uv run --with huggingface-hub python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='RobinSta/SynthPAI', repo_type='dataset', local_dir='data/raw/synthpai')"
uv run --with huggingface-hub python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='imperial-cpg/rat-bench', repo_type='dataset', local_dir='data/raw/rat-bench')"
```

TAB alone is enough to run the baselines and the routing. The other three are for the
cross-corpus work and the attacker.

## 6. Get the saved outputs

Detector spans (`results/runs/`) and anonymised texts (`results/levels/`) are gitignored
because they are large. Ask Sounic for the outputs zip and unpack it in the repo root. With
it you can replay L2 and rerun the routing without a GPU.

Attack results are small enough to be committed, so `results/attacks/` is already there.

## 7. Check it works

```powershell
uv run pytest -q
uv run python scripts/run_baseline_tab.py presidio_default --split dev_tune --limit 5 --no-bert
```

## 8. A local LLM server, for new LLM runs

Needed for the LLM detector, for L2, and for the attacker. Not needed for L1, L3, the
non-LLM baselines, or scoring.

Download a CUDA build of llama.cpp from the
[releases page](https://github.com/ggml-org/llama.cpp/releases) — you need **two** zips, the
binaries (`llama-<build>-bin-win-cuda-<ver>-x64.zip`) and the matching CUDA runtime
(`cudart-llama-bin-win-cuda-<ver>-x64.zip`) — and unpack both into the same folder, for
example `%USERPROFILE%\dev\llama`. Match the CUDA version to your driver; `nvidia-smi` shows it.

```powershell
C:\Users\<you>\dev\llama\llama-server.exe -hf bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:IQ4_XS --port 8080 -c 8192 -ngl 99 --jinja --cache-ram 0
```

`-ngl` is how many layers go on the GPU. 99 means all of them and works for an 8B model on
6 GB. A 9B at Q4 does not fit alongside a context window, so use `-ngl 24` and raise it
until it stops fitting.

**`--cache-ram 0` is not optional for long runs.** See the traps below.

## Traps

**`--cache-ram 0`.** llama.cpp keeps a prompt cache in host RAM that grows as it serves
distinct prompts. After a few hundred requests it fails to allocate and the server dies with
a CUDA out-of-memory, taking your run with it. This killed a 300-author attack at 78%.
Disabling the cache is the only thing that fixes it; `--no-cache-prompt`, `--parallel 1` and
changing the context or batch size do not.

**Encoding.** Every file read and write in this repo states `encoding="utf-8"`, because
Windows defaults to cp1252. If you add a file operation without it, the generaliser prompt's
bracket characters get mangled, its hash changes, and every L2 replay silently misses the
cache. `.gitattributes` handles line endings; without it `Path.write_text` emits CRLF and
every generated file shows as fully changed in git.

**`uv sync` failing with "Access is denied (os error 5)".** It is trying to replace the
project's own `dist-info` folder inside the venv while something still holds it, usually
Defender or OneDrive. Close other shells and editors on the project, or sidestep it:
`uv pip install <package>` plus `uv run --no-sync`.

**Git refusing to commit.** If deletion is blocked in the folder, git cannot remove its own
`.lock` files and leaves the repo wedged. Check nothing is holding the folder open.

**Speed.** Defender scanning a OneDrive folder can make a run take five times longer than it
should. Excluding the repo folder from real-time scanning is worth doing if runs feel absurd.

## Linux and macOS

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/ImSounic/graded-anon.git && cd graded-anon
uv sync --extra bert --extra baselines
scripts/download_data.sh
uv run pytest -q
```

For a local server on Arch: `sudo pacman -S llama-cpp ggml-cuda`, then the same
`llama-server` command as above.
