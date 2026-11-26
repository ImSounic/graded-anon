# Open-weight LLM shortlist (draft)

Drafted 2026-11-18. Scope: local, offline models for (1) detecting direct and indirect identifiers in English text, (2) rewriting/generalising them for anonymisation levels L1–L3, and (3) acting as an offline attacker or judge in the privacy evaluation.

`[v]` = checked on the official Hugging Face model card on 2026-11-18. `[u]` = from secondary sources or memory; check before citing. Memory figures are rough estimates for 4-bit (Q4) quantisation with ~8K context: about 0.6 GB per billion parameters plus 1–2 GB.

## Selection rules

- **Licence**: prefer Apache 2.0 or MIT, so results and fine-tunes can be shared without strings.
- **Size**: 4–14B dense, or a small-active MoE, so it runs on a 16 GB laptop or one 12–24 GB GPU via Ollama, llama.cpp or vLLM.
- **Structured output**: must reliably return JSON (constrained decoding through llama.cpp grammars, vLLM structured outputs or Ollama `format`).
- **Different families for different roles**: the attacker and judge must come from a different model family than the anonymiser, otherwise they share blind spots (circularity risk noted in the research report).
- **Comparability**: include at least one model used in prior work (Llama-3.1-8B in RAT-Bench and Staab et al.) so our numbers can be compared with published ones.

## Shortlist

| Model | Size | Licence | Context | Role in project | Approx. memory (Q4) | Status |
|---|---|---|---|---|---|---|
| **Qwen3.5-9B** | 9B dense | Apache 2.0 [v] | 262K [v] | Main detector and rewriter | ~6–7 GB | Released Feb 2026 [v]; thinking mode on by default, can be switched off [v]; 201 languages [v] |
| **Gemma 4 12B-it** | 12B dense | Apache 2.0 [v] | 256K [v] | Second detector, or attacker | ~8–9 GB | Configurable thinking mode [v]; native tool use [v]; no JSON mode mentioned on card [v] |
| **Ministral 3 8B Instruct (2512)** | ~9B dense | Apache 2.0 [v] | 256K [v] | Third detector family | ~6–7 GB (card: FP8 ~12 GB) [v] | "Native function calling and JSON outputting" per card [v] |
| **gpt-oss-20b** | 21B total, 3.6B active (MoE) | Apache 2.0 [v] | [u] | Attacker / judge (strong reasoning, different family) | Runs in 16 GB (MXFP4) [v] | Released Aug 2025 [v]; reasoning effort low/medium/high [v]; structured outputs supported [v] |
| **Llama-3.1-8B-Instruct** | 8B dense | Llama 3.1 Community License [u] | 128K [u] | Reference baseline for comparison with RAT-Bench / Staab et al. | ~5–6 GB | Older (2024) but needed for comparability |
| **OLMo-3-7B-Instruct** | 7B dense | Apache 2.0 [v] | [u] | Optional: fully open training data allows a memorisation/contamination check on TAB (ECHR) | ~5 GB | Pre-training data Dolma 3, post-training data linked [v] |
| **Phi-4** | 14B dense | MIT [v] | **16K** [v] | Optional | ~9 GB | Dec 2024 [v]; short context may truncate the longest TAB documents |

### Smaller options (fast iteration, weak hardware)

- **Qwen3.5-4B** (dense, Apache 2.0 family [v for 9B; u for 4B])
- **Gemma 4 E4B-it** (8B total, ~4B effective [v])
- **Ministral 3 3B Instruct** [v exists; licence u]

### Larger options (only if the UT cluster or SURF gives GPU access)

- Qwen3.5-27B / Qwen3.6-27B (dense) [v exists]
- Qwen3.6-35B-A3B (MoE, ~3B active) [v exists]
- Gemma 4 31B (dense) and 26B-A4B (MoE) [v exists]

Use one of these only as an upper-bound check ("does scale fix indirect identifiers?"), not as the main system.

### Non-generative baselines (not LLMs, but same comparison table)

- **GLiNER / GLiNER2-PII**: small zero-shot span tagger (~0.3B) [research report].
- **OpenAI Privacy Filter**: open-weight PII token classifier, ~1.5B MoE, Apache 2.0 [u]; reported 96.0 F1 on ai4privacy 300k [u, secondary].
- **Microsoft Presidio**: rules + spaCy NER.

## Proposed role assignment (draft)

| Role | Model(s) | Why |
|---|---|---|
| Detector (RQ1) | Qwen3.5-9B, Gemma 4 12B, Ministral 3 8B, Llama-3.1-8B | Three current families + one literature baseline, all ≤ 12B |
| Hybrid component (RQ1) | Best detector from above + GLiNER/Presidio | Decided after TAB dev results |
| Rewriter for L2 generalisation (RQ2) | Best detector model | Keeps the pipeline to one LLM |
| Attacker (RQ2 privacy) | gpt-oss-20b | Different family from the Qwen/Gemma/Mistral anonymisers; strong reasoning; fits 16 GB |
| Utility judge (RQ2) | Whichever of Gemma 4 / gpt-oss is not the anonymiser, plus a small human check | Avoids self-grading |

## Open questions

1. Which hardware do we actually have (laptop GPUs, UT EEMCS cluster, BMS Lab local AI cluster)? This decides whether the 27–31B options are in play.
2. Thinking mode on or off for detection? It raises cost and can break JSON output; test both on TAB dev and pick one.
3. Run every model through one runtime (llama.cpp/Ollama for laptops, vLLM for a GPU server) so speed and memory numbers are comparable.

## Sources

- Qwen3.5-9B model card: https://huggingface.co/Qwen/Qwen3.5-9B
- Qwen3.5 collection: https://huggingface.co/collections/Qwen/qwen35
- Gemma 4 12B-it model card: https://huggingface.co/google/gemma-4-12B-it
- Gemma 4 collection: https://huggingface.co/collections/google/gemma-4
- Ministral 3 8B Instruct model card: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512
- Ministral 3 collection: https://huggingface.co/collections/mistralai/ministral-3
- gpt-oss-20b model card: https://huggingface.co/openai/gpt-oss-20b
- Phi-4 model card: https://huggingface.co/microsoft/phi-4
- OLMo-3-7B-Instruct model card: https://huggingface.co/allenai/Olmo-3-7B-Instruct
- Secondary overviews (not relied on for facts): https://huggingface.co/blog/daya-shankar/open-source-llm-models-to-run-locally ; https://www.tonic.ai/blog/benchmarking-openai-privacy-filter-pii-detection
