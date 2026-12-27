"""Minimal client for an OpenAI-compatible chat endpoint (llama.cpp's llama-server
locally, vLLM on the HPC cluster).

Every request asks for JSON constrained by a schema and for the log-probability of each
generated token, which the detector turns into span confidences. Thinking mode is
switched off through the chat template.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

DEFAULT_BASE_URL = os.environ.get("ANON_LLM_BASE_URL", "http://localhost:8080/v1")


@dataclass
class ChatResult:
    content: str
    tokens: list[tuple[str, float]]  # (token text, log-probability) in generation order
    finish_reason: str
    model: str
    seconds: float
    usage: dict
    reasoning: str = ""  # what a reasoning model wrote before its answer


class ChatClient:
    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 600.0,
                 retries: int = 5):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self.http = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], schema: dict, max_tokens: int = 2048,
             temperature: float = 0.0, seed: int = 0,
             reasoning_effort: str | None = None) -> ChatResult:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": 1,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            },
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if reasoning_effort:  # only for models that take one (gpt-oss: low, medium, high)
            body["reasoning_effort"] = reasoning_effort
        last_error = None
        for attempt in range(self.retries):
            started = time.perf_counter()
            try:
                r = self.http.post(f"{self.base_url}/chat/completions", json=body)
                r.raise_for_status()
            except httpx.HTTPError as e:
                last_error = e
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    # The server refused the request itself (too long for the context,
                    # bad schema). Retrying cannot help and costs 75 s of backoff.
                    detail = getattr(e.response, "text", "")[:300]
                    raise RuntimeError(f"chat request refused with {status}: {detail}") from e
                time.sleep(5 * 2 ** attempt)  # 5, 10, 20, 40 s: rides out a server restart
                continue
            data = r.json()
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            logprobs = (choice.get("logprobs") or {}).get("content") or []
            return ChatResult(
                content=content,
                tokens=[(t["token"], float(t["logprob"])) for t in logprobs],
                finish_reason=choice.get("finish_reason", ""),
                model=data.get("model", self.model),
                seconds=time.perf_counter() - started,
                usage=data.get("usage", {}),
                reasoning=choice["message"].get("reasoning") or "",
            )
        raise RuntimeError(f"chat request failed after {self.retries} attempts: {last_error}")
