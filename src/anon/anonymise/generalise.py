"""LLM generaliser for level L2: a truthful, less specific description of each detail.

The distinct quasi identifiers of a document are sent in batches. Each comes with its type
and the text around its first occurrence, with the detail marked ⟦like this⟧, so the model
can make the description fit the sentence. The model answers under a JSON schema with one
description per numbered detail. Missing or unusable answers come back as None, and the
level code then removes that detail instead (see `levels.safe_generalisation`).

Like the detector, every response is kept (`records`) and a cache of earlier records can be
replayed without a server.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from anon.anonymise.levels import GeneraliseRequest
from anon.llm.client import ChatClient

PROMPT_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"
TEMPERATURE = 0.0

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "general": {"type": "string"},
                },
                "required": ["id", "general"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def load_prompt(version: str) -> str:
    return (PROMPT_DIR / f"generalise_{version}.txt").read_text(encoding="utf-8").strip()


def build_messages(system_prompt: str, batch: list[GeneraliseRequest]) -> list[dict]:
    lines = [f"{i}. [{r.label}] {r.text}\n   in: {r.context}" for i, r in enumerate(batch, 1)]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Details:\n\n" + "\n\n".join(lines)},
    ]


def parse_answers(content: str, n: int) -> list[str | None]:
    """Description per detail 1..n; None for a missing, repeated or non-string answer."""
    try:
        items = json.loads(content)["items"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return [None] * n
    answers: list[str | None] = [None] * n
    seen: set[int] = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        i, general = item.get("id"), item.get("general")
        if not isinstance(i, int) or isinstance(i, bool) or not 1 <= i <= n:
            continue
        if i in seen:  # two answers for one detail: trust neither
            answers[i - 1] = None
            continue
        seen.add(i)
        answers[i - 1] = general if isinstance(general, str) else None
    return answers


class LlmGeneraliser:
    def __init__(self, model: str, base_url: str | None = None, prompt_version: str = "v1",
                 batch_size: int = 20, max_output_tokens: int = 2048,
                 cache: dict[str, dict] | None = None, offline: bool = False):
        self.model = model
        self.client = ChatClient(model, base_url) if base_url else ChatClient(model)
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)
        self.batch_size = batch_size
        self.max_output_tokens = max_output_tokens
        self.cache = cache or {}
        self.offline = offline  # replay only: a batch missing from the cache is an error
        self.records: list[dict] = []
        self.name = f"gen_{model.split('/')[-1]}_{prompt_version}"

    def _ask(self, messages: list[dict]) -> dict:
        key = hashlib.sha1(json.dumps([self.model, self.prompt_version, SCHEMA,
                                       self.max_output_tokens, TEMPERATURE,
                                       messages]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.offline:
            raise KeyError("batch not in the replay cache; settings differ from the saved run")
        result = self.client.chat(messages, SCHEMA, max_tokens=self.max_output_tokens,
                                  temperature=TEMPERATURE)
        record = {"key": key, "model": result.model, "prompt": self.prompt_version,
                  "content": result.content, "finish_reason": result.finish_reason,
                  "seconds": result.seconds, "usage": result.usage}
        self.cache[key] = record
        return record

    def __call__(self, requests: list[GeneraliseRequest], doc_id: str = "") -> list[str | None]:
        answers: list[str | None] = []
        for i in range(0, len(requests), self.batch_size):
            batch = requests[i:i + self.batch_size]
            record = self._ask(build_messages(self.system_prompt, batch))
            got = parse_answers(record["content"], len(batch))
            self.records.append(dict(record, doc_id=doc_id, n_requests=len(batch),
                                     n_answered=sum(a is not None for a in got)))
            answers += got
        return answers
