"""AI coders for the thematic coding of DialogPII (RQ2, usefulness).

A model codes one participant turn per request. It gets what a person gets on the coding
page: the codebook, the conversation so far and the turn. It is not told whether the text
is anonymised. The rules and code definitions are taken word for word from
docs/codebook.md. People also get a worked example and discuss a pilot; the models do not.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from anon.coding import PARTICIPANT, turns
from anon.llm.client import ChatClient

PROMPTS = Path(__file__).resolve().parent / "llm" / "prompts"


def codebook_excerpt(codebook: str) -> str:
    """The coding rules 1 to 5 and every code definition, unchanged.

    Rules 6 and 7 are about the sheet and working alone, and mean nothing to a model.
    """
    rules = re.search(r"^## How to code\n(.*?)^6\. ", codebook, re.MULTILINE | re.DOTALL)
    codes = re.search(r"^## Codes\n.*?(?=^## )", codebook, re.MULTILINE | re.DOTALL)
    if not rules or not codes or not re.search(r"^5\. ", rules[1], re.MULTILINE):
        raise ValueError("the codebook has no rules 1 to 6 or no codes section")
    return f"## How to code\n{rules[1].rstrip()}\n\n{codes[0].rstrip()}"


def build_schema(codes: list[str]) -> dict:
    """True or false for every code, so that no code can be skipped."""
    return {"type": "object", "additionalProperties": False, "required": list(codes),
            "properties": {c: {"type": "boolean"} for c in codes}}


def requests(text: str) -> dict[int, str]:
    """Participant turn number -> the message that asks for its codes."""
    rows = turns(text)
    out = {}
    for n, (speaker, said) in enumerate(rows, start=1):
        if speaker == PARTICIPANT:
            before = "\n".join(f"{'Participant' if who == PARTICIPANT else 'Interviewer'}: {t}"
                               for who, t in rows[:n - 1]) or "(this is the first turn)"
            out[n] = f"Conversation so far:\n\n{before}\n\nCode this participant turn:\n\n{said}"
    return out


def parse(content: str, codes: list[str]) -> list[str] | None:
    """The codes set to true, or None for an answer that is cut off or incomplete."""
    try:
        answer = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict) or not all(isinstance(answer.get(c), bool) for c in codes):
        return None
    return [c for c in codes if answer[c]]


class AICoder:
    def __init__(self, model: str, codebook: str, codes: list[str], base_url: str | None = None,
                 prompt_version: str = "v1", max_output_tokens: int = 4096,
                 reasoning_effort: str | None = None, cache: dict[str, dict] | None = None):
        template = (PROMPTS / f"coding_{prompt_version}.txt").read_text(encoding="utf-8").strip()
        self.system_prompt = template.replace("{codebook}", codebook_excerpt(codebook))
        self.model = model
        self.codes = codes
        self.schema = build_schema(codes)
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.cache = cache or {}
        self.client = ChatClient(model, base_url) if base_url else ChatClient(model)
        self.name = f"{model.split('/')[-1]}_{prompt_version}"
        if reasoning_effort:
            self.name += f"_{reasoning_effort}"

    def _key(self, messages: list[dict]) -> str:
        return hashlib.sha1(json.dumps([self.model, self.schema, self.max_output_tokens,
                                        self.reasoning_effort, messages]).encode()).hexdigest()

    def code(self, message: str) -> dict:
        """The saved or new answer to one request, with its key."""
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": message}]
        key = self._key(messages)
        if key not in self.cache:
            r = self.client.chat(messages, self.schema, max_tokens=self.max_output_tokens,
                                 reasoning_effort=self.reasoning_effort)
            self.cache[key] = {"key": key, "model": r.model, "content": r.content,
                               "finish_reason": r.finish_reason, "seconds": r.seconds,
                               "usage": r.usage, "reasoning": r.reasoning}
        return self.cache[key]
