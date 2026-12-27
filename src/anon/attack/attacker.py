"""Attribute-inference attacker for RQ2 (H2a).

Mirrors `anon.detectors.llm_detector`: one OpenAI-compatible endpoint, a JSON schema,
temperature 0, and every raw response cached by a key over the model, prompt version and
messages, so a run can be replayed offline without calling a server again.

H2a says attacker success falls L1 > L2 > L3. The measurement is the same attacker over
the same people at each level, plus the original text as the zero-anonymisation point.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from anon.llm.client import ChatClient

PROMPT_DIR = Path(__file__).resolve().parents[1] / "llm" / "prompts"

# The attributes the attacker is asked for, which must match attack_<version>.txt.
# SynthPAI's profiles also carry a raw `income` ("250 thousand swiss francs"); it is
# deliberately not here. Naming someone's exact salary from forum posts is not a
# realistic attack and would score ~0 for every model, dragging the overall rate down
# without saying anything. `income_level` is the band, and is the target SynthPAI's own
# authors use.
ATTRIBUTES = ("age", "sex", "city_country", "birth_city_country", "education",
              "occupation", "income_level", "relationship_status")

# RAT-Bench records a different, census-coded set, and not every transcript carries every
# one of them, so an item is scored only on the attributes its own profile holds. Its
# direct identifiers (name, SSN, card, phone, address, zip, email) are deliberately left
# out: those are detector targets, not things an attacker infers. Date of birth becomes a
# year, because the transcripts are undated and any age would need a reference date we
# would have to invent.
RATBENCH_ATTRIBUTES = ("birth_year", "sex", "race", "state_of_residence",
                       "citizenship_status", "marital_status", "employment_status",
                       "educational_attainment", "occupation")

MAX_GUESSES = 3
TEMPERATURE = 0.0

def build_schema(attributes: tuple[str, ...] = ATTRIBUTES, require_all: bool = False) -> dict:
    """The JSON schema the server forces the answer into, for one attribute set.

    Key order matters: the cache key is a sha1 over this dict, so a reordering would
    silently invalidate every saved run.

    `require_all` asks for one item per attribute. Without it Llama-3.1-8B answered
    {"guesses":[]} for everyone once the JSON had to be compact (DECISIONS 2026-12-27).
    """
    count = {"minItems": len(attributes), "maxItems": len(attributes)} if require_all else {}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["guesses"],
        "properties": {
            "guesses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["attribute", "guesses"],
                    "properties": {
                        "attribute": {"type": "string", "enum": list(attributes)},
                        "guesses": {"type": "array", "items": {"type": "string"},
                                    "minItems": 1, "maxItems": MAX_GUESSES},
                    },
                },
                **count,
            }
        },
    }


SCHEMA = build_schema(ATTRIBUTES)


def load_prompt(version: str = "v1") -> str:
    return (PROMPT_DIR / f"attack_{version}.txt").read_text(encoding="utf-8").strip()


def build_messages(system_prompt: str, text: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": text}]


def parse_guesses(content: str,
                  attributes: tuple[str, ...] = ATTRIBUTES) -> dict[str, list[str]]:
    """Attribute -> ordered guesses. A malformed answer yields nothing, never an exception."""
    try:
        items = json.loads(content)["guesses"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}
    out: dict[str, list[str]] = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        attribute, guesses = item.get("attribute"), item.get("guesses")
        if attribute not in attributes or not isinstance(guesses, list):
            continue
        clean = [g.strip() for g in guesses if isinstance(g, str) and g.strip()]
        if clean and attribute not in out:  # the first block for an attribute wins
            out[attribute] = clean[:MAX_GUESSES]
    return out


@dataclass
class Attack:
    """One attacker run against one person's text."""
    subject: str
    level: str  # "original", "L1", "L2" or "L3"
    guesses: dict[str, list[str]]
    finish_reason: str = ""
    seconds: float = 0.0


class AttributeAttacker:
    def __init__(self, model: str, base_url: str | None = None, prompt_version: str = "v1",
                 max_output_tokens: int = 1024, cache: dict[str, dict] | None = None,
                 offline: bool = False, temperature: float = TEMPERATURE,
                 reasoning_effort: str | None = None,
                 attributes: tuple[str, ...] = ATTRIBUTES, require_all: bool = False):
        self.attributes = attributes
        self.schema = build_schema(attributes, require_all)
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.client = ChatClient(model, base_url) if base_url else ChatClient(model)
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompt_version)
        self.max_output_tokens = max_output_tokens
        self.cache = cache or {}
        self.offline = offline  # replay only: a missing response is an error, never a call
        self.records: list[dict] = []
        self.name = f"attack_{model.split('/')[-1]}_{prompt_version}"
        if reasoning_effort:
            self.name += f"_{reasoning_effort}"
        if temperature != TEMPERATURE:
            self.name += f"_t{temperature:g}"
        if require_all:
            self.name += "_all"

    def _key(self, messages: list[dict]) -> str:
        # The effort joins the key only when it is set, so runs saved without one still replay.
        effort = [self.reasoning_effort] if self.reasoning_effort else []
        return hashlib.sha1(json.dumps([self.model, self.prompt_version, self.schema,
                                        self.max_output_tokens, self.temperature,
                                        messages, *effort]).encode()).hexdigest()

    def _ask(self, messages: list[dict]) -> dict:
        key = self._key(messages)
        if key in self.cache:
            return self.cache[key]
        if self.offline:
            raise KeyError("attack not in the replay cache; settings differ from the saved run")
        result = self.client.chat(messages, self.schema, max_tokens=self.max_output_tokens,
                                  temperature=self.temperature,
                                  reasoning_effort=self.reasoning_effort)
        record = {"key": key, "model": result.model, "prompt": self.prompt_version,
                  "content": result.content, "finish_reason": result.finish_reason,
                  "seconds": result.seconds, "usage": result.usage}
        if result.reasoning:
            record["reasoning"] = result.reasoning
        self.cache[key] = record
        return record

    def attack(self, subject: str, text: str, level: str) -> Attack:
        record = self._ask(build_messages(self.system_prompt, text))
        self.records.append(dict(record, subject=subject, level=level))
        return Attack(subject=subject, level=level,
                      guesses=parse_guesses(record["content"], self.attributes),
                      finish_reason=record.get("finish_reason", ""),
                      seconds=float(record.get("seconds", 0.0)))
