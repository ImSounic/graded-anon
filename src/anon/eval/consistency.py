"""Are pseudonym tokens consistent with TAB's coreference?

TAB gives every mention an `entity_id`; mentions with the same id are the same entity. For
the direct-identifier entities of one annotator this counts, from a level's decision log:

- consistent: every mention got a token, and all got the same one;
- split: the mentions got two or more different tokens (a reader sees two people);
- partly masked: some mention got no token (it may be kept or only generalised);
- merged tokens: tokens given to mentions of two or more different entities.

A log entry counts for a mention when their character ranges overlap.
"""

from __future__ import annotations

from collections import defaultdict


def token_consistency(annotation: dict, log: list[dict]) -> dict:
    tokens = [(e["start"], e["end"], e["replacement"]) for e in log
              if e["action"] == "pseudonymise"]
    mentions = defaultdict(list)
    for m in annotation["entity_mentions"]:
        if m["identifier_type"] == "DIRECT":
            mentions[m["entity_id"]].append((m["start_offset"], m["end_offset"]))

    counts = {"entities": len(mentions), "consistent": 0, "split": 0, "partly_masked": 0}
    entities_of_token = defaultdict(set)
    for entity, spans in mentions.items():
        got = set()
        missing = False
        for s, e in spans:
            hit = {tok for ts, te, tok in tokens if ts < e and s < te}
            missing |= not hit
            got |= hit
        for tok in got:
            entities_of_token[tok].add(entity)
        if missing:
            counts["partly_masked"] += 1
        elif len(got) > 1:
            counts["split"] += 1
        else:
            counts["consistent"] += 1
    counts["merged_tokens"] = sum(len(ents) > 1 for ents in entities_of_token.values())
    return counts
