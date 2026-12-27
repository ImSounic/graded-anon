"""Drop detector spans that name a role rather than a person, place or body.

Dialogue corpora break span detectors in a way the court judgments in TAB do not.
RAT-Bench transcripts are written as speaker turns -- "Patient: ...", "Doctor: ..." --
and a PII model tags every one of those labels PERSON, along with every "I", "you" and
"my wife". On RAT-Bench that is 55% of everything GLiNER returns (15,159 of 27,622
spans), and because PERSON maps to DIRECT, L1 replaces each of them with a pseudonym:
the transcript comes back with its speaker labels shredded and its structure gone.

That is not anonymisation, and an attacker scored against it would be measuring the
damage rather than the levels. None of these mentions identifies anybody: the safety
check in scripts/filter_generic_spans.py confirms the filter removes no value that
RAT-Bench planted.

This is the dialogue counterpart of llm_detector.GENERIC, which drops the court and
government roles that TAB annotates NO_MASK. Same idea, different genre.
"""

from __future__ import annotations

# Dialogue participants, named by their part rather than their name.
ROLES = frozenset("""
doctor patient chatbot assistant target person other user participant speaker interviewer
nurse therapist agent client customer employee manager employer colleague candidate
applicant caller operator representative advisor counselor counsellor consultant
specialist attendee host guest moderator facilitator team staff student teacher parent
child friend neighbour neighbor boss supervisor everyone someone anyone people individual
human ai bot system
""".split())

# Pronouns and bare determiners a PII model reads as a person.
PRONOUNS = frozenset("""
i me my mine myself you your yours yourself he him his she her hers it its we us our ours
they them their theirs one oneself
""".split())

# A possessive-led phrase ("my wife") is a relationship, not a name -- unless it carries
# one ("my wife Sarah"), which the capitalisation test below keeps.
POSSESSIVES = frozenset("my your his her their our its".split())

# Places and attributes so general they belong to everyone.
GENERIC_PLACES = frozenset("""
home work office here there online school hospital clinic house room city town country
state abroad overseas local nearby somewhere anywhere everywhere
""".split())

GENERIC_ATTRIBUTES = frozenset("""
work job career employment education family marriage income salary age sex gender race
status profession occupation background nationality citizenship
""".split())


def _normalise(text: str) -> str:
    return " ".join(text.split()).strip(" .,:;!?'\"()[]").lower()


def is_generic_mention(label: str, text: str) -> bool:
    """True when this span names a role or category rather than an identity.

    `text` is the span exactly as it appears, because capitalisation is the signal that
    separates "my wife" from "my wife Sarah".
    """
    normalised = _normalise(text)
    if not normalised:
        return True
    words = normalised.split()

    if normalised in ROLES or normalised in PRONOUNS:
        return True
    # "the doctor", "a patient"
    if len(words) == 2 and words[0] in {"the", "a", "an"} and words[1] in ROLES:
        return True
    # "my wife", but not "my wife Sarah": a capital letter means a name came with it.
    if words[0] in POSSESSIVES and not any(w[:1].isupper() for w in text.split()[1:]):
        return True

    upper = (label or "").upper()
    if upper in {"LOC", "GPE", "FAC", "LOCATION"} and normalised in GENERIC_PLACES:
        return True
    if upper in {"DEM", "MISC", "NORP"} and normalised in GENERIC_ATTRIBUTES:
        return True
    return False
