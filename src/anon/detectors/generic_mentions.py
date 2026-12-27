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


# Relatives and partners, for corpora whose detectors tag "mum" alone as a person.
RELATIVES = frozenset("""
mum mom mummy mother dad daddy father parents son daughter kid kids child children baby
brother sister sibling twin wife husband spouse partner fiance fiancee fiancé fiancée
girlfriend boyfriend ex grandmother grandfather grandma grandpa granny gran nan nana
grandad granddad grandparents grandson granddaughter grandchild grandchildren aunt auntie
uncle cousin niece nephew mother-in-law father-in-law sister-in-law brother-in-law
son-in-law daughter-in-law in-laws stepmother stepfather stepmum stepdad stepson
stepdaughter flatmate housemate roommate mate relative family widow widower
""".split())

# Jobs people are called by in dialogs. Not in ROLES, which the RAT-Bench filter uses.
JOBS = frozenset("""
gp dentist receptionist paramedic officer constable surgeon physio physiotherapist midwife
pharmacist landlord landlady lawyer solicitor plumber
""".split())

# Words that may stand before a role or relation without naming anyone.
_LEADING = POSSESSIVES | frozenset("""
a an the one two three four five both another other older younger eldest oldest youngest
elder young new big little late only best close old first second twin half great maternal paternal
""".split())


def is_role_or_relation(text: str) -> bool:
    """True for a bare role ("the doctor") or an unnamed relation ("my wife", "two sons").

    DialogPII's gold annotates these as PROFESSION and PERSON_SOCIAL_RELATION, so there
    they are indirect identifiers to keep, where RAT-Bench has nothing to say about them.
    """
    words = _normalise(text).replace("\u2019", "'").split()
    if not words or " ".join(words) in PRONOUNS:
        return False
    rest = list(words)
    while len(rest) > 1 and rest[0] in _LEADING:
        rest = rest[1:]
    if len(rest) == 1:
        word = rest[0].removesuffix("'s")
        known = ROLES | RELATIVES | JOBS
        if word in known or word.removesuffix("s") in known:
            return True
    # Any other lower-case phrase led by a possessive: "my best friend's husband".
    return (words[0] in POSSESSIVES and len(words) > 1
            and " ".join(words[1:]) not in GENERIC_ATTRIBUTES | GENERIC_PLACES
            and not any(w[:1].isupper() for w in text.split()[1:]))
