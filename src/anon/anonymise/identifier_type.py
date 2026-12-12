"""Deciding DIRECT or QUASI for spans from a detector that does not say.

The levels need this split: L1 pseudonymises DIRECT and leaves QUASI alone, L2 and L3
act on QUASI. Only the LLM detector labels its spans; Presidio, spaCy and GLiNER return
an entity type and nothing else.

**This is not cosmetic.** `merge_units` treats a span whose `identifier_type` is None as
DIRECT, so feeding unlabelled baseline spans straight into the levels makes every unit
DIRECT, and L1, L2 and L3 then produce identical text. An H2a curve measured that way is
flat by construction and says nothing about anonymisation.

The rule: a label identifies a person on its own (a name, an email, a phone number, an
account or document number) or it does not. Anything unrecognised is QUASI, which keeps
it visible at L1 and generalised or removed at L2 and L3. That default is deliberate but
arguable, and it belongs in DECISIONS: the other choice, defaulting to DIRECT, hides more
at L1 but makes the levels less distinguishable.
"""

from __future__ import annotations

from dataclasses import replace

from anon.detectors.base import Span

# Labels that name one person on their own, across the three baseline label sets:
# GLiNER's TAB-style types, Presidio's recognisers, and spaCy's OntoNotes tags.
DIRECT_LABELS = frozenset({
    # shared
    "PERSON",
    # GLiNER (TAB types)
    "CODE",
    # Presidio
    "EMAIL_ADDRESS", "PHONE_NUMBER", "URL", "IP_ADDRESS", "IBAN_CODE",
    "CREDIT_CARD", "US_SSN", "US_PASSPORT", "US_DRIVER_LICENSE", "US_BANK_NUMBER",
    "US_ITIN", "UK_NHS", "UK_NINO", "MEDICAL_LICENSE", "CRYPTO",
})


def identifier_type_for(label: str) -> str:
    return "DIRECT" if label.upper() in DIRECT_LABELS else "QUASI"


def label_spans(spans: list[Span]) -> list[Span]:
    """Fill in `identifier_type` on spans that have none, leaving labelled ones alone."""
    return [s if s.identifier_type else replace(s, identifier_type=identifier_type_for(s.label))
            for s in spans]
