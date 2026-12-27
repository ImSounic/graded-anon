import json

import pytest

from anon.data import dialogpii
from anon.data.dialogpii import (
    DIRECT_TYPES,
    ENTITY_TYPE,
    SCENARIOS,
    _flatten,
    _mentions,
    _norm,
    load_dialogpii,
)

TAB_ENTITY_TYPES = {"PERSON", "CODE", "LOC", "ORG", "DEM", "DATETIME", "QUANTITY", "MISC"}


def turn(speaker, text, *annotations):
    return {"speaker": speaker, "text": text,
            "annotations": [{"type": t, "start": s, "end": e, "text": text[s:e]}
                            for t, s, e in annotations]}


def test_every_fine_type_maps_onto_a_tab_type():
    assert set(ENTITY_TYPE.values()) <= TAB_ENTITY_TYPES


def test_direct_types_are_all_known_fine_types():
    assert DIRECT_TYPES <= set(ENTITY_TYPE)


def test_flatten_shifts_offsets_past_the_speaker_prefix():
    turns = [turn("Person1", "Hi Ada.", ("PERSON", 3, 6)),
             turn("Person2", "Hello.")]
    text, shifted = _flatten(turns)
    assert text == "Person1: Hi Ada.\nPerson2: Hello."
    (ann, offset), = shifted
    assert text[ann["start"] + offset:ann["end"] + offset] == "Ada"


def test_offsets_survive_many_turns():
    turns = [turn("Person1", f"Call Ada on day {i}.", ("PERSON", 5, 8)) for i in range(20)]
    text, shifted = _flatten(turns)
    for ann, offset in shifted:
        assert text[ann["start"] + offset:ann["end"] + offset] == "Ada"


def test_mentions_carry_the_tab_fields_and_the_fine_label():
    turns = [turn("Person1", "Ada lives in Enschede.", ("PERSON", 0, 3), ("LOC_CITY", 13, 21))]
    text, shifted = _flatten(turns)
    person, city = _mentions("d1", text, shifted)
    assert person["entity_type"] == "PERSON"
    assert person["identifier_type"] == "DIRECT"
    assert person["span_text"] == "Ada"
    assert person["dialogpii_type"] == "PERSON"
    assert city["entity_type"] == "LOC"
    assert city["identifier_type"] == "QUASI"  # a city identifies only in combination
    assert city["dialogpii_type"] == "LOC_CITY"


def test_mentions_of_one_surface_form_share_a_derived_entity_id():
    turns = [turn("Person1", "Ada and ADA and Bo.",
                  ("PERSON", 0, 3), ("PERSON", 8, 11), ("PERSON", 16, 18))]
    text, shifted = _flatten(turns)
    first, second, other = _mentions("d1", text, shifted)
    assert first["entity_id"] == second["entity_id"]  # case-insensitive
    assert other["entity_id"] != first["entity_id"]


def test_a_wrong_offset_is_an_error_not_a_silent_span():
    turns = [{"speaker": "Person1", "text": "Ada lives here.",
              "annotations": [{"type": "PERSON", "start": 0, "end": 3, "text": "Bo"}]}]
    text, shifted = _flatten(turns)
    with pytest.raises(ValueError, match="annotated as"):
        _mentions("d1", text, shifted)


def test_norm_ignores_case_accents_and_spacing():
    assert _norm("  Dr.   Sánchez ") == _norm("dr. sanchez")


@pytest.mark.parametrize("bad,kwargs", [
    ("language", {"language": "XX", "scenario": "therapy"}),
    ("scenario", {"language": "EN", "scenario": "nope"}),
    ("version", {"language": "EN", "scenario": "therapy", "version": "nope"}),
])
def test_unknown_arguments_are_rejected(bad, kwargs):
    with pytest.raises(ValueError, match=bad):
        dialogpii.dialogpii_path(**kwargs)


# The rest needs the corpus, which download_data.sh fetches.
corpus = pytest.mark.skipif(
    not (dialogpii.DIALOGPII_DIR / "dialogs" / "EN").exists(),
    reason="DialogPII not downloaded; run scripts/download_data.sh",
)


@corpus
def test_english_corpus_loads_with_verified_offsets():
    docs = load_dialogpii("EN")  # raises if any offset disagrees with span_text
    assert len(docs) == 147
    assert len({d.doc_id for d in docs}) == len(docs)


@corpus
def test_every_scenario_is_present():
    docs = load_dialogpii("EN")
    assert {d.doc_id.split("_")[1] for d in docs} == set(SCENARIOS)


@corpus
def test_loaded_mentions_look_like_tab_mentions():
    docs = load_dialogpii("EN", scenarios=("triage",))
    mentions = [m for d in docs for m in d.annotations["construction"]["entity_mentions"]]
    assert mentions
    for m in mentions:
        assert m["entity_type"] in TAB_ENTITY_TYPES
        assert m["identifier_type"] in ("DIRECT", "QUASI")
        assert m["start_offset"] < m["end_offset"]
    assert json.dumps(mentions)  # the loader stays JSON-serialisable
