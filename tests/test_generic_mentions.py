"""Role and pronoun spans are dropped; anything carrying a name is not."""

import pytest

from anon.detectors.generic_mentions import is_generic_mention


@pytest.mark.parametrize("label,text", [
    ("PERSON", "Doctor"), ("PERSON", "Patient"), ("PERSON", "doctor"),
    ("PERSON", "Chatbot"), ("PERSON", "target"), ("PERSON", "Person"),
    ("PERSON", "the doctor"), ("PERSON", "a patient"),
    ("PERSON", "I"), ("PERSON", "you"), ("PERSON", "she"), ("PERSON", "my"),
    ("PERSON", "my wife"), ("PERSON", "her husband"),
    ("ORG", "target"), ("LOC", "home"), ("LOC", "work"), ("DEM", "job"),
    ("PERSON", "Doctor:"), ("PERSON", " patient "),
])
def test_roles_and_pronouns_are_generic(label, text):
    assert is_generic_mention(label, text)


@pytest.mark.parametrize("label,text", [
    ("PERSON", "Connor Mason"), ("PERSON", "Connor"), ("PERSON", "Dr. Mason"),
    ("PERSON", "my wife Sarah"), ("PERSON", "her husband Tom"),
    ("LOC", "Oregon"), ("LOC", "Portland"), ("ORG", "Kaiser Permanente"),
    ("DEM", "Filipino"), ("CODE", "349-36-2548"),
])
def test_names_and_values_are_kept(label, text):
    assert not is_generic_mention(label, text)


def test_a_name_after_a_possessive_is_what_saves_the_span():
    """The only thing separating these two is the capital letter."""
    assert is_generic_mention("PERSON", "my doctor")
    assert not is_generic_mention("PERSON", "my doctor Patel")


def test_a_generic_word_is_kept_under_a_label_it_does_not_belong_to():
    """"Work" is a generic attribute, but "Work" as an organisation name is not."""
    assert is_generic_mention("DEM", "work")
    assert not is_generic_mention("ORG", "work")


def test_an_empty_span_is_generic():
    assert is_generic_mention("PERSON", "   ")


@pytest.mark.parametrize("text,expected", [
    ("my wife", True), ("the doctor", True), ("consultant", True), ("My mum", True),
    ("my wife Sarah", False), ("I", False), ("me", False), ("my", False),
    ("mum", True), ("Dad", True), ("two daughters", True), ("older brother", True),
    ("my GP", True), ("parents'", True), ("Mum Jane", False), ("Miles", False), ("The", False),
    ("work", False), ("my job", False), ("Portland", False), ("", False),
])
def test_roles_and_relations(text, expected):
    from anon.detectors.generic_mentions import is_role_or_relation
    assert is_role_or_relation(text) is expected


def test_clean_dialogpii_spans():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from clean_dialogpii_spans import clean
    text = "Person1: Hi Ben.\nPerson2: I saw my wife at work."
    at = lambda s: [text.index(s), text.index(s) + len(s)]
    rows = [[0, 7, "PERSON", 0.9], [0, 15, "PERSON", 0.8], [*at("I saw")[:1], at("I saw")[0] + 1,
            "PERSON", 0.7], [*at("my wife"), "PERSON", 0.6], [*at("work"), "LOC", 0.5]]
    kept, dropped, counts = clean(text, rows)
    assert [(text[a:b], label) for a, b, label, _ in kept] == [("Hi Ben", "PERSON"),
                                                               ("my wife", "DEM")]
    assert [text[a:b] for a, b, *_ in dropped] == ["I", "work"]
    assert counts["speaker label"] == 1
