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
