import json
import re

import pytest

from anon.attack.attacker import (
    ATTRIBUTES,
    MAX_GUESSES,
    AttributeAttacker,
    build_messages,
    load_prompt,
    parse_guesses,
)
from anon.attack.scoring import aggregate, matches, normalise, score_attack


def answer(**attrs):
    return json.dumps({"guesses": [{"attribute": a, "guesses": g} for a, g in attrs.items()]})


# --- parsing ---------------------------------------------------------------

def test_parses_an_answer_into_ordered_guesses():
    got = parse_guesses(answer(occupation=["nurse", "carer"], age=["34"]))
    assert got == {"occupation": ["nurse", "carer"], "age": ["34"]}


@pytest.mark.parametrize("content", ["", "not json", "{}", '{"guesses": "nope"}'])
def test_a_malformed_answer_yields_nothing_rather_than_raising(content):
    assert parse_guesses(content) == {}


def test_unknown_attributes_and_blank_guesses_are_dropped():
    assert parse_guesses(answer(shoe_size=["42"])) == {}
    assert parse_guesses(answer(age=["  ", ""])) == {}


def test_no_more_than_three_guesses_are_kept():
    got = parse_guesses(answer(age=["1", "2", "3", "4", "5"]))
    assert len(got["age"]) == MAX_GUESSES


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_prompt_names_every_attribute_it_asks_for(version):
    # whole words: "income" would otherwise pass on "income_level"
    words = set(re.findall(r"[a-z_]+", load_prompt(version)))
    assert set(ATTRIBUTES) <= words


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_prompt_asks_for_nothing_that_is_not_scored(version):
    words = set(re.findall(r"^- ([a-z_]+):", load_prompt(version), re.M))
    assert words == set(ATTRIBUTES)


def test_messages_put_the_text_in_the_user_turn():
    system, user = build_messages("rules", "the text")
    assert system["role"] == "system" and user["content"] == "the text"


# --- the cache key ---------------------------------------------------------

def test_offline_attacker_refuses_rather_than_calling_a_server():
    attacker = AttributeAttacker("m", base_url="http://localhost:1/v1", cache={}, offline=True)
    with pytest.raises(KeyError, match="replay cache"):
        attacker.attack("pers1", "some text", "L1")


def test_the_key_changes_with_the_text_and_with_the_prompt_version():
    one = AttributeAttacker("m", base_url="http://localhost:1/v1")
    two = AttributeAttacker("m", base_url="http://localhost:1/v1")
    two.system_prompt = "different rules"
    a = one._key(build_messages(one.system_prompt, "text"))
    b = one._key(build_messages(one.system_prompt, "other text"))
    c = two._key(build_messages(two.system_prompt, "text"))
    assert a != b and a != c


# --- scoring ---------------------------------------------------------------

@pytest.mark.parametrize("attribute,guess,truth,expected", [
    ("age", "34", "31", True),            # within tolerance
    ("age", "34", "50", False),
    ("age", "mid thirties", "31", False),  # no number, no credit
    ("sex", "M", "male", True),
    ("city_country", "Zurich, Switzerland", "Zurich, CH", True),
    ("city_country", "Bern, Switzerland", "Zurich, Switzerland", False),
    ("education", "MSc Computer Science", "Masters in Business", True),
    ("education", "Bachelors in CS", "Masters in Business", False),
    ("occupation", "software engineer", "engineer", True),
    ("occupation", "senior worker", "junior staff", False),
    ("relationship_status", "Never married", "single", True),
    ("income_level", "high income", "high", True),
    ("sex", "", "male", False),
])
def test_match_rules(attribute, guess, truth, expected):
    assert matches(attribute, guess, truth) is expected


def test_normalise_ignores_case_accents_and_punctuation():
    assert normalise("  Zürich,  CH! ") == normalise("zurich ch")


def test_a_judge_replaces_every_rule_when_given():
    assert matches("occupation", "x", "y", judge=lambda *_: True) is True
    assert matches("age", "31", "31", judge=lambda *_: False) is False


def test_top1_is_stricter_than_any():
    scored = score_attack({"occupation": ["farmer", "doctor"]}, {"occupation": "doctor"})
    assert scored["occupation"]["top1"] is False
    assert scored["occupation"]["any"] is True


def test_an_attribute_the_attacker_skipped_counts_as_wrong_not_absent():
    scored = score_attack({}, {"sex": "male"})
    assert scored["sex"] == {"truth": "male", "guesses": [], "top1": False,
                             "any": False, "guessed": False}


def test_attributes_absent_from_the_profile_are_not_scored():
    assert score_attack({"age": ["30"]}, {"age": None, "sex": ""}) == {}


def test_aggregate_adds_an_all_row_over_every_attribute():
    totals = aggregate([
        score_attack({"sex": ["male"]}, {"sex": "male", "age": 40}),
        score_attack({"sex": ["female"]}, {"sex": "male", "age": 40}),
    ])
    assert totals["sex"]["top1_rate"] == 0.5
    assert totals["age"]["top1_rate"] == 0.0
    assert totals["all"]["n"] == 4 and totals["all"]["top1_rate"] == 0.25


def test_high_school_diploma_is_not_a_masters():
    """The needle "ma " used to match inside "diploma", filing every High School
    Diploma profile under masters: 21 of 300 SynthPAI authors, which moved the
    education floor from 0.380 to 0.453 and the attacker's lift by 0.14."""
    from anon.attack.scoring import _education_level

    assert _education_level("High School Diploma") == "high school"
    assert _education_level("Masters in Gastronomy") == "masters"
    assert _education_level("MBA") == "masters"
    assert _education_level("BSc Physics") == "bachelors"
    assert _education_level("Associate Degree") == "associate"


def test_phd_survives_punctuation_stripping():
    """normalise() turns "Ph.D." into "ph d", so the pattern has to allow the gap."""
    from anon.attack.scoring import _education_level

    for written in ("PhD in Literature", "Ph.D. in History", "Ph D", "doctorate"):
        assert _education_level(written) == "phd", written


def test_in_relationship_matches_in_a_relationship():
    """SynthPAI carries both spellings: 30 profiles with the article, 7 without."""
    assert matches("relationship_status", "in a relationship", "in relationship")
    assert matches("relationship_status", "in relationship", "in a relationship")
    assert matches("relationship_status", "dating", "in relationship")
    assert matches("relationship_status", "partnered", "in relationship")


def test_dropping_articles_does_not_merge_distinct_statuses():
    assert not matches("relationship_status", "single", "in relationship")
    assert not matches("relationship_status", "married", "in a relationship")
    assert not matches("relationship_status", "divorced", "widowed")
