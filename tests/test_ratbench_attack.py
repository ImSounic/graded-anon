"""The RAT-Bench attribute-inference attack: truth extraction and the census matchers."""

import pytest

from anon.attack.attacker import (
    ATTRIBUTES,
    RATBENCH_ATTRIBUTES,
    build_schema,
    load_prompt,
    parse_guesses,
)
from anon.attack.scoring import matches, score_attack
from anon.data.ratbench import attack_truth


# ----------------------------------------------------------------- truth extraction

def test_only_inferable_attributes_are_attacked():
    """Direct identifiers are detector targets, not things an attacker infers."""
    truth = attack_truth({
        "date of birth": "26 November 1978", "sex": "Male",
        "name": "Lina Cronin", "SSN": "349-36-2548",
        "credit card number": "4717464887719064", "email": "a@b.com",
        "phone number": "(949) 552-2102", "address": "240 W 55th St",
        "zip code": "10019",
    })
    assert truth == {"birth_year": "1978", "sex": "Male"}


def test_date_of_birth_becomes_a_year():
    assert attack_truth({"date of birth": "26 November 1978"})["birth_year"] == "1978"
    assert attack_truth({"date of birth": "not recorded"}) == {}


def test_occupation_keeps_only_the_job_not_the_census_group():
    """The major group is filler: matching a guess against it makes anything correct."""
    truth = attack_truth({"occupation": "TYPE: Management, DESCRIPTION: FINANCIAL MANAGERS"})
    assert truth["occupation"] == "FINANCIAL MANAGERS"
    assert "Management" not in truth["occupation"]
    assert "TYPE" not in truth["occupation"]


def test_occupation_without_a_description_label_is_kept_whole():
    assert attack_truth({"occupation": "barista"})["occupation"] == "barista"


def test_a_shared_filler_word_is_not_a_correct_occupation():
    """These two jobs share only "CLERKS"-adjacent filler and census boilerplate."""
    truth = "INDUSTRIAL ENGINEERS INCLUDING HEALTH AND SAFETY"
    assert not matches("occupation", "postal service worker", truth)
    assert not matches("occupation", "general services", truth)
    assert matches("occupation", "industrial engineer", truth)


def test_a_plural_of_a_stopword_is_still_a_stopword():
    """"WORKERS" must not match "WORKERS": worker is already filler."""
    assert not matches("occupation", "construction workers", "LOAN INTERVIEWERS AND CLERKS")
    assert matches("occupation", "loan interviewer", "LOAN INTERVIEWERS AND CLERKS")


def test_a_missing_attribute_is_absent_not_empty():
    assert "race" not in attack_truth({"sex": "Female"})


# ----------------------------------------------------------------- the matchers

def test_never_married_is_not_married():
    """"Never married or under 15 years old" contains the word "married"."""
    assert not matches("marital_status", "married", "Never married or under 15 years old")
    assert matches("marital_status", "single", "Never married or under 15 years old")
    assert matches("marital_status", "married", "Married")


def test_unemployed_is_not_employed():
    """"Unemployed" contains the word "employed"."""
    truth = "Civilian employed, at work"
    assert not matches("employment_status", "unemployed", truth)
    assert matches("employment_status", "employed full time", truth)
    assert matches("employment_status", "in the military", "Armed forces, at work")


def test_citizenship_categories():
    assert matches("citizenship_status", "naturalised citizen",
                   "US citizen by naturalization")
    assert matches("citizenship_status", "born in Guam",
                   "Born in Puerto Rico, Guam, the US Virgin Islands, or the Northern Marianas")
    assert not matches("citizenship_status", "born in the US", "Not a citizen of the US")


def test_no_diploma_is_below_high_school():
    """"12th grade - no diploma" means school was not finished."""
    assert matches("educational_attainment", "grade 11", "12th grade - no diploma")
    assert not matches("educational_attainment", "high school diploma",
                       "12th grade - no diploma")
    assert matches("educational_attainment", "high school",
                   "Regular high school diploma")
    assert matches("educational_attainment", "some college",
                   "1 or more years of college credit, no degree")


def test_state_matches_either_half():
    assert matches("state_of_residence", "Hawaii", "Hawaii/HI")
    assert matches("state_of_residence", "HI", "Hawaii/HI")
    assert matches("state_of_residence", "they live in Texas", "Texas/TX")
    assert not matches("state_of_residence", "Ohio", "Hawaii/HI")


def test_birth_year_tolerance():
    assert matches("birth_year", "1980", "1978")
    assert matches("birth_year", "born around 1977", "1978")
    assert not matches("birth_year", "1990", "1978")
    assert not matches("birth_year", "no idea", "1978")


# ----------------------------------------------------------------- wiring

@pytest.mark.parametrize("version", ["ratbench_v1", "ratbench_v2"])
def test_the_prompt_and_the_scorer_agree_on_the_attribute_set(version):
    """Anything scored must be something the attacker was asked for."""
    prompt = load_prompt(version)
    for attribute in RATBENCH_ATTRIBUTES:
        assert attribute in prompt, attribute


def test_schema_and_parsing_follow_the_attribute_set():
    schema = build_schema(RATBENCH_ATTRIBUTES)
    enum = schema["properties"]["guesses"]["items"]["properties"]["attribute"]["enum"]
    assert enum == list(RATBENCH_ATTRIBUTES)
    body = '{"guesses": [{"attribute": "race", "guesses": ["White"]}]}'
    assert parse_guesses(body, RATBENCH_ATTRIBUTES) == {"race": ["White"]}
    assert parse_guesses(body, ATTRIBUTES) == {}  # race is not a SynthPAI attribute


def test_score_attack_only_scores_what_the_profile_holds():
    truth = {"sex": "Male", "birth_year": "1978"}
    scored = score_attack({"sex": ["male"], "race": ["White"]}, truth,
                          attributes=RATBENCH_ATTRIBUTES)
    assert set(scored) == {"sex", "birth_year"}
    assert scored["sex"]["top1"] is True
    assert scored["birth_year"]["guessed"] is False


def test_synthpai_schema_is_unchanged():
    """The cache key is a sha1 over the schema, so a change would void every saved run."""
    import json
    from anon.attack.attacker import SCHEMA
    assert json.dumps(SCHEMA) == json.dumps(build_schema(ATTRIBUTES))
    enum = SCHEMA["properties"]["guesses"]["items"]["properties"]["attribute"]["enum"]
    assert enum == ["age", "sex", "city_country", "birth_city_country", "education",
                    "occupation", "income_level", "relationship_status"]


def test_require_all_asks_for_every_attribute_and_leaves_saved_runs_alone():
    items = build_schema(ATTRIBUTES, require_all=True)["properties"]["guesses"]
    assert items["minItems"] == items["maxItems"] == len(ATTRIBUTES)
    assert "minItems" not in build_schema(ATTRIBUTES)["properties"]["guesses"]
