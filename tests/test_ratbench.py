import pytest

from anon.data import ratbench
from anon.data.ratbench import (
    ENTITY_TYPE,
    LANGUAGES,
    RatBenchItem,
    load_ratbench,
    verbatim_rate,
)

TAB_ENTITY_TYPES = {"PERSON", "CODE", "LOC", "ORG", "DEM", "DATETIME", "QUANTITY", "MISC"}


def item(text, direct=None, quasi=None, difficulty=1):
    return RatBenchItem(item_id="x_d1_0", text=text, scenario="Meeting transcript",
                        difficulty=difficulty, language="english", profile={},
                        direct_identifiers=direct or {}, indirect_identifiers=quasi or {})


def test_every_key_maps_onto_a_tab_type():
    assert set(ENTITY_TYPE.values()) <= TAB_ENTITY_TYPES


def test_verbatim_values_become_spans_at_every_occurrence():
    it = item("Ada spoke. Ada left.", direct={"name": "Ada"})
    mentions = it.verbatim_mentions()
    assert [(m["start_offset"], m["end_offset"]) for m in mentions] == [(0, 3), (11, 14)]
    assert {m["entity_id"] for m in mentions} == {mentions[0]["entity_id"]}  # one entity
    assert mentions[0]["entity_type"] == "PERSON"
    assert mentions[0]["identifier_type"] == "DIRECT"


def test_values_the_text_only_implies_are_skipped():
    # the census category is not in the transcript, which is the normal case
    it = item("I have never been married.", quasi={"MAR": "Never married or under 15 years old"})
    assert it.verbatim_mentions(direct_only=False) == []


def test_quasi_values_are_only_included_when_asked_for():
    it = item("I live in Oregon.", quasi={"ST": "Oregon"})
    assert it.verbatim_mentions() == []
    quasi, = it.verbatim_mentions(direct_only=False)
    assert quasi["identifier_type"] == "QUASI" and quasi["entity_type"] == "LOC"


def test_mentions_come_out_in_document_order():
    it = item("Call 555 then mail a@b.c", direct={"email": "a@b.c", "phone number": "555"})
    offsets = [m["start_offset"] for m in it.verbatim_mentions()]
    assert offsets == sorted(offsets)


def test_document_offsets_match_the_text():
    it = item("Ada at a@b.c", direct={"name": "Ada", "email": "a@b.c"})
    document = it.document()
    for m in document.annotations["construction"]["entity_mentions"]:
        assert document.text[m["start_offset"]:m["end_offset"]] == m["span_text"]


def test_verbatim_rate_counts_fields_not_occurrences():
    items = [item("Ada and Ada", direct={"name": "Ada", "email": "a@b.c"})]
    rate = verbatim_rate(items)
    assert rate["d1_direct"] == {"fields": 2, "verbatim": 1, "rate": 0.5}


def test_unknown_language_or_difficulty_is_rejected():
    with pytest.raises(ValueError, match="language"):
        ratbench.ratbench_path("klingon", 1)
    with pytest.raises(ValueError, match="difficulty"):
        ratbench.ratbench_path("dutch", 3)  # Dutch ships difficulty 1 only


corpus = pytest.mark.skipif(
    not (ratbench.RATBENCH_DIR / "english").exists(),
    reason="RAT-Bench not downloaded; run scripts/download_data.sh",
)


@corpus
def test_english_corpus_loads_all_three_difficulties():
    items = load_ratbench("english")
    assert len(items) == 300
    assert sorted({i.difficulty for i in items}) == [1, 2, 3]
    assert len({i.item_id for i in items}) == len(items)


@corpus
def test_one_difficulty_can_be_loaded_alone():
    items = load_ratbench("english", difficulties=(1,))
    assert len(items) == 100
    assert {i.difficulty for i in items} == {1}


@corpus
def test_direct_identifiers_are_mostly_verbatim_at_difficulty_one_only():
    rate = verbatim_rate(load_ratbench("english"))
    assert rate["d1_direct"]["rate"] > 0.8   # usable as a detector benchmark
    assert rate["d2_direct"]["rate"] < 0.3   # implied, not stated
    assert rate["d3_quasi"]["rate"] < 0.1


@corpus
def test_declared_difficulties_match_the_files_on_disk():
    """Whatever languages are present must ship exactly the difficulties declared."""
    seen = 0
    for language, difficulties in LANGUAGES.items():
        if not (ratbench.RATBENCH_DIR / language).exists():
            continue  # a partial download is fine; check what is there
        seen += 1
        for difficulty in difficulties:
            assert ratbench.ratbench_path(language, difficulty).exists()
        assert not (ratbench.RATBENCH_DIR / language
                    / f"level_{max(difficulties) + 1}.jsonl").exists()
    assert seen  # the @corpus guard means at least English is present
