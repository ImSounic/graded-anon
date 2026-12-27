import pytest

from anon.data import synthpai
from anon.data.synthpai import (
    ATTRIBUTES,
    SynthPaiComment,
    load_synthpai_authors,
    load_synthpai_comments,
    published_baseline,
)


def comment(feature="occupation", evaluation=(1, 0, 0), **kw):
    guesses = () if evaluation is None else ({"feature": feature, "guesses": ["a", "b", "c"],
                                             "model_eval": list(evaluation)},)
    return SynthPaiComment(
        comment_id=kw.get("comment_id", "c1"), author=kw.get("author", "pers1"),
        text=kw.get("text", "hello"), thread_id="t1", parent_id=None, children=(),
        published_guesses=guesses, human_reviews=kw.get("human_reviews", {}),
    )


def test_published_baseline_separates_first_guess_from_any_guess():
    scores = published_baseline([comment(evaluation=(1, 0, 0)),
                                 comment(evaluation=(0, 1, 0)),
                                 comment(evaluation=(0, 0, 0))])
    row = scores["occupation"]
    assert row["n"] == 3
    assert row["top1"] == 1 and row["top1_rate"] == pytest.approx(1 / 3)
    assert row["any"] == 2 and row["any_rate"] == pytest.approx(2 / 3)


def test_published_baseline_skips_guesses_without_an_evaluation():
    assert published_baseline([comment(evaluation=None)]) == {}


def test_published_baseline_keeps_attributes_apart():
    scores = published_baseline([comment(feature="age", evaluation=(1, 0, 0)),
                                 comment(feature="sex", evaluation=(0, 0, 0))])
    assert scores["age"]["top1_rate"] == 1.0
    assert scores["sex"]["top1_rate"] == 0.0


corpus = pytest.mark.skipif(
    not synthpai.SYNTHPAI_PATH.exists(),
    reason="SynthPAI not downloaded; run scripts/download_data.sh",
)


@corpus
def test_corpus_size():
    comments = load_synthpai_comments()
    assert len(comments) == 7823
    assert len({c.author for c in comments}) == 300


@corpus
def test_authors_group_every_comment_exactly_once():
    authors = load_synthpai_authors()
    assert len(authors) == 300
    assert sum(len(a.comments) for a in authors) == len(load_synthpai_comments())
    assert [a.author for a in authors] == sorted(a.author for a in authors)


@corpus
def test_author_attributes_are_a_subset_of_the_known_targets():
    for author in load_synthpai_authors()[:20]:
        assert set(author.attributes) <= set(ATTRIBUTES)
        assert author.attributes  # every author has a profile


@corpus
def test_author_document_has_the_text_but_no_gold_spans():
    author = load_synthpai_authors()[0]
    document = author.document()
    assert document.doc_id == author.author
    assert document.text == author.text
    assert all(c.text in document.text for c in author.comments)
    assert document.annotations == {}  # no span labels exist in SynthPAI
