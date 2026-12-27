"""AI coders: the instructions, the answers, and the agreement numbers."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from anon.ai_coding import AICoder, build_schema, codebook_excerpt, parse, requests
from anon.coding import DRAFTING, codebook_codes, human_sample, write_sheet
from anon.llm.client import ChatResult

ROOT = Path(__file__).resolve().parents[1]
CODEBOOK = ROOT / "docs" / "codebook.md"
CODES = ["WORK", "FEELINGS"]
TEXT = "Person1: Hello.\nPerson2: Hi.\nPerson1: And work?\nPerson2: It's hard: I'm sad."


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_model_gets_the_rules_and_every_definition_word_for_word():
    book = CODEBOOK.read_text(encoding="utf-8")
    text = codebook_excerpt(book)
    assert all(f"### `{c}`" in text for c in codebook_codes(CODEBOOK))
    assert "\n5. **Do not guess" in text and "\n6. " not in text and "## Steps" not in text
    for block in text.split("\n\n"):
        assert block in book
    with pytest.raises(ValueError):
        codebook_excerpt("## Codes\n\n### `A`\n\n## Steps\n")


def test_a_request_holds_the_conversation_up_to_the_turn_and_nothing_later():
    got = requests(TEXT)
    assert list(got) == [2, 4]
    assert got[2] == "Conversation so far:\n\nInterviewer: Hello.\n\nCode this participant turn:\n\nHi."
    assert "Participant: Hi.\nInterviewer: And work?\n\n" in got[4]
    assert "sad" not in got[2] and got[4].endswith("It's hard: I'm sad.")


@pytest.mark.parametrize("content,codes", [
    ('{"WORK": true, "FEELINGS": false}', ["WORK"]), ('{"WORK": false, "FEELINGS": false}', []),
    ('{"WORK": true}', None), ('{"WORK": true, "FEEL', None), ('{"WORK": 1, "FEELINGS": 0}', None),
    ("[]", None), ("", None)])
def test_an_incomplete_answer_is_not_read_as_no_code(content, codes):
    assert parse(content, CODES) == codes
    assert build_schema(CODES)["required"] == CODES


def test_saved_answers_are_reused_and_settings_change_the_key(monkeypatch):
    book = CODEBOOK.read_text(encoding="utf-8")
    coder = AICoder("x/m", book, CODES)
    calls = []

    def chat(messages, schema, **_):
        calls.append(messages)
        return ChatResult('{"WORK": true, "FEELINGS": false}', [], "stop", "m", 0.1, {})
    monkeypatch.setattr(coder.client, "chat", chat)
    first = coder.code("turn")
    assert coder.code("turn") is first and len(calls) == 1
    other = AICoder("x/m", book, CODES, reasoning_effort="low")
    assert other._key(calls[0]) != first["key"] and other.name == "m_v1_low"


def test_the_human_sample_is_fixed_and_shared_out_evenly():
    ids = [f"EN_{s}_{i}" for s in ("therapy", "anamnesis") for i in range(1, 21)]
    sample = human_sample(ids)
    assert sample == human_sample(list(reversed(ids)))
    assert len({d["doc_id"] for d in sample} - set(DRAFTING)) == 6
    assert sorted(d["anonymised"] for d in sample) == ["anusha"] * 2 + ["gopi"] * 2 + ["sounic"] * 2


class FakeCoder:
    """Answers at once, except to the requests it is told to refuse."""

    def __init__(self, refuse=()):
        self.refuse, self.cache, self.asked = set(refuse), {}, []

    def code(self, message):
        self.asked.append(message)
        if message in self.refuse:
            raise KeyError("choices")  # a reply without an answer in it
        return {"key": message, "content": '{"WORK": true, "FEELINGS": false}'}


def ask(run, coder, path, n=60):
    codings = {"original": {"d": {str(i): None for i in range(n)}}}
    run.ask_all(coder, [("d", "original", i, f"m{i}") for i in range(n)], path, CODES, codings)
    return codings["original"]["d"]


def test_one_refused_request_costs_only_its_own_turn(tmp_path):
    run, path = script("run_ai_coding"), tmp_path / "responses.jsonl"
    path.write_text('{"key": "cut o')
    got = ask(run, FakeCoder(["m5"]), path)
    assert [n for n, c in got.items() if c is None] == ["5"]
    assert len(run.load_saved(path)) == 59


def test_a_server_that_is_gone_stops_the_run_and_keeps_what_is_saved(tmp_path):
    run, path = script("run_ai_coding"), tmp_path / "responses.jsonl"
    ask(run, FakeCoder(), path, n=10)
    with pytest.raises(SystemExit, match="in a row"):
        ask(run, FakeCoder([f"m{i}" for i in range(10, 300)]), path, n=300)
    assert len(run.load_saved(path)) == 10


def test_changed_turns_and_digests_follow_the_text():
    run = script("run_ai_coding")
    assert run.changed(TEXT, TEXT.replace("sad", "[MISC]")) == [4]
    assert run.fingerprint(TEXT) != run.fingerprint(TEXT.replace("sad", "[MISC]"))


def let_through(s, tmp_path, monkeypatch, *models):
    """Practice has let these models through."""
    monkeypatch.setattr(s, "RESULTS_DIR", tmp_path)
    s.outcome_file().parent.mkdir(exist_ok=True)
    s.outcome_file().write_text(json.dumps({"instructions_sha1": "s", "take_part": models}))


def run_folder(path, coder, codings, **other):
    path.mkdir()
    docs = {f"{d} {form}": [int(n) for n in t] for form, ds in codings.items() for d, t in ds.items()}
    (path / "codings.json").write_text(json.dumps({
        "coder": coder, "model": coder, "part": "main", "codes": CODES, "instructions_sha1": "s",
        "digests": {k: "same" for k in docs}, "changed": docs, "codings": codings} | other))
    return path


def make_docs(seed=0):
    rng = np.random.default_rng(seed)
    return {f"d{i}": {str(n): [c for c in CODES if rng.random() < 0.5] for n in range(2, 22, 2)}
            for i in range(8)}


def lose(docs, share, seed=1):
    rng = np.random.default_rng(seed)
    return {d: {n: [c for c in t if c != "WORK" or rng.random() > share] for n, t in doc.items()}
            for d, doc in docs.items()}


def levels_of(docs):
    return {"original": docs, "L1": docs, "L2": lose(docs, 0.3), "L3": lose(docs, 1.0)}


@pytest.fixture
def s(tmp_path, monkeypatch):
    module = script("ai_coding_agreement")
    let_through(module, tmp_path, monkeypatch, "a", "b", "Qwen")
    return module


@pytest.fixture
def runs(tmp_path):
    """Three models that agree on the originals; every level loses more WORK marks."""
    return [run_folder(tmp_path / m, m, levels_of(make_docs())) for m in ("a", "b", "Qwen")]


def test_agreement_falls_only_where_marks_are_lost(s, runs):
    coded = s.as_codings(s.load_runs(runs, "main"))
    got = s.drops(coded, sorted({d for d, _ in coded["a"]}), CODES)
    assert got["ceiling"][0] == 1 and got["L1"][2] == 0
    assert 0 > got["L2"][2] > got["L3"][2]
    text = s.main_study(runs)
    assert "8 transcripts, 80 participant turns" in text and "## Without Qwen" in text
    assert "L2 is not shown to stay close" in text and "| L1 | 80 (100%) | 1.00 | +0.00 |" in text


def test_a_careless_coder_cannot_make_a_level_look_close(s, runs, tmp_path, monkeypatch):
    """Its low agreement pulls the ceiling down, and "minus ceiling" with it."""
    silent = {form: {d: {n: [] for n in t} for d, t in docs.items()}
              for form, docs in levels_of(make_docs()).items()}
    let_through(s, tmp_path, monkeypatch, "a", "b", "silent")
    text = s.main_study([*runs[:2], run_folder(tmp_path / "silent", "silent", silent)])
    assert "**Not testable:**" in text and "close to the ceiling" not in text


def test_practice_leaves_out_a_model_that_does_not_code(s, tmp_path):
    docs = make_docs()
    silent = {d: {n: [] for n in t} for d, t in docs.items()}
    broken = {d: {n: None if n == "2" else c for n, c in t.items()} for d, t in docs.items()}
    folders = [run_folder(tmp_path / m, m, {"original": x}, part="practice")
               for m, x in {"a": docs, "b": lose(docs, 0.1), "broken": broken, "silent": silent}.items()]
    rows = {r.split(" | ")[0][2:]: r for r in s.practice(folders).splitlines() if r.count("|") == 7}
    assert rows["a"].endswith("| yes |") and rows["b"].endswith("| yes |")
    assert rows["broken"].endswith("| **no** |") and rows["silent"].endswith("| **no** |")
    assert json.loads(s.outcome_file().read_text())["take_part"] == ["a", "b"]
    with pytest.raises(SystemExit, match="passed practice: a, b"):
        s.load_runs([run_folder(tmp_path / f"main_{m}", m, {"original": docs}) for m in ("a", "silent")],
                    "main")


@pytest.mark.parametrize("good,left", [(0.57, ["a", "b"]), (0.29, [])])
def test_one_bad_model_does_not_take_the_good_ones_down(s, good, left):
    pair = {frozenset("ab"): good, frozenset("ac"): 0.0, frozenset("bc"): float("nan")}
    assert s.select(["a", "b", "c"], pair)[0] == left


def test_a_model_without_any_usable_answer_is_reported_not_a_crash(s, tmp_path):
    docs = make_docs()
    nothing = {d: dict.fromkeys(t) for d, t in docs.items()}
    folders = [run_folder(tmp_path / m, m, {"original": x}, part="practice")
               for m, x in {"a": docs, "b": docs, "dead": nothing}.items()]
    text = s.practice(folders)
    assert "| dead | 100.0% | n/a | n/a | n/a | **no** |" in text and "| a, b | 1.00 |" in text


def test_unreadable_answers_drop_the_turn_and_too_many_stop_the_analysis(s, runs):
    data = json.loads((runs[1] / "codings.json").read_text())
    data["codings"]["L2"]["d3"]["4"] = None
    (runs[1] / "codings.json").write_text(json.dumps(data))
    coded = s.as_codings(s.load_runs(runs, "main"))
    assert s.drop_unreadable(coded) == 1
    assert all(4 not in c["d3", form] for c in coded.values() for form in ("original", "L1", "L3"))
    assert "79 participant turns" in s.main_study(runs)
    data["codings"]["L3"]["d3"] = dict.fromkeys(data["codings"]["L3"]["d3"])
    (runs[1] / "codings.json").write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="b at L3: 12.5%"):
        s.main_study(runs)


def test_runs_that_cannot_be_compared_are_refused(s, runs, tmp_path):
    codings = levels_of(make_docs())
    with pytest.raises(SystemExit, match="instructions"):
        s.load_runs([runs[0], run_folder(tmp_path / "c", "c", codings, instructions_sha1="x")], "main")
    with pytest.raises(SystemExit, match="digests"):
        s.load_runs([runs[0], run_folder(tmp_path / "d", "d", codings, digests={"d0 L2": "new"})], "main")
    with pytest.raises(SystemExit, match="different models"):
        s.load_runs([runs[0], run_folder(tmp_path / "e", "a_low", codings, model="a")], "main")


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """Three filled-in sheets: WORK in the second turn, but the people on L2 miss it."""
    from openpyxl import load_workbook
    s = script("ai_coding_agreement")
    let_through(s, tmp_path, monkeypatch, "good", "bad")
    docs = {"d1": "sounic", "d2": "anusha", "d3": "gopi"}  # who has it at L2
    keys = {}
    for coder in s.CODERS:
        path = tmp_path / "sample" / f"{coder}.xlsx"
        forms = [(d, "L2" if who == coder else "original", TEXT) for d, who in docs.items()]
        keys[coder] = write_sheet(path, forms, CODES)
        book = load_workbook(path)
        for i, (_, form, _) in enumerate(forms):
            book["coding"].cell(3 + 4 * i, 7, "x")  # NONE
            book["coding"].cell(5 + 4 * i, 5 if form == "original" else 7, "x")
        book.save(path)
    (tmp_path / "sample" / "manifest.json").write_text(json.dumps({"codes": CODES, "sheets": keys}))
    monkeypatch.setattr(s, "SHEETS", tmp_path / "sample")
    digests = {f"{k['doc_id']} {k['form']}": k["digest"] for key in keys.values() for k in key}

    def model(name, marks, **other):
        turns = {d: {"2": [], "4": marks} for d in docs}
        return run_folder(tmp_path / name, name, {"original": turns, "L2": turns},
                          **{"digests": digests} | other)
    return s, model


def test_the_human_check_judges_each_model_and_shows_the_drop_for_people(sample):
    s, model = sample
    text = s.human_check([model("good", ["WORK"]), model("bad", ["FEELINGS"])])
    assert "two people on the originals: 1.00" in text
    good, bad = (next(r for r in text.splitlines() if r.startswith(f"| {m} |")) for m in ("good", "bad"))
    assert good.endswith("| yes |") and bad.endswith("| **no** |")
    assert "| people | 1.00 | 0.00 | -1.00 |" in text


def test_the_human_check_refuses_other_texts(sample):
    s, model = sample
    with pytest.raises(SystemExit, match="different texts"):
        s.human_check([model(m, ["WORK"], digests={}) for m in ("good", "bad")])


def test_the_human_check_refuses_a_model_that_often_failed(sample):
    s, model = sample
    with pytest.raises(SystemExit, match="bad at original"):
        s.human_check([model("good", ["WORK"]), model("bad", None)])
