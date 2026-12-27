"""The attack runner must never lose saved answers."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from anon.attack.attacker import AttributeAttacker
from anon.data.ratbench import RatBenchItem


def script(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synthpai, ratbench = script("run_attack_synthpai"), script("run_attack_ratbench")

ANSWER = '{"guesses": [{"attribute": "sex", "guesses": ["female"]}]}'


class Server:
    """Stands in for the chat client; `alive` says how many requests it answers."""

    def __init__(self, alive=99, content=ANSWER, finish="stop"):
        self.alive, self.content, self.finish, self.calls = alive, content, finish, 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.alive:
            raise RuntimeError("server gone")
        return SimpleNamespace(content=self.content, finish_reason=self.finish, model="m",
                               seconds=1.0, usage={}, reasoning="")


@pytest.fixture(params=["synthpai", "ratbench"])
def run(request, tmp_path, monkeypatch):
    """Both scripts, each with six people; they share the loop, so both must pass every test."""
    if request.param == "synthpai":
        module, out = synthpai, "synthpai_original_attack_m_v1"
        people = [SimpleNamespace(author=f"p{i}", text=f"text {i}", attributes={"sex": "female"})
                  for i in range(6)]
        monkeypatch.setattr(module, "load_synthpai_authors", lambda: people)
    else:
        module, out = ratbench, "ratbench_d123_original_attack_m_ratbench_v1"
        people = [RatBenchItem(f"p{i}", f"text {i}", "chat", 1, "english", {"sex": "Female"}, {}, {})
                  for i in range(6)]
        monkeypatch.setattr(module, "load_ratbench", lambda *a, **k: people)
    monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    out = tmp_path / "attacks" / out

    def go(*args, server=None):
        server = server or Server()
        monkeypatch.setattr("anon.attack.attacker.ChatClient", lambda *a, **k: server)
        module.main(["--model", "m", *args])
        return server

    go.responses, go.scores = out / "responses.jsonl", out / "scores.json"
    return go


def test_replay_with_other_settings_keeps_the_saved_answers(run):
    run("--max-output-tokens", "8192")
    before = run.responses.read_bytes()
    with pytest.raises(SystemExit, match="max-output-tokens"):
        run("--replay", str(run.responses))
    assert run.responses.read_bytes() == before
    run("--replay", str(run.responses), "--max-output-tokens", "8192")
    assert run.responses.read_bytes() == before
    assert json.loads(run.scores.read_text())["n_subjects"] == 6


def test_a_second_run_does_not_overwrite_the_first(run):
    run("--limit", "2")
    before = run.responses.read_bytes()
    with pytest.raises(SystemExit, match="--resume"):
        run()
    assert run.responses.read_bytes() == before


def test_stopping_early_reports_it_and_resume_asks_only_for_the_rest(run):
    with pytest.raises(SystemExit, match="stopped early with 2 of 6"):
        run(server=Server(alive=2))
    assert json.loads(run.scores.read_text())["n_failed"] == 3
    assert run("--resume", str(run.responses)).calls == 4
    assert len(run.responses.read_text().splitlines()) == 6


@pytest.mark.parametrize("content, finish, expected", [
    ("", "length", (6, 6, 0)), ('{"guesses": [{"attr', "length", (6, 6, 0)),
    ('{"guesses": []}', "stop", (0, 0, 6))])
def test_unreadable_answers_are_told_apart_from_no_guesses(run, content, finish, expected):
    run(server=Server(content=content, finish=finish))
    s = json.loads(run.scores.read_text())
    assert (s["n_truncated"], s["n_unreadable"], s["n_no_guesses"]) == expected


def test_sampling_settings_get_their_own_key_and_folder():
    make = AttributeAttacker
    messages = [{"role": "user", "content": "x"}]
    plain, low, warm = make("m"), make("m", reasoning_effort="low"), make("m", temperature=1.0)
    assert len({a._key(messages) for a in (plain, low, warm)}) == 3
    assert [a.name for a in (plain, low, warm)] == ["attack_m_v1", "attack_m_v1_low", "attack_m_v1_t1"]


@pytest.mark.parametrize("mode", ["--resume", "--replay"])
def test_a_partial_copy_cannot_replace_a_fuller_file(run, tmp_path, mode):
    run()
    before = run.responses.read_bytes()
    copy = tmp_path / "partial.jsonl"
    copy.write_bytes(b"".join(before.splitlines(keepends=True)[:2]))
    with pytest.raises(SystemExit, match="would lose"):
        run(mode, str(copy))
    assert run.responses.read_bytes() == before


def test_resume_survives_a_line_cut_inside_a_character(run):
    run()
    lines = run.responses.read_bytes().splitlines(keepends=True)
    run.responses.write_bytes(b"".join(lines[:5]) + '{"key": "é'.encode()[:-1])
    assert run("--resume", str(run.responses)).calls == 1
    assert len(run.responses.read_text().splitlines()) == 6
