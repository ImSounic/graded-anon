"""The browser page writes the same sheet that Excel would (app/coding_page.py)."""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from openpyxl import load_workbook

from anon.coding import read_sheet, write_sheet

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import coding_page
from coding_page import Conflict, Server, SheetEditor, code_guide, make_handler

CODES = ["WORK", "FEELINGS"]
TEXT = "Person1: How are you?\nPerson2: =Tired: work is hard.\nPerson1: I see.\nPerson2: Bye."


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "a.xlsx"
    return path, write_sheet(path, [("EN_therapy_2", "L1", TEXT)], CODES)


EMPTY = {"marks": [], "note": ""}


def at(row, turn=None, transcript="T01"):
    return {"row": row, "transcript": transcript, "turn": turn or row - 1}


def put(editor, row, marks, note="", was=EMPTY):
    editor.mark(at(row), was, {"marks": marks, "note": note})


def excel(path, change):
    book = load_workbook(path)
    change(book["coding"])
    book.save(path)


def marks(path):
    return [r["marks"] for r in SheetEditor(path, CODES).rows() if r["coded"]]


def test_marks_reach_the_file_and_pass_the_checks(sheet):
    path, key = sheet
    editor = SheetEditor(path, CODES)
    assert [r["row"] for r in editor.rows() if r["coded"]] == [3, 5]
    put(editor, 3, ["WORK"])
    put(editor, 3, ["WORK", "FEELINGS"], "=not\x0b sure ", was={"marks": ["WORK"], "note": ""})
    put(editor, 5, ["NONE"])
    coded, problems = read_sheet(path, CODES, key)
    assert not problems
    assert coded == {("EN_therapy_2", "L1"): {2: {"WORK", "FEELINGS"}, 4: set()}}
    row = SheetEditor(path, CODES).rows()[1]
    assert row["marks"] == ["WORK", "FEELINGS"] and row["note"] == "=not sure"
    assert row["text"] == "=Tired: work is hard."
    put(editor, 3, [], was={"marks": ["FEELINGS", "WORK"], "note": "=not sure"})
    assert marks(path) == [[], ["NONE"]]
    assert [p.name for p in path.parent.iterdir()] == ["a.xlsx"]


@pytest.mark.parametrize("where,new,error", [
    (at(2), ["WORK"], Conflict), (at(1), ["WORK"], Conflict), (at(0), ["WORK"], Conflict),
    (at(99), ["WORK"], Conflict), (at(3, 4), ["WORK"], Conflict),
    (at(3, transcript="T02"), ["WORK"], Conflict),
    (at(3), ["NONE", "WORK"], ValueError), (at(3), ["OTHER"], ValueError)])
def test_wrong_rows_and_marks_are_refused(sheet, where, new, error):
    editor = SheetEditor(sheet[0], CODES)
    before = sheet[0].read_bytes()
    with pytest.raises(error):
        editor.mark(where, EMPTY, {"marks": new, "note": ""})
    assert sheet[0].read_bytes() == before


def test_marks_made_in_excel_meanwhile_are_kept(sheet):
    editor = SheetEditor(sheet[0], CODES)
    excel(sheet[0], lambda s: s.cell(5, 7, "x"))
    put(editor, 3, ["WORK"])
    assert marks(sheet[0]) == [["WORK"], ["NONE"]]
    excel(sheet[0], lambda s: s.cell(3, 8, "from Excel"))
    with pytest.raises(Conflict, match="another program"):  # the page does not know the note
        put(editor, 3, ["FEELINGS"], was={"marks": ["WORK"], "note": ""})
    excel(sheet[0], lambda s: s.delete_rows(2, 2))
    with pytest.raises(Conflict):
        put(editor, 3, ["FEELINGS"])


def test_a_failed_read_does_not_undo_excel_edits(sheet, monkeypatch):
    editor = SheetEditor(sheet[0], CODES)
    excel(sheet[0], lambda s: s.cell(5, 7, "x"))
    with monkeypatch.context() as m:
        m.setattr(coding_page, "load_workbook", lambda f: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            put(editor, 3, ["WORK"])
    put(editor, 3, ["WORK"])
    assert marks(sheet[0]) == [["WORK"], ["NONE"]]


def test_changed_columns_and_odd_cells_stay_refused(sheet):
    editor = SheetEditor(sheet[0], CODES)
    excel(sheet[0], lambda s: (s.cell(3, 5, "x"), s.cell(3, 7, "x")))
    with pytest.raises(Conflict, match="both NONE"):
        editor.rows()
    excel(sheet[0], lambda s: s.cell(3, 6, "?"))
    for _ in range(2):
        with pytest.raises(Conflict, match="F3"):
            put(editor, 3, ["WORK"])
    excel(sheet[0], lambda s: s.insert_cols(5))
    for _ in range(2):
        with pytest.raises(Conflict, match="columns"):
            put(editor, 5, ["WORK"])


@pytest.mark.parametrize("broken", ["replace", "unlink too"])
def test_a_failed_save_changes_nothing(sheet, monkeypatch, broken):
    editor = SheetEditor(sheet[0], CODES)

    def locked(*_, **__):
        raise PermissionError("in use")
    with monkeypatch.context() as m:
        m.setattr(coding_page.os, "replace", locked)
        if broken == "unlink too":
            m.setattr(Path, "unlink", locked)
        with pytest.raises(PermissionError):
            put(editor, 3, ["WORK"])
    assert editor.rows()[1]["marks"] == []
    put(editor, 3, ["FEELINGS"])
    assert marks(sheet[0]) == [["FEELINGS"], []]


@pytest.mark.parametrize("lock", ["~$a.xlsx", ".~lock.a.xlsx#"])
def test_a_sheet_open_elsewhere_is_not_saved(sheet, lock):
    editor = SheetEditor(sheet[0], CODES)
    file = sheet[0].with_name(lock)
    file.touch()
    with pytest.raises(PermissionError, match="delete the hidden file"):
        put(editor, 3, ["WORK"])
    file.unlink()
    put(editor, 3, ["WORK"])
    assert marks(sheet[0]) == [["WORK"], []]


def test_the_server_only_takes_saves_from_its_own_page(sheet):
    editor = SheetEditor(sheet[0], CODES)
    server = Server(("127.0.0.1", 0), None)
    port = server.server_address[1]
    server.RequestHandlerClass = make_handler(editor, {"sheet": "mine"}, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(sheet="mine", now=None, **headers):
        now = now or {"marks": ["WORK"], "note": ""}
        body = json.dumps({"sheet": sheet, "at": at(3), "was": EMPTY, "now": now}).encode()
        headers = {"Content-Type": "application/json"} | headers
        request = urllib.request.Request(f"http://127.0.0.1:{port}/mark", body, headers)
        try:
            return urllib.request.urlopen(request, timeout=5).status
        except urllib.error.HTTPError as e:
            assert json.loads(e.read())["error"]
            return e.code
    try:
        assert post(**{"Content-Type": "text/plain"}) == 403
        assert post(Host="evil.example") == 403
        assert post(sheet="another") == 409  # a tab left open from the pilot
        assert marks(sheet[0]) == [[], []]
        assert post() == 200
        assert post() == 200  # the same save again, when the answer to the first was lost
        assert post(now={"marks": ["FEELINGS"], "note": ""}) == 409  # a tab that is behind
        assert post(now=5) == 500
        assert marks(sheet[0]) == [["WORK"], []]
    finally:
        server.shutdown()
        server.server_close()


def test_no_note_can_make_the_sheet_unreadable(sheet, monkeypatch):
    editor = SheetEditor(sheet[0], CODES)
    put(editor, 3, ["WORK"], "a\ufffeb\uffff\ud800\x01 \U0001f600\nline two")
    assert SheetEditor(sheet[0], CODES).rows()[1]["note"] == "ab \U0001f600\nline two"
    # Whatever else might slip through is caught before it replaces the sheet.
    monkeypatch.setattr(coding_page, "INVISIBLE", coding_page.re.compile("(?!)"))
    with pytest.raises(Exception, match="not well-formed|invalid"):
        put(editor, 5, ["WORK"], "bad \ufffe")
    assert marks(sheet[0]) == [["WORK"], []]


def test_the_guide_comes_from_the_codebook():
    text = (Path(__file__).parents[1] / "docs" / "codebook.md").read_text(encoding="utf-8")
    guide = code_guide(text, ["HOPES", "NEW"])
    assert guide[0]["name"] == "wishes and expectations" and guide[0]["examples"]
    assert "Steps" not in guide[0]["text"] and guide[1]["text"] == ""
