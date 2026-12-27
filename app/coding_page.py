"""A page in the browser to fill in a coding sheet, one turn at a time (RQ2, usefulness).

    uv run python app/coding_page.py anusha --pilot
    uv run python app/coding_page.py anusha

It reads and writes data/coding/[pilot/ or sample/]<coder>.xlsx, the same file as in Excel, and saves
after every click, so you can stop at any time and go on later. It runs on this computer
only and sends nothing anywhere. Close the sheet in Excel first.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from openpyxl import load_workbook

from anon import DATA_DIR
from anon.coding import CODERS, INFO, NONE, PARTICIPANT

PAGE = Path(__file__).with_name("coding_page.html")
CODEBOOK = DATA_DIR.parent / "docs" / "codebook.md"
# Characters an xlsx file cannot hold. The page removes the same ones.
INVISIBLE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def code_guide(codebook: str, codes: list[str]) -> list[dict]:
    """Name, definition and examples of each code, from the codebook's own text."""
    guide = {}
    for part in re.split(r"^(?=#{2,3} )", codebook, flags=re.MULTILINE):
        head = re.match(r"### `([A-Z]+)`: (.+)", part)
        if head:
            lines = [x.strip().replace("`", "") for x in part.split("\n")[1:] if x.strip()]
            guide[head[1]] = {"name": head[2].strip(),
                              "text": " ".join(x for x in lines if not x.startswith("- ")),
                              "examples": [x[2:] for x in lines if x.startswith("- ")]}
    return [{"code": c, **guide.get(c, {"name": "", "text": "", "examples": []})}
            for c in codes]


class Conflict(Exception):
    """The sheet is not what the page thinks it is; the page has to be loaded again."""


class SheetEditor:
    """One coding sheet, saved after every change."""

    def __init__(self, path: Path, codes: list[str]):
        self.path = path
        self.columns = [*codes, NONE]
        self.note_column = len(INFO) + len(self.columns) + 1
        self.lock = threading.Lock()
        self.stamp = None  # which version of the file is in memory; None: read it again
        self._refresh()

    def _file_stamp(self) -> tuple[int, int]:
        stat = self.path.stat()
        return stat.st_mtime_ns, stat.st_size

    def _refresh(self) -> None:
        """Read the file if it changed, for example in Excel, so that nothing is overwritten.

        Nothing is kept from a read that fails, or the next save would undo those changes.
        """
        stamp = self._file_stamp()
        if stamp == self.stamp:
            return
        self.stamp = None
        with self.path.open("rb") as f:  # closed again at once, also when reading fails
            book = load_workbook(f)
        sheet = book["coding"]
        header = [c.value for c in sheet[1]][:self.note_column]
        if header != [*INFO, *self.columns, "note"]:
            raise Conflict(f"The columns of {self.path.name} were changed: {header}")
        self.book, self.sheet, self.stamp = book, sheet, stamp

    def _read(self, row: int) -> tuple[list[str], str]:
        """(marks, note) of a row; anything but x is refused, not silently dropped."""
        marks = []
        for i, code in enumerate(self.columns, start=len(INFO) + 1):
            cell = self.sheet.cell(row, i)
            value = str(cell.value or "").strip()
            if value.lower() == "x":
                marks.append(code)
            elif value:
                raise Conflict(f"Cell {cell.coordinate} of {self.path.name} holds {value!r}. "
                               "Only x is allowed: correct it in Excel first.")
        if NONE in marks and len(marks) > 1:
            raise Conflict(f"Row {row} of {self.path.name} has both {NONE} and a code. "
                           "Correct it in Excel first.")
        return marks, str(self.sheet.cell(row, self.note_column).value or "")

    def rows(self) -> list[dict]:
        with self.lock:
            self._refresh()
            out = []
            for row in range(2, self.sheet.max_row + 1):
                name, turn, speaker, text = (self.sheet.cell(row, c + 1).value
                                             for c in range(len(INFO)))
                if name is None:
                    continue
                if not isinstance(turn, (int, float)):
                    raise Conflict(f"Row {row} of {self.path.name} is not a transcript row.")
                marks, note = self._read(row)
                out.append({"row": row, "transcript": str(name).strip(), "turn": int(turn),
                            "coded": speaker == PARTICIPANT, "text": str(text or ""),
                            "marks": marks, "note": note})
            return out

    def check_not_open(self) -> None:
        """Refuse while Excel or LibreOffice has the sheet open, by the lock file they make."""
        for lock in (f"~${self.path.name}", f".~lock.{self.path.name}#"):
            if self.path.with_name(lock).exists():
                raise PermissionError(
                    f"The sheet is open in Excel or LibreOffice. Close it there first. If it is "
                    f"not open, delete the hidden file {lock} in {self.path.parent}.")

    def _check_file(self, path: Path) -> None:
        """Read a saved file back, so that an unreadable one never replaces the sheet."""
        with path.open("rb") as f:
            rows = load_workbook(f, read_only=True)["coding"].iter_rows(values_only=True)
            if sum(1 for _ in rows) != self.sheet.max_row:
                raise ValueError("the saved file is not complete")

    def mark(self, at: dict, was: dict, now: dict) -> None:
        """Change one turn: `at` is its row, transcript and turn; `was` and `now` hold marks
        and note. Refused when the file no longer holds that turn there, or not as it was."""
        marks, row = now["marks"], at["row"]
        note = INVISIBLE.sub("", now["note"]).strip()
        if not set(marks) <= set(self.columns) or (NONE in marks and len(marks) > 1):
            raise ValueError(f"these marks cannot go together: {marks}")
        with self.lock:
            self.check_not_open()
            self._refresh()
            name, turn, speaker = (self.sheet.cell(max(row, 1), c + 1).value for c in range(3))
            if (str(name or "").strip(), turn, speaker) != (at["transcript"], at["turn"],
                                                            PARTICIPANT):
                raise Conflict("The rows of the sheet were changed in another program.")
            marks_there, note_there = self._read(row)
            if (set(marks_there), note_there) == (set(marks), note):
                return  # saved before, but the page never got the answer
            if (set(marks_there), note_there) != (set(was["marks"]), was["note"]):
                raise Conflict("This row was changed in another program or tab.")
            part = self.path.with_name(f".{self.path.stem}.part.xlsx")
            try:
                for i, code in enumerate(self.columns, start=len(INFO) + 1):
                    self.sheet.cell(row, i).value = "x" if code in marks else None
                cell = self.sheet.cell(row, self.note_column)
                cell.value = note or None
                if note:
                    cell.data_type = "s"  # a note that starts with "=" is text
                # Written beside the sheet and swapped in: a crash cannot leave half a file.
                self.book.save(part)
                self._check_file(part)
                os.replace(part, self.path)
                self.stamp = self._file_stamp()
            except BaseException:
                self.stamp = None  # what is in memory is not in the file: read it again
                with contextlib.suppress(OSError):
                    part.unlink(missing_ok=True)
                raise


class Server(ThreadingHTTPServer):
    # On Windows this option lets two programs share a port, so that a click could reach the
    # wrong sheet.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def make_handler(editor: SheetEditor, info: dict, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: dict | bytes) -> None:
            page = isinstance(body, bytes)
            data = body if page else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type",
                             "text/html; charset=utf-8" if page else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def answer(self, make) -> None:
            """Reply with make(); an error is told to the page. 409: load the page again."""
            try:
                status, body = 200, make()
            except Conflict as e:
                status, body = 409, {"error": str(e)}
            except PermissionError as e:  # with an errno it comes from Windows, not from us
                status, body = 423, {"error": "The sheet is open in another program. Close it "
                                              "there first." if e.errno else str(e)}
            except Exception as e:  # noqa: BLE001 - whatever it is, the coder must see it
                status, body = 500, {"error": f"{type(e).__name__}: {e}"}
            self.reply(status, body)

        def do_GET(self) -> None:
            if self.headers.get("Host") not in hosts:
                self.reply(403, {"error": "refused"})
            elif self.path == "/":
                self.reply(200, PAGE.read_bytes())
            elif self.path == "/state":
                self.answer(lambda: {**info, "rows": editor.rows()})
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            # Another website open in the same browser must not be able to change the sheet.
            if (self.headers.get("Host") not in hosts or self.path != "/mark"
                    or self.headers.get("Content-Type") != "application/json"):
                self.reply(403, {"error": "refused"})
                return
            sent = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.answer(lambda: self.mark(json.loads(sent)))

        def mark(self, sent: dict) -> dict:
            if sent["sheet"] != info["sheet"]:
                raise Conflict("This page belongs to another sheet than the one now open.")
            editor.mark(sent["at"], sent["was"], sent["now"])
            return {}

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("coder", choices=CODERS)
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--pilot", action="store_const", dest="part", const="pilot")
    part.add_argument("--sample", action="store_const", dest="part", const="sample")
    parser.add_argument("--folder", type=Path, default=DATA_DIR / "coding")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    folder = args.folder / args.part if args.part else args.folder
    path = folder / f"{args.coder}.xlsx"
    if not path.exists() or not (folder / "manifest.json").exists():
        parser.error(f"{path} not found" + ("" if args.part else "; add --pilot or --sample"))
    codes = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["codes"]
    info = {"sheet": str(path.resolve()), "coder": args.coder, "part": args.part, "none": NONE,
            "codes": code_guide(CODEBOOK.read_text(encoding="utf-8"), codes)}
    try:
        editor = SheetEditor(path, codes)
        editor.check_not_open()
        editor.rows()
    except Exception as e:  # noqa: BLE001 - a damaged or locked file: say so, no traceback
        parser.error(f"{path} cannot be used: {e}")
    try:
        server = Server(("127.0.0.1", args.port), make_handler(editor, info, args.port))
    except OSError:
        parser.error(f"port {args.port} is in use, probably by another coding page: stop that "
                     f"one with Ctrl+C, or add --port {args.port + 1}")
    url = f"http://127.0.0.1:{args.port}"
    print(f"Coding {path}\nOpen {url}   (stop with Ctrl+C; everything is saved as you go)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
