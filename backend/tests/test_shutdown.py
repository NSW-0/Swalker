import tempfile
import threading

import psutil
import pytest

from app import shutdown
from app.api import shutdown as route
from app.api.uploads import delete_leftovers
from app.shutdown import FRONTEND_DIR, to_close, window_of

VITE = [f"{FRONTEND_DIR}/node_modules/.bin//../vite/bin/vite.js"]


class Proc:
    """A process tree without processes."""

    def __init__(self, pid, command, parent=None):
        self.pid, self.command, self.parent, self.kids = pid, command, parent, []
        if parent:
            parent.kids.append(self)

    def cmdline(self):
        if self.command is None:
            raise psutil.AccessDenied(self.pid)
        return self.command

    def parents(self):
        return [self.parent, *self.parent.parents()] if self.parent else []

    def children(self, recursive=False):
        return [p for kid in self.kids for p in (kid, *kid.children())]


def window(pid, command, parent=None):
    return Proc(pid, ["C:\\WINDOWS\\system32\\cmd.exe", "/k", command], parent)


def test_closes_the_windows_start_bat_opened():
    launcher = Proc(1, ["cmd.exe", "/c", "start.bat"])
    site = window(10, "npm run dev", launcher)
    npm = Proc(11, ["node", "npm-cli.js", "run", "dev"], site)
    vite = Proc(12, ["node", *VITE], npm)
    phone = window(20, "npm run phone", launcher)
    phone_vite = Proc(21, ["node", *VITE, "preview", "--config", "vite.phone.config.ts"], phone)
    backend = window(30, ".venv\\Scripts\\python -m uvicorn app.main:create_app --factory --port 8000", launcher)
    python = Proc(31, ["python", "-m", "uvicorn", "app.main:create_app"], backend)
    secret = Proc(99, None)

    everything = [launcher, site, npm, vite, phone, phone_vite, backend, python, secret]
    assert [p.pid for p in to_close(everything)] == [10, 11, 12, 20, 21]  # the backend closes itself, last
    assert window_of(python) is backend


def test_leaves_other_terminals_and_projects_alone():
    terminal = Proc(1, ["C:\\WINDOWS\\system32\\cmd.exe"])
    mine = Proc(2, ["node", *VITE], Proc(3, ["node", "npm-cli.js", "run", "dev"], terminal))
    kept_open = Proc(4, ["cmd.exe", "/k", "cd projects"])
    other = Proc(5, ["node", "C:/other/frontend/node_modules/vite/bin/vite.js"], window(6, "npm run dev"))
    editor = Proc(7, ["code.exe", f"{FRONTEND_DIR}/vite.config.ts"], kept_open)
    assert [p.pid for p in to_close([terminal, mine, kept_open, other, editor])] == [2]
    assert window_of(mine) is None


def test_only_the_about_page_can_close_it(client, monkeypatch):
    closed = threading.Event()
    monkeypatch.setattr(route, "ANSWER_FIRST_SECONDS", 0)
    monkeypatch.setattr(shutdown, "close_swalker", lambda state: closed.set())

    refused = client.post("/api/shutdown")
    assert refused.status_code == 403 and refused.json()["error"] == "not_allowed"
    # What a browser asks first when another website tries to send the header.
    asked = client.options(
        "/api/shutdown",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-swalker",
        },
    )
    assert "access-control-allow-origin" not in asked.headers
    assert not closed.wait(0.1)

    assert client.post("/api/shutdown", headers={"X-Swalker": "shutdown"}).status_code == 202
    assert closed.wait(5)


class Exited(BaseException):
    pass


def test_waits_for_the_archive_and_always_stops(client, monkeypatch):
    state = client.app.state.swalker
    done = []

    def stop(code):
        # Nothing can be half written once it stops.
        done.append(state.store._lock.locked() and state.pipeline._lock.locked())
        raise Exited

    def broken(_):
        raise RuntimeError("no process list")

    monkeypatch.setattr(shutdown.os, "_exit", stop)
    monkeypatch.setattr(shutdown, "delete_leftovers", lambda: None)
    monkeypatch.setattr(shutdown, "to_close", broken)
    with pytest.raises(Exited):
        shutdown.close_swalker(state)
    assert done == [True]


def test_unfinished_uploads_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    (tmp_path / "swalker_abc.mp4").write_bytes(b"walk")
    (tmp_path / "swalker_notes.txt").write_text("not an upload")
    (tmp_path / "holiday.mp4").write_bytes(b"someone else's")
    delete_leftovers()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["holiday.mp4", "swalker_notes.txt"]
