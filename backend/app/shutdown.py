"""Closing Swalker from the About page: the site's servers and the terminal windows start.bat opened.

A server that someone started in a terminal of their own is stopped, but their terminal stays open.
"""

import ctypes
import logging
import os
import sys
from collections.abc import Iterable
from pathlib import Path

import psutil

from app.api.uploads import delete_leftovers
from app.config import BACKEND_DIR
from app.state import AppState

log = logging.getLogger("swalker")

FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
# What start.bat's windows run ("cmd /k <command>").
WINDOW_COMMANDS = ("npm run dev", "npm run phone", "uvicorn app.main:create_app")
WAIT_SECONDS = 15.0  # for a clip being analysed (about 2 s on a GPU)


def command_line(proc: psutil.Process) -> str:
    try:
        return " ".join(proc.cmdline())
    except psutil.Error:  # gone, or another user's
        return ""


def is_our_vite(proc: psutil.Process, frontend: Path = FRONTEND_DIR) -> bool:
    """A Vite server (the site's or the phone's) of this copy of Swalker, not of another project."""
    command = command_line(proc).replace("\\", "/").lower()
    modules = f"{frontend.as_posix()}/node_modules/".lower()
    return modules in command and "vite.js" in command


def window_of(proc: psutil.Process) -> psutil.Process | None:
    """The start.bat window a server runs in, if it runs in one."""
    try:
        parents = proc.parents()
    except psutil.Error:
        return None
    for parent in parents:
        command = command_line(parent).lower()
        if "cmd" in command.split("/k")[0] and "/k" in command and any(c in command for c in WINDOW_COMMANDS):
            return parent
    return None


def to_close(processes: Iterable[psutil.Process]) -> list[psutil.Process]:
    """The frontend's servers with everything in their windows, each window before what runs in it."""
    found: dict[int, psutil.Process] = {}
    for proc in processes:
        if not is_our_vite(proc):
            continue
        top = window_of(proc) or proc
        try:
            family = [top, *top.children(recursive=True)]
        except psutil.Error:
            family = [proc]
        found.update({p.pid: p for p in family})
    return list(found.values())


def end(proc: psutil.Process) -> None:
    try:
        if sys.platform != "win32":
            proc.terminate()
            return
        # Exit code 0, which psutil can't give: Windows Terminal keeps a window open when what ran in
        # it ended with an error.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(0x0001, False, proc.pid)  # PROCESS_TERMINATE
        if handle:
            kernel32.TerminateProcess(handle, 0)
            kernel32.CloseHandle(handle)
    except psutil.Error:
        pass  # already gone


def close_swalker(state: AppState) -> None:
    """Ends the frontend's servers, then this process. Does not return."""
    try:
        state.executor.shutdown(wait=False, cancel_futures=True)
        if state.pipeline is not None:
            state.pipeline.hold(WAIT_SECONDS)
        state.store.hold()  # never stop between writing the vectors and the index
        delete_leftovers()
        for proc in to_close(psutil.process_iter()):
            end(proc)
        if window := window_of(psutil.Process()):
            end(window)
    except Exception:  # whatever went wrong, the backend still has to stop
        log.exception("closing the other windows failed")
    finally:
        os._exit(0)
