"""Filming with the phone: the PC opens a session and shows its address as a QR code, the phone films
and sends the clip, and the PC follows the identify job that starts. One session, one clip."""

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.ml.silhouettes import WalkerTracker

MAX_CAPTURES = 50


@dataclass
class Capture:
    id: str
    status: str = "waiting"  # waiting | connected | recording | received
    clip_name: str | None = None
    job_id: str | None = None
    expires: float = 0.0
    # Follows one person through the preview, as the analysis does through the clip.
    tracker: WalkerTracker = field(default_factory=WalkerTracker)

    def public(self) -> dict[str, Any]:
        return {"captureId": self.id, "status": self.status, "clipName": self.clip_name, "jobId": self.job_id}


@dataclass
class CaptureStore:
    ttl_seconds: float
    clock: Any = time.monotonic
    _captures: dict[str, Capture] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def create(self) -> Capture:
        with self._lock:
            self._prune()
            while len(self._captures) >= MAX_CAPTURES:
                self._captures.pop(next(iter(self._captures)))  # oldest first
            # The id is the only key to the session, so it has to be unguessable (uuid4 is).
            capture = Capture(id=uuid.uuid4().hex, expires=self.clock() + self.ttl_seconds)
            self._captures[capture.id] = capture
            return capture

    def get(self, capture_id: str) -> Capture | None:
        with self._lock:
            self._prune()
            return self._captures.get(capture_id)

    def set_status(self, capture: Capture, status: str) -> None:
        with self._lock:
            if capture.status == "received":
                return  # the clip is in; a late message from the phone changes nothing
            capture.status = status
            # The analysis starts fresh on the clip's first frame, so the preview does too.
            if status == "recording":
                capture.tracker = WalkerTracker()

    def receive(self, capture: Capture, clip_name: str, start_job: Callable[[], str]) -> bool:
        """The clip arrived: starts its job, once. False if this session already has a clip."""
        with self._lock:
            if capture.status == "received":
                return False
            capture.job_id = start_job()
            capture.clip_name = clip_name
            capture.status = "received"
            return True

    def remove(self, capture_id: str) -> None:
        with self._lock:
            self._captures.pop(capture_id, None)

    def _prune(self) -> None:
        now = self.clock()
        for key in [k for k, c in self._captures.items() if c.expires <= now]:
            del self._captures[key]
