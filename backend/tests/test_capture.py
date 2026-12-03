import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.captures import CaptureStore
from app.main import create_app
from app.ml import silhouettes
from app.ml.silhouettes import WalkerTracker, clip_timing
from tests.conftest import FakeEmbedder, FakePipeline, FakeSegmenter, identify, video
from tests.test_jobs import Clock


class FakeFinder:
    """Finds someone in bright pictures only, and remembers the tracker it was given."""

    def __init__(self):
        self.trackers = []

    def find(self, frame, tracker):
        self.trackers.append(tracker)
        return [0.25, 0.1, 0.5, 0.9] if frame.mean() > 100 else None


@pytest.fixture
def finder():
    return FakeFinder()


@pytest.fixture
def client(settings, finder):
    settings.phone_url = "https://192.168.1.5:5174/"
    pipeline = FakePipeline(FakeSegmenter(), FakeEmbedder(), settings)
    with TestClient(create_app(settings, pipeline=pipeline, finder=finder)) as c:
        yield c


def jpeg(level: int = 200) -> dict:
    ok, data = cv2.imencode(".jpg", np.full((36, 64, 3), level, np.uint8))
    assert ok
    return {"frame": ("frame.jpg", data.tobytes(), "image/jpeg")}


def open_session(client) -> str:
    res = client.post("/api/capture")
    assert res.status_code == 201, res.json()
    return f"/api/capture/{res.json()['captureId']}"


def test_session_from_qr_to_verdict(client):
    body = client.post("/api/capture").json()
    assert body["status"] == "waiting" and len(body["captureId"]) == 32
    assert body["phoneUrl"] == f"https://192.168.1.5:5174/film/{body['captureId']}"
    assert body["phoneServerUp"] is True  # not checked for a custom address
    url = f"/api/capture/{body['captureId']}"

    for status in ("connected", "recording"):
        assert client.post(f"{url}/status", json={"status": status}).json() == {"status": status}
        assert client.get(url).json()["status"] == status

    assert client.post(f"{url}/video", files=video(b"walk-a", "phone.webm")).status_code == 202
    received = client.get(url).json()
    assert received["status"] == "received" and received["clipName"] == "phone.webm"

    for _ in range(1000):
        job = client.get(f"/api/identify/{received['jobId']}/status").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.01)
    # Same clip, filmed or uploaded: the same verdict.
    uploaded = identify(client, b"walk-a", "phone.webm")["result"]
    for key in ("clipName", "framesWithPerson", "framesUsed", "isMatch", "querySilhouettes"):
        assert job["result"][key] == uploaded[key]


def test_preview_frames_give_the_walkers_box(client, finder):
    url = open_session(client)
    assert client.post(f"{url}/frame", files=jpeg()).json() == {"box": [0.25, 0.1, 0.5, 0.9]}
    assert client.post(f"{url}/frame", files=jpeg(0)).json() == {"box": None}
    assert finder.trackers[0] is finder.trackers[1]  # one person is followed across the frames
    client.post(f"{url}/status", json={"status": "recording"})
    client.post(f"{url}/frame", files=jpeg())
    assert finder.trackers[2] is not finder.trackers[0]  # filming starts fresh, like the analysis

    broken = client.post(f"{url}/frame", files={"frame": ("f.jpg", b"not a picture", "image/jpeg")})
    assert broken.status_code == 422 and broken.json()["error"] == "bad_frame"
    empty = client.post(f"{url}/frame", files={"frame": ("f.jpg", b"", "image/jpeg")})
    assert empty.status_code == 422 and empty.json()["error"] == "bad_frame"
    huge = client.post(f"{url}/frame", files={"frame": ("f.jpg", b"x" * (1024 * 1024 + 1), "image/jpeg")})
    assert huge.status_code == 413 and huge.json()["error"] == "file_too_large"


def test_a_session_takes_one_clip(client):
    url = open_session(client)
    # A refused clip doesn't use the session up: the phone can film again.
    wrong = client.post(f"{url}/video", files=video(b"x", "walk.txt"))
    assert wrong.status_code == 415 and client.get(url).json()["status"] == "waiting"
    assert client.post(f"{url}/video", files=video()).status_code == 202
    job_id = client.get(url).json()["jobId"]

    second = client.post(f"{url}/video", files=video(b"walk-b"))
    assert second.status_code == 409 and second.json()["error"] == "already_sent"
    assert client.post(f"{url}/status", json={"status": "recording"}).json() == {"status": "received"}
    assert client.get(url).json()["jobId"] == job_id


def test_closed_and_unknown_sessions(client):
    url = open_session(client)
    assert client.delete(url).status_code == 204
    calls = [
        client.get(url),
        client.post(f"{url}/status", json={"status": "connected"}),
        client.post(f"{url}/frame", files=jpeg()),
        client.post(f"{url}/video", files=video()),
    ]
    assert [(r.status_code, r.json()["error"]) for r in calls] == [(404, "capture_expired")] * 4
    bad = client.post(f"{open_session(client)}/status", json={"status": "received"})
    assert bad.status_code == 422  # only the clip itself makes a session received


def test_no_session_without_a_model_or_a_network(client, settings, monkeypatch):
    settings.phone_url = ""
    monkeypatch.setattr("app.api.capture.lan_ip", lambda: "10.0.0.7")
    monkeypatch.setattr("app.api.capture.phone_server_up", lambda _: False)
    body = client.post("/api/capture").json()
    assert body["phoneUrl"].startswith("https://10.0.0.7:5174/film/") and body["phoneServerUp"] is False

    monkeypatch.setattr("app.api.capture.lan_ip", lambda: None)
    offline = client.post("/api/capture")
    assert offline.status_code == 503 and offline.json()["error"] == "no_network"

    client.app.state.swalker.pipeline = None
    assert client.post("/api/capture").json()["error"] == "model_not_loaded"


def test_sessions_expire():
    clock = Clock()
    captures = CaptureStore(ttl_seconds=60, clock=clock)
    capture = captures.create()
    assert captures.get(capture.id) is capture and isinstance(capture.tracker, WalkerTracker)
    clock.now = 61
    assert captures.get(capture.id) is None


class FakeVideo:
    """30 fps for 2 seconds, in a file that says `fps`."""

    def __init__(self, fps):
        self.fps, self.frame = fps, -1

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: 2000.0 if self.fps > 240 else 60.0,
            cv2.CAP_PROP_POS_MSEC: self.frame * 1000 / 30,
        }[prop]

    def grab(self):
        self.frame += 1
        return self.frame < 60

    def release(self):
        pass


@pytest.mark.parametrize(
    ("reported", "expected"),
    [(1000.0, 30.0), (25.0, 25.0), (60.0, 60.0), (240.0, 240.0), (0.0, 0.0)],
)
def test_browser_recordings_that_say_1000_fps_are_measured(monkeypatch, tmp_path, reported, expected):
    monkeypatch.setattr(silhouettes.cv2, "VideoCapture", lambda _: FakeVideo(reported))
    frames, fps = clip_timing(tmp_path / "clip.webm")
    assert frames == 60 and fps == pytest.approx(expected)
