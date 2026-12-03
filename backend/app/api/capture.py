"""Filming with the phone (app/captures.py). The PC uses the first three routes. The phone uses the
last three, and they are the only ones its server passes on (frontend/vite.phone.config.ts)."""

import socket
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Response, UploadFile
from pydantic import BaseModel

from app.api.identify import start_job
from app.api.uploads import save_upload
from app.captures import Capture
from app.config import Settings
from app.errors import ApiError
from app.state import AppState, get_state

router = APIRouter()
MAX_FRAME_BYTES = 1024 * 1024  # a 640 px preview JPEG is about 50 KB


def find_capture(state: AppState, capture_id: str) -> Capture:
    capture = state.captures.get(capture_id)
    if capture is None:
        raise ApiError("capture_expired", "This filming session has ended. Show a new QR code.", 404)
    return capture


def lan_ip() -> str | None:
    """This computer's address on the Wi-Fi. Connecting a UDP socket sends nothing; it only makes the
    system choose the network it would use."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        except OSError:
            return None
    return None if ip.startswith(("127.", "169.254.", "0.")) else ip


def phone_base_url(settings: Settings) -> str:
    if settings.phone_url:
        return settings.phone_url.rstrip("/")
    ip = lan_ip()
    if ip is None:
        raise ApiError("no_network", "This computer isn't on a network a phone could reach.", 503)
    return f"https://{ip}:{settings.phone_port}"


def phone_server_up(settings: Settings) -> bool:
    """Whether the phone's web server (npm run phone) is running. Not checked for a custom address."""
    if settings.phone_url:
        return True
    try:
        with socket.create_connection(("127.0.0.1", settings.phone_port), timeout=0.5):
            return True
    except OSError:
        return False


# ── PC ───────────────────────────────────────────────────────────────


@router.post("/capture", status_code=201)
def open_capture(state: AppState = Depends(get_state)):
    # What would stop the investigation is said now, not after the walk was filmed.
    state.require_pipeline()
    state.store.require_compatible()
    base = phone_base_url(state.settings)
    capture = state.captures.create()
    return {
        **capture.public(),
        "phoneUrl": f"{base}/film/{capture.id}",
        "phoneServerUp": phone_server_up(state.settings),
    }


@router.get("/capture/{capture_id}")
def capture_status(capture_id: str, state: AppState = Depends(get_state)):
    return find_capture(state, capture_id).public()


@router.delete("/capture/{capture_id}", status_code=204)
def close_capture(capture_id: str, state: AppState = Depends(get_state)):
    state.captures.remove(capture_id)
    return Response(status_code=204)


# ── phone ────────────────────────────────────────────────────────────


class PhoneStatus(BaseModel):
    status: Literal["connected", "recording"]


@router.post("/capture/{capture_id}/status")
def phone_status(capture_id: str, body: PhoneStatus, state: AppState = Depends(get_state)):
    capture = find_capture(state, capture_id)
    state.captures.set_status(capture, body.status)
    return {"status": capture.status}


@router.post("/capture/{capture_id}/frame")
def preview_frame(capture_id: str, frame: UploadFile = File(...), state: AppState = Depends(get_state)):
    """Where the walker is in one preview picture: [x1, y1, x2, y2] as fractions of its size, or null.
    The picture is never written to the Archive or kept."""
    capture = find_capture(state, capture_id)
    finder = state.require_finder()
    data = frame.file.read(MAX_FRAME_BYTES + 1)
    if len(data) > MAX_FRAME_BYTES:
        raise ApiError("file_too_large", "The preview picture is too large.", 413)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ApiError("bad_frame", "The preview picture could not be read.", 422)
    return {"box": finder.find(image, capture.tracker)}


@router.post("/capture/{capture_id}/video", status_code=202)
def receive_clip(capture_id: str, video: UploadFile = File(...), state: AppState = Depends(get_state)):
    """The filmed clip. From here on it is an ordinary identify job, which the PC follows."""
    capture = find_capture(state, capture_id)
    state.require_pipeline()
    state.store.require_compatible()
    path = save_upload(video, state.settings.max_upload_mb)
    clip_name = Path(video.filename or "clip").name
    if not state.captures.receive(capture, clip_name, lambda: start_job(state, path, clip_name).id):
        path.unlink(missing_ok=True)
        raise ApiError("already_sent", "This session already has its clip. Show a new QR code to film again.", 409)
    return {"status": capture.status}
