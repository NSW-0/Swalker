"""Video -> per-frame person masks (YOLOv8-seg) -> 64x44 silhouettes.

Ways to turn a clip's masks into silhouettes (Settings.preprocess_mode). Rank-1 on the CASIA-B
test subjects, pooled protocol, NM / BG / CL, measured with scripts/casia_eval.py on 2026-10-28/29
(the training-side framing, 'train', gets 99.27 / 93.26 / 72.36 there):

- "casia_clip" (default, 97.82 / 90.07 / 63.91): the person framed the way CASIA-B silhouettes
  look (CCPG_MATCH_CASIA_GEOMETRY: about half the frame height, squashed narrow), with one scale
  and position for the whole clip, so the size changes, bobbing and movement across the frame
  that a fixed camera records are kept; each frame drawn like the training loader, as a binary
  320x240 frame shrunk with PIL BILINEAR (casia_clip_frames). Version 1 drew the same geometry
  with area averaging (casia_sequence) and got 97.82 / 90.06 / 56.64.
- "casia" (96.09 / 78.05 / 35.73): the CASIA-B framing applied to each frame on its own.
- "crop" (69.45 / 41.17 / 12.09): the original silhouette_extractor.py tight crop, hard 0/1.
"""

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.errors import ApiError, NoPersonError, TooFewFramesError
from app.ml.embed import IMG_H, IMG_W

# CASIA-B framing: the CCPG_MATCH_CASIA_GEOMETRY transform from the training code (casia_b_loader.py
# on Kaggle), as specified by the training side on 2026-10-28.
CASIA_PERSON_HEIGHT = 0.501  # person bbox height / frame height
CASIA_SQUASH = 0.52  # width scale relative to an aspect-preserving resize (CASIA-B's 320x240 -> 44x64)
CASIA_BBOX_TOP = 0.233  # bbox top / frame height
# Bumped whenever the framing changes, so an Archive built the old way is flagged incompatible.
# 1 = 320x240-canvas version (implicit squash 0.516), 2 = CCPG_MATCH_CASIA_GEOMETRY port.
CASIA_GEOMETRY_VERSION = 2
SUPERSAMPLE = 8  # place the person at 8x resolution, then area-average down: sub-pixel accurate, soft edges

PERSON_CLASS = 0  # COCO
CASIA_FPS = 25.0  # CASIA-B videos; the temporal branches learned walking speed at this rate


class FrameRateSampler:
    """Keeps frames so the clip plays at about target_fps, e.g. 60 fps -> every 2nd or 3rd frame.

    The model reads motion between neighbouring frames, so a 60 fps clip fed whole would look like
    a walk at less than half speed. Clips at or below the target are kept whole (they can't be
    sped up without inventing frames).
    """

    def __init__(self, source_fps: float, target_fps: float = CASIA_FPS):
        # OpenCV reports 0 when a file doesn't say its frame rate: keep everything then.
        self.step = source_fps / target_fps if source_fps > target_fps * 1.05 else 1.0
        self._next = 0.0

    def keep(self, index: int) -> bool:
        if index + 1e-9 < self._next:
            return False
        self._next += self.step
        return True


MAX_REAL_FPS = 240.0  # phones' slow motion; anything above is not a frame rate


def clip_timing(video_path: Path) -> tuple[int, float]:
    """(frames, frames per second) of a video, 0 where the file doesn't say.

    A WebM file doesn't have to hold its frame rate, and a browser recording can then be reported at
    its clock's 1000 fps: resampling by that would keep 1 frame in 40. Edge's recordings were read right
    (2026-12-03), but phones record with many browsers. So an impossible rate is measured from the
    frames' timestamps instead. Every other file is taken at its word.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        if fps <= MAX_REAL_FPS:
            return max(0, count), fps
        times = []
        while cap.grab():  # no decoding needed for the timestamps
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    finally:
        cap.release()
    span = times[-1] - times[0] if times else 0.0
    return len(times), (len(times) - 1) * 1000.0 / span if span > 0 else 0.0


class YoloSegmenter:
    """YOLOv8-seg, loaded once. Yields one binary person mask (or None) per kept frame."""

    def __init__(self, weights: Path, device: str, target_fps: float = CASIA_FPS):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = device
        self.target_fps = target_fps

    def estimate_frames(self, video_path: Path) -> int | None:
        """Frames masks() will yield, from the container's frame count (for progress only)."""
        count, fps = clip_timing(video_path)
        if count <= 0:
            return None
        return max(1, round(count / FrameRateSampler(fps, self.target_fps).step))

    def masks(self, video_path: Path) -> Iterator[np.ndarray | None]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ApiError("unreadable_video", "The video could not be opened.", 422)
        tracker = WalkerTracker()
        sampler = FrameRateSampler(clip_timing(video_path)[1], self.target_fps)
        try:
            index = -1
            while True:
                # grab() without decoding is cheap; only kept frames are decoded and segmented.
                if not cap.grab():
                    break
                index += 1
                if not sampler.keep(index):
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                # retina_masks: masks at the frame's own resolution, not the letterboxed
                # inference size (which would be misaligned when stretched back).
                result = self.model(
                    frame, classes=[PERSON_CLASS], retina_masks=True, device=self.device, verbose=False
                )[0]
                yield walker_mask(result, frame.shape[:2], tracker)
        finally:
            cap.release()


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Boxes as (x1, y1, x2, y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


class WalkerTracker:
    """Follows one person through the clip, so a bystander never gets mixed into the walk.

    The walker is the biggest confident person when first seen; after that, the detection that
    overlaps the walker's last box the most. If the walker is lost for a few frames, it starts over.
    """

    MIN_IOU = 0.2
    MAX_MISSES = 5

    def __init__(self):
        self.box: np.ndarray | None = None
        self.misses = 0

    def pick(self, boxes: np.ndarray, confs: np.ndarray) -> int | None:
        if len(boxes) == 0:
            return self._miss()
        if self.box is None:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            best = int(np.argmax(areas * confs))
        else:
            overlaps = np.array([iou(self.box, b) for b in boxes])
            best = int(np.argmax(overlaps))
            if overlaps[best] < self.MIN_IOU:
                return self._miss()
        self.box, self.misses = boxes[best], 0
        return best

    def _miss(self) -> None:
        self.misses += 1
        if self.misses >= self.MAX_MISSES:
            self.box = None
        return None


def pick_walker(result, tracker: WalkerTracker) -> int | None:
    """Which of YOLO's detections is the tracked walker."""
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return tracker.pick(np.zeros((0, 4)), np.zeros(0))
    cls = result.boxes.cls.cpu().numpy().astype(int)
    people = np.flatnonzero(cls == PERSON_CLASS)
    boxes = result.boxes.xyxy.cpu().numpy()[people]
    confs = result.boxes.conf.cpu().numpy()[people]
    chosen = tracker.pick(boxes, confs)
    return None if chosen is None else int(people[chosen])


def walker_mask(result, frame_hw: tuple[int, int], tracker: WalkerTracker) -> np.ndarray | None:
    """The tracked walker's mask, at frame size, as uint8 0/255."""
    best = pick_walker(result, tracker)
    if best is None:
        return None
    mask = result.masks.data[best].cpu().numpy().astype(np.float32)
    h, w = frame_hw
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    return ((mask > 0.5) * 255).astype(np.uint8)


class WalkerFinder:
    """Where the walker is in a single picture, for the phone's green rectangle while filming.

    The same weights and tracking as the analysis, so the rectangle is on the person it will follow.
    It has a YOLO of its own: a loaded model can't be shared between threads, and waiting for the
    analysis of another clip would freeze the rectangle.
    """

    def __init__(self, weights: Path, device: str):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = device
        self._lock = threading.Lock()

    def find(self, frame: np.ndarray, tracker: WalkerTracker) -> list[float] | None:
        """[x1, y1, x2, y2] as fractions of the picture's width and height."""
        with self._lock:
            result = self.model(frame, classes=[PERSON_CLASS], device=self.device, verbose=False)[0]
            best = pick_walker(result, tracker)
        if best is None:
            return None
        return [round(float(v), 4) for v in result.boxes.xyxyn[best].cpu().numpy()]


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


@dataclass
class PersonCrop:
    mask: np.ndarray  # uint8 0/255, the person's bounding box plus a zero margin
    top: int  # where mask[0, 0] was in the frame (can be negative: the margin)
    left: int


def crop_to_person(mask: np.ndarray) -> PersonCrop | None:
    """The mask cut down to the person's bounding box plus a zero margin, so a clip's frames can be
    kept in memory between detecting and building silhouettes. Outside the bounding box the mask is
    zero anyway, so every preprocessing gives the same result on this as on the full frame
    (crop_silhouette too, unless the person touches the frame edge: there it used to clip its 5%
    padding at the edge, here the padding is always there)."""
    box = _bbox(mask)
    if box is None:
        return None
    top, bottom, left, right = box
    margin = max(2, (bottom - top) // 10)
    return PersonCrop(np.pad(mask[top:bottom, left:right], margin), int(top) - margin, int(left) - margin)


def casia_silhouette(mask: np.ndarray) -> np.ndarray | None:
    """CCPG_MATCH_CASIA_GEOMETRY, in the 64x44 model frame:

    1. crop to the silhouette's bounding box
    2. scale so its height is 50.1% of the frame height
    3. squash its width by 0.52 (relative to that height-matched scale)
    4. paste with the bbox top at 23.3% of the frame height

    The spec doesn't fix the horizontal position; the person is centred. Done at SUPERSAMPLE x
    resolution and area-averaged down, so fractional sizes/offsets are kept and edges stay soft
    greyscale (no threshold). Returns float32 (64, 44) in [0, 1], or None for an empty mask.
    """
    box = _bbox(mask)
    if box is None:
        return None
    top, bottom, left, right = box
    person = mask[top:bottom, left:right].astype(np.float32) / 255.0

    frame_h, frame_w = IMG_H * SUPERSAMPLE, IMG_W * SUPERSAMPLE
    target_h = max(1, round(frame_h * CASIA_PERSON_HEIGHT))
    scale = target_h / person.shape[0]
    target_w = min(frame_w, max(1, round(person.shape[1] * scale * CASIA_SQUASH)))
    person = cv2.resize(person, (target_w, target_h), interpolation=cv2.INTER_AREA)

    frame = np.zeros((frame_h, frame_w), np.float32)
    y0 = round(frame_h * CASIA_BBOX_TOP)
    x0 = (frame_w - target_w) // 2
    frame[y0 : y0 + target_h, x0 : x0 + target_w] = person

    out = cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return np.clip(out, 0.0, 1.0)


CASIA_CENTRE_X = 0.514  # horizontal centre / frame width (CASIA_REF_GEOMETRY['centroid_x'])


def _frame_bbox(crop: PersonCrop | None) -> tuple[int, int, int, int] | None:
    """The person's bounding box in frame coordinates."""
    box = _bbox(crop.mask) if crop is not None else None
    if box is None:
        return None
    top, bottom, left, right = box
    return top + crop.top, bottom + crop.top, left + crop.left, right + crop.left


def _paste(canvas: np.ndarray, patch: np.ndarray, x0: int, y0: int) -> None:
    """Paste patch with its top-left corner at (x0, y0), clipped to the canvas."""
    h, w = patch.shape
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
    if x1 < x2 and y1 < y2:
        canvas[y1:y2, x1:x2] = patch[y1 - y0 : y2 - y0, x1 - x0 : x2 - x0]


def casia_sequence(crops: list[PersonCrop | None], follow_x: bool = False) -> list[np.ndarray | None]:
    """The CASIA-B framing with one scale and one vertical offset for the whole clip.

    casia_silhouette() normalises every frame on its own, which flattens what a fixed camera
    records: the body's height changing through the stride, the head bobbing, the walker moving
    across the frame. Here the clip's median person height becomes 50.1% of the frame and its
    median top lands at 23.3%; each frame keeps its own size and height relative to that.
    Horizontally each frame is centred at 51.4%, or with follow_x the clip's median centre is,
    so the walker also moves across the frame as in CASIA-B.
    """
    boxes = [_frame_bbox(c) for c in crops]
    found = np.array([b for b in boxes if b is not None], dtype=np.float64)
    if found.size == 0:
        return [None] * len(crops)
    tops, bottoms, lefts, rights = found.T
    frame_h, frame_w = IMG_H * SUPERSAMPLE, IMG_W * SUPERSAMPLE
    sy = frame_h * CASIA_PERSON_HEIGHT / np.median(bottoms - tops)
    sx = sy * CASIA_SQUASH
    top_ref, cx_ref = np.median(tops), np.median((lefts + rights) / 2)

    out: list[np.ndarray | None] = []
    for crop, box in zip(crops, boxes, strict=True):
        if box is None:
            out.append(None)
            continue
        top, bottom, left, right = box
        person = crop.mask[top - crop.top : bottom - crop.top, left - crop.left : right - crop.left]
        person = person.astype(np.float32) / 255.0
        size = (max(1, round((right - left) * sx)), max(1, round((bottom - top) * sy)))
        person = cv2.resize(person, size, interpolation=cv2.INTER_AREA)
        cx = cx_ref if follow_x else (left + right) / 2
        frame = np.zeros((frame_h, frame_w), np.float32)
        _paste(
            frame,
            person,
            round(frame_w * CASIA_CENTRE_X + (left - cx) * sx),
            round(frame_h * CASIA_BBOX_TOP + (top - top_ref) * sy),
        )
        out.append(np.clip(cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), 0.0, 1.0))
    return out


CASIA_FRAME_H, CASIA_FRAME_W = 240, 320  # CASIA-B's silhouette PNGs


def casia_clip_frames(crops: list[PersonCrop | None], follow_x: bool = True) -> list[np.ndarray | None]:
    """casia_sequence's geometry, drawn the way training saw CASIA-B.

    Each frame is rebuilt as a binary 320x240 CASIA-B-style frame, then shrunk to 44x64 with PIL
    BILINEAR, exactly as casia_b_loader.load_silhouette() does. PIL BILINEAR blurs more than
    area averaging when shrinking, and on CASIA-B that drawing difference alone cost 8 points of
    CL Rank-1 (casia_eval 'native' vs 'train', 2026-10-29). The person keeps their aspect ratio
    in the 320x240 frame; the resize to 44x64 squashes them like CASIA-B (0.516, which is what
    CASIA_SQUASH approximates).
    """
    boxes = [_frame_bbox(c) for c in crops]
    found = np.array([b for b in boxes if b is not None], dtype=np.float64)
    if found.size == 0:
        return [None] * len(crops)
    tops, bottoms, lefts, rights = found.T
    scale = CASIA_FRAME_H * CASIA_PERSON_HEIGHT / np.median(bottoms - tops)
    top_ref, cx_ref = np.median(tops), np.median((lefts + rights) / 2)

    out: list[np.ndarray | None] = []
    for crop, box in zip(crops, boxes, strict=True):
        if box is None:
            out.append(None)
            continue
        top, bottom, left, right = box
        person = crop.mask[top - crop.top : bottom - crop.top, left - crop.left : right - crop.left]
        size = (max(1, round((right - left) * scale)), max(1, round((bottom - top) * scale)))
        person = cv2.resize(person.astype(np.float32) / 255.0, size, interpolation=cv2.INTER_AREA)
        cx = cx_ref if follow_x else (left + right) / 2
        frame = np.zeros((CASIA_FRAME_H, CASIA_FRAME_W), np.float32)
        _paste(
            frame,
            person,
            round(CASIA_FRAME_W * CASIA_CENTRE_X + (left - cx) * scale),
            round(CASIA_FRAME_H * CASIA_BBOX_TOP + (top - top_ref) * scale),
        )
        png = Image.fromarray(((frame >= 0.5) * 255).astype(np.uint8))  # binary, like CASIA-B's PNGs
        out.append(np.asarray(png.resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32) / 255.0)
    return out


def crop_silhouette(mask: np.ndarray) -> np.ndarray | None:
    """Original silhouette_extractor.py framing: tight crop + 5% padding, hard 0/1."""
    box = _bbox(mask)
    if box is None:
        return None
    top, bottom, left, right = box
    pad_h = max(1, int((bottom - top) * 0.05))
    pad_w = max(1, int((right - left) * 0.05))
    h, w = mask.shape
    crop = mask[max(0, top - pad_h) : min(h, bottom + pad_h), max(0, left - pad_w) : min(w, right + pad_w)]
    out = cv2.resize(crop, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return (out > 127).astype(np.float32)


def _per_frame(fn: Callable[[np.ndarray], np.ndarray | None]):
    return lambda crops: [fn(c.mask) if c is not None else None for c in crops]


# Each one turns a clip's crops into its silhouettes (None = no person in that frame).
Preprocessor = Callable[[list[PersonCrop | None]], list[np.ndarray | None]]
PREPROCESSORS: dict[str, Preprocessor] = {
    "casia_clip": casia_clip_frames,
    "casia": _per_frame(casia_silhouette),
    "crop": _per_frame(crop_silhouette),
}
# casia_clip 2 = drawn like training (casia_clip_frames); 1 = area-averaged (casia_sequence).
PREPROCESS_VERSIONS = {"casia_clip": 2, "casia": CASIA_GEOMETRY_VERSION, "crop": 1}


def central_window(frames: list[np.ndarray], max_frames: int) -> list[np.ndarray]:
    """Consecutive frames, in order. Long clips keep the middle max_frames (no subsampling:
    the temporal branches read adjacent-frame motion, HANDOFF §6.2)."""
    if len(frames) <= max_frames:
        return frames
    start = (len(frames) - max_frames) // 2
    return frames[start : start + max_frames]


def pick_display(frames: list[np.ndarray], n: int) -> list[np.ndarray]:
    if len(frames) <= n:
        return list(frames)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in idx]


def check_enough(found: int, min_frames: int) -> None:
    if found == 0:
        raise NoPersonError()
    if found < min_frames:
        raise TooFewFramesError(found, min_frames)
