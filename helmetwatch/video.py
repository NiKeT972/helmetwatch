"""Video, webcam and RTSP: worker tracking and the persistence window.

Each sampled frame goes through the same per-image logic as a photo (``core.analyse``). The resulting
*workers* (not raw detections) are then tracked with ByteTrack, so every worker keeps one ID while they
stay in view. A worker becomes a **violation** only when NO HELMET has lasted ``violation_seconds``
across consecutive observations, and each track is logged at most once. That removes the flicker of
single-frame mistakes and stops one bare-headed worker from flooding the log.

Model-free parts (``WorkerTracker``, ``ComplianceTracker``) take plain ``Analysis`` objects, so they are
unit-tested with synthetic workers. ``Monitor`` wires in the detector, the log, alerts and snapshots.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from math import isclose
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from helmetwatch.config import Thresholds
from helmetwatch.core import HELMET_OK, NO_HELMET_S, UNKNOWN, Analysis, Worker

log = logging.getLogger("helmetwatch.video")


# --------------------------------------------------------------------------- tracking

class _WorkerBoxes:
    """The small results-like object Ultralytics' BYTETracker reads: ``conf``, ``xywh``, ``cls``, masks."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)  # one class: status is tracked separately

    @property
    def xywh(self) -> np.ndarray:
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_WorkerBoxes":
        return _WorkerBoxes(self.xyxy[mask], self.conf[mask])


def tracking_box(w: Worker) -> tuple[float, float, float, float]:
    """The box a worker is tracked by: the body, or for a head-only worker an estimated body below the
    head (so the track survives the frames where the body is found and those where it is not)."""
    if w.person_box is not None:
        return tuple(float(v) for v in w.person_box)
    x1, y1, x2, y2 = w.head_box
    hw, hh, cx = x2 - x1, y2 - y1, (x1 + x2) / 2
    return (cx - 1.5 * hw, y1 - 0.1 * hh, cx + 1.5 * hw, y1 + 6.0 * hh)


class WorkerTracker:
    """ByteTrack over workers. ``update`` returns one track ID (or None while a new track is unconfirmed)
    per worker, in the order given."""

    def __init__(self, t: Thresholds, sample_fps: float):
        from ultralytics.trackers.byte_tracker import BYTETracker

        tc = t.tracking
        # workers already passed the class thresholds, so every one of them is a "high" detection here
        args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.05, track_low_thresh=0.01,
                               new_track_thresh=0.05, match_thresh=1.0 - tc.match_iou, fuse_score=False,
                               track_buffer=max(1, round(tc.keep_lost_seconds * sample_fps)))
        self.tracker = BYTETracker(args)
        self._display: dict[int, int] = {}  # ByteTrack ID -> 1, 2, 3… in order of first confirmed appearance

    def update(self, workers: list[Worker]) -> list[int | None]:
        if not workers:
            self.tracker.update(_WorkerBoxes(np.zeros((0, 4)), np.zeros(0)))
            return []
        boxes = np.array([tracking_box(w) for w in workers], dtype=np.float32)
        conf = np.array([max(0.06, (w.person_conf if w.person_box is not None else w.head_conf) or 0.5)
                         for w in workers], dtype=np.float32)
        out = self.tracker.update(_WorkerBoxes(boxes, conf))
        ids: list[int | None] = [None] * len(workers)
        for row in out:
            idx = int(row[-1])
            if 0 <= idx < len(workers):
                ids[idx] = self._display.setdefault(int(row[4]), len(self._display) + 1)
        return ids


# --------------------------------------------------------------------------- persistence window

@dataclass
class TrackRecord:
    track_id: int
    first_t: float
    last_t: float
    frames: int = 0
    counts: dict[str, int] = field(default_factory=lambda: {HELMET_OK: 0, NO_HELMET_S: 0, UNKNOWN: 0})
    run_start: float | None = None      # start of the current continuous NO HELMET episode
    last_bare: float | None = None      # last frame time with NO HELMET
    last_bare_frame: int = 0
    longest_bare: float = 0.0
    violation_at: float | None = None   # time the violation was confirmed (once per track)
    head_conf: float | None = None

    def final_status(self, min_frames: int) -> tuple[str, str]:
        """(status, note) for the whole time the worker was in view."""
        c = self.counts
        if self.violation_at is not None:
            return NO_HELMET_S, f"no helmet for {self.longest_bare:.1f} s"
        if c[HELMET_OK] and c[HELMET_OK] >= c[NO_HELMET_S]:
            return HELMET_OK, ""
        if c[NO_HELMET_S]:
            return UNKNOWN, f"bare head seen for only {self.longest_bare:.1f} s (below the persistence window)"
        return UNKNOWN, "head never checked"


@dataclass
class ViolationEvent:
    track_id: int
    started: float      # stream time (s) when the NO HELMET episode began
    confirmed: float    # stream time when it reached the persistence window
    head_conf: float | None
    worker: Worker

    @property
    def seconds(self) -> float:
        return self.confirmed - self.started


@dataclass
class FrameUpdate:
    t: float
    workers: list[Worker]
    track_ids: list[int | None]
    events: list[ViolationEvent]
    bare_for: dict[int, float]  # track id -> seconds of the current NO HELMET episode


class ComplianceTracker:
    """Track IDs + persistence window + per-worker summary for one stream."""

    def __init__(self, t: Thresholds, sample_fps: float, violation_seconds: float,
                 tracker: WorkerTracker | None = None):
        self.t, self.violation_seconds = t, violation_seconds
        self.max_gap = max(t.tracking.max_gap_seconds, 1.5 / sample_fps)
        self.tracker = tracker or WorkerTracker(t, sample_fps)
        self.records: dict[int, TrackRecord] = {}
        self.frames = 0
        self.first_t: float | None = None
        self.last_t: float | None = None

    def update(self, a: Analysis, t: float) -> FrameUpdate:
        self.frames += 1
        self.first_t = t if self.first_t is None else self.first_t
        self.last_t = t
        ids = self.tracker.update(a.workers)
        events, bare_for = [], {}
        for w, tid in zip(a.workers, ids):
            if tid is None:
                continue
            r = self.records.get(tid) or self.records.setdefault(tid, TrackRecord(tid, t, t))
            r.frames += 1
            r.last_t = t
            r.counts[w.status] += 1
            if w.status == NO_HELMET_S:
                if (r.run_start is None or r.last_bare_frame != self.frames - 1
                        or t - r.last_bare > self.max_gap):
                    r.run_start = t  # a new episode
                r.last_bare = t
                r.last_bare_frame = self.frames
                duration = t - r.run_start
                r.longest_bare = max(r.longest_bare, duration)
                r.head_conf = max(r.head_conf or 0.0, w.head_conf or 0.0)
                bare_for[tid] = duration
                reached_window = duration >= self.violation_seconds or isclose(
                    duration, self.violation_seconds, rel_tol=0, abs_tol=1e-9
                )
                if r.violation_at is None and reached_window:
                    r.violation_at = t
                    events.append(ViolationEvent(tid, r.run_start, t, w.head_conf, w))
            else:
                r.run_start, r.last_bare = None, None
        return FrameUpdate(t, a.workers, ids, events, bare_for)

    def workers_summary(self) -> list[dict]:
        """One row per worker counted (tracks seen on at least ``min_frames`` sampled frames, or violations)."""
        rows = []
        for r in sorted(self.records.values(), key=lambda r: r.track_id):
            if r.frames < self.t.tracking.min_frames and r.violation_at is None:
                continue
            status, note = r.final_status(self.t.tracking.min_frames)
            rows.append({"worker": r.track_id, "status": status, "in view from (s)": round(r.first_t - (self.first_t or 0), 1),
                         "to (s)": round(r.last_t - (self.first_t or 0), 1), "frames": r.frames,
                         "violation at (s)": None if r.violation_at is None else round(r.violation_at - (self.first_t or 0), 1),
                         "note": note})
        return rows

    def counts(self) -> dict[str, int]:
        rows = self.workers_summary()
        return {"workers": len(rows), **{s: sum(r["status"] == s for r in rows) for s in (HELMET_OK, NO_HELMET_S, UNKNOWN)},
                "violations": sum(r.violation_at is not None for r in self.records.values())}


# --------------------------------------------------------------------------- frame sources

def is_live_source(source) -> bool:
    s = str(source).strip()
    return s.isdigit() or bool(re.match(r"^(rtsp|rtsps|rtmp|http|https|udp|tcp)://", s, re.I))


def mask_source(source) -> str:
    """Hide credentials in a stream URL before it is shown or stored (rtsp://user:pass@host -> rtsp://***@host)."""
    return re.sub(r"(://)[^/@\s]+@", r"\1***@", str(source))


def open_capture(source):
    import cv2

    s = str(source).strip()
    cap = cv2.VideoCapture(int(s)) if s.isdigit() else cv2.VideoCapture(s)
    if not cap.isOpened():
        raise IOError(f"could not open video source {mask_source(s)}")
    return cap


def sample_file(path: str | Path, sample_fps: float, max_seconds: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """(time in s, RGB frame) at about ``sample_fps`` from a video file; skipped frames are only grabbed."""
    import cv2

    cap = open_capture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and 1 <= fps <= 240 else 25.0
        step, next_t, idx = 1.0 / sample_fps, 0.0, 0
        while True:
            t = idx / fps
            if max_seconds is not None and t > max_seconds:
                break
            if t + 1e-6 >= next_t:
                ok, frame = cap.read()
                if not ok:
                    break
                yield t, np.ascontiguousarray(frame[..., ::-1])
                next_t += step
                while next_t <= t:  # very low source fps: never fall behind
                    next_t += step
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()


def video_info(path: str | Path) -> dict:
    import cv2

    cap = open_capture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        return {"fps": fps, "frames": int(n), "seconds": n / fps if fps else None,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        cap.release()


class LatestFrameReader:
    """Reads a live source on a background thread and keeps only the newest frame, so a slow CPU model
    always sees the present instead of a growing backlog of old frames."""

    def __init__(self, source):
        self.cap = open_capture(source)
        self.frame, self.error, self._stop = None, None, threading.Event()
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                if fails > 50:
                    self.error = "the camera stopped sending frames"
                    break
                time.sleep(0.05)
                continue
            fails = 0
            with self._lock:
                self.frame = frame

    def read(self, timeout: float = 10.0) -> np.ndarray | None:
        """Newest frame as RGB, or None if nothing arrived within ``timeout`` seconds."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self._stop.is_set():
            with self._lock:
                f, self.frame = self.frame, None
            if f is not None:
                return np.ascontiguousarray(f[..., ::-1])
            if self.error:
                return None
            time.sleep(0.01)
        return None

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2)
        self.cap.release()


# --------------------------------------------------------------------------- one monitored stream

def frame_labels(u: FrameUpdate, violation_seconds: float, logged: set[int]) -> tuple[list[Worker], list[str]]:
    """Workers renumbered by track ID and their box labels for drawing."""
    workers, labels = [], []
    for w, tid in zip(u.workers, u.track_ids):
        name = f"#{tid}" if tid is not None else "#new"
        text = f"{name} {w.status}"
        if tid in logged:
            text += " - VIOLATION"
        elif tid in u.bare_for:
            text += f" {u.bare_for[tid]:.1f}/{violation_seconds:.0f}s"
        workers.append(replace(w, id=tid if tid is not None else 0))
        labels.append(text)
    return workers, labels


class Monitor:
    """Analyse frames of one video or camera, keep track IDs and the persistence window, and (when given)
    write violations to the log, save a snapshot of each and send alerts."""

    def __init__(self, detector, *, camera: str, source: str, kind: str, sample_fps: float,
                 violation_seconds: float, out_dir: Path, store=None, alerter=None,
                 second_look: bool | None = None, on_event: Callable | None = None):
        self.det, self.camera, self.source, self.kind = detector, camera, mask_source(source), kind
        self.sample_fps, self.violation_seconds = sample_fps, violation_seconds
        self.tracker = ComplianceTracker(detector.thresholds, sample_fps, violation_seconds)
        self.second_look = detector.thresholds.tracking.second_look if second_look is None else second_look
        self.store, self.alerter, self.on_event = store, alerter, on_event
        self.snap_dir = Path(out_dir) / "snapshots" / uuid4().hex
        self.started = datetime.now()
        self.logged: set[int] = set()
        self.events: list[dict] = []
        self.ms: list[float] = []
        self.last_frame: np.ndarray | None = None
        self.run: dict | None = None

    def process(self, frame_rgb: np.ndarray, t: float) -> tuple[np.ndarray, FrameUpdate]:
        from helmetwatch.draw import annotate

        a, timing = self.det.analyse(frame_rgb, second_look=self.second_look)
        self.ms.append(timing.total_ms)
        u = self.tracker.update(a, t)
        for e in u.events:
            self.logged.add(e.track_id)
        workers, labels = frame_labels(u, self.violation_seconds, self.logged)
        banner = (f"{self.camera}  t={t - (self.tracker.first_t or 0):.1f}s  |  {a.verdict}  |  "
                  f"workers so far {self.tracker.counts()['workers']}, violations {len(self.logged)}")
        drawn = annotate(frame_rgb, replace(a, workers=workers), labels=labels, banner=banner)
        self.last_frame = drawn
        for e in u.events:
            self._record(e, drawn)
        return drawn, u

    def _record(self, e: ViolationEvent, drawn: np.ndarray) -> None:
        when = datetime.now()
        rel = e.started - (self.tracker.first_t or 0)
        snap = None
        try:
            from PIL import Image
            self.snap_dir.mkdir(parents=True, exist_ok=True)
            safe_cam = re.sub(r"[^A-Za-z0-9_-]+", "_", self.camera)[:40]
            snap = self.snap_dir / f"{when:%Y%m%d_%H%M%S}_{safe_cam}_worker{e.track_id}.jpg"
            im = Image.fromarray(drawn)
            im.thumbnail((1280, 1280))
            im.save(snap, quality=85)
        except Exception as ex:  # a full disk must not stop monitoring
            log.warning("snapshot not saved: %s", ex)
            snap = None
        row = {"ts": when.isoformat(timespec="seconds"), "camera": self.camera, "source": self.source,
               "kind": self.kind, "track_id": e.track_id, "seconds": round(e.seconds, 1),
               "stream_time": round(rel, 1), "head_conf": None if e.head_conf is None else round(float(e.head_conf), 3),
               "snapshot": str(snap) if snap else None}
        if self.store is not None:
            row["id"] = self.store.log_violation(**{k: row[k] for k in ("ts", "camera", "source", "kind", "track_id",
                                                                       "seconds", "stream_time", "head_conf", "snapshot")})
        if self.alerter is not None:
            row["alert"] = self.alerter.notify(self.camera, e.track_id, row, snap)
        self.events.append(row)
        if self.on_event:
            self.on_event(row)

    def finish(self) -> dict:
        """Summary of the run; written to the log's ``runs`` table when a store is attached (once)."""
        if self.run is not None:
            return self.run
        c = self.tracker.counts()
        dur = 0.0 if self.tracker.first_t is None else (self.tracker.last_t - self.tracker.first_t)
        run = {"ts": self.started.isoformat(timespec="seconds"), "camera": self.camera, "source": self.source,
               "kind": self.kind, "seconds": round(dur, 1), "frames": self.tracker.frames, "workers": c["workers"],
               "helmet": c[HELMET_OK], "no_helmet": c[NO_HELMET_S], "unknown": c[UNKNOWN],
               "violations": c["violations"],
               "ms_per_frame": round(float(np.mean(self.ms)), 1) if self.ms else None}
        if self.store is not None and self.tracker.frames:
            run["id"] = self.store.log_run(**{k: v for k, v in run.items() if k != "ms_per_frame"})
        self.run = run
        return run


class VideoWriter:
    """Annotated output video. WebM/VP8 plays in every current browser and OpenCV's pip wheels can write it;
    MP4 (mp4v) is the fallback (downloadable, but browsers may not play it)."""

    def __init__(self, path_stem: Path, fps: float, max_width: int = 960):
        self.stem, self.fps, self.max_width = Path(path_stem), fps, max_width
        self.writer, self.path, self.size = None, None, None

    def write(self, rgb: np.ndarray) -> None:
        import cv2

        if self.writer is None:
            h, w = rgb.shape[:2]
            s = min(1.0, self.max_width / w)
            self.size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
            self.stem.parent.mkdir(parents=True, exist_ok=True)
            for ext, cc in (("webm", "VP80"), ("mp4", "mp4v")):
                path = self.stem.with_suffix("." + ext)
                wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), self.fps, self.size)
                if wr.isOpened():
                    self.writer, self.path = wr, path
                    break
                wr.release()
            if self.writer is None:
                raise IOError("OpenCV could not open a video writer (no VP8 or mp4v encoder)")
        frame = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA) if rgb.shape[1::-1] != self.size else rgb
        self.writer.write(np.ascontiguousarray(frame[..., ::-1]))

    def close(self) -> Path | None:
        if self.writer is not None:
            self.writer.release()
        return self.path
