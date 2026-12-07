"""Phase 5: tracking, persistence window, SQLite log, alerts and the video / dashboard handlers.

Everything runs on synthetic workers or a stub detector, so no model weights are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from helmetwatch.alerts import Alerter, AlertSettings
from helmetwatch.config import load_thresholds
from helmetwatch.core import HELMET_OK, NO_HELMET_S, UNKNOWN, Analysis, Worker, verdict
from helmetwatch.store import Store
from helmetwatch.video import ComplianceTracker, Monitor, mask_source, sample_file, tracking_box

T = load_thresholds()


def worker(x, status, head=True, body=True):
    pb = (x, 100, x + 60, 300) if body else None
    hb = (x + 15, 100, x + 45, 130) if head else None
    return Worker(0, status, pb, hb, 0.8 if body else None, 0.7 if head else None)


def run(tracker, frames, fps=5):
    """frames: list of lists of workers; returns the FrameUpdates."""
    return [tracker.update(Analysis(ws, verdict([w.status for w in ws])), i / fps) for i, ws in enumerate(frames)]


def test_ids_are_stable_and_numbered_from_one():
    ct = ComplianceTracker(T, 5, 2.0)
    ups = run(ct, [[worker(100 + 3 * i, HELMET_OK), worker(500 - 2 * i, HELMET_OK)] for i in range(10)])
    assert ups[0].track_ids == [1, 2]
    assert all(u.track_ids == [1, 2] for u in ups)
    assert ct.counts()["workers"] == 2


def test_violation_needs_the_persistence_window_and_is_logged_once():
    ct = ComplianceTracker(T, 5, 2.0)
    ups = run(ct, [[worker(100, NO_HELMET_S)] for _ in range(25)])  # 0 .. 4.8 s
    events = [e for u in ups for e in u.events]
    assert len(events) == 1
    assert events[0].confirmed == pytest.approx(2.0) and events[0].seconds == pytest.approx(2.0)
    rows = ct.workers_summary()
    assert rows[0]["status"] == NO_HELMET_S and rows[0]["violation at (s)"] == 2.0


def test_helmet_unknown_and_missing_frames_break_the_episode():
    ct = ComplianceTracker(T, 5, 1.0)
    seq = [NO_HELMET_S] * 4 + [HELMET_OK] + [NO_HELMET_S] * 4  # never 1 s in a row
    ups = run(ct, [[worker(100, s)] for s in seq])
    assert not any(u.events for u in ups)
    assert ct.workers_summary()[0]["status"] == UNKNOWN  # bare head seen briefly, not a violation

    for interruption in ([worker(100, UNKNOWN, head=False)], []):
        ct = ComplianceTracker(T, 5, 1.0)
        bare = [worker(100, NO_HELMET_S)]
        ups = run(ct, [bare] * 3 + [interruption] + [bare] * 6)
        assert not any(u.events for u in ups[:-1])
        assert len(ups[-1].events) == 1
        assert ups[-1].events[0].started == pytest.approx(0.8)
        assert ups[-1].events[0].confirmed == pytest.approx(1.8)
        assert ct.counts()["workers"] == 1


def test_brief_flicker_is_not_counted_as_a_worker():
    ct = ComplianceTracker(T, 5, 2.0)
    frames = [[worker(100, HELMET_OK)] for _ in range(6)]
    frames[2] = frames[2] + [worker(600, HELMET_OK)]  # one-frame false person
    run(ct, frames)
    assert ct.counts()["workers"] == 1


def test_head_only_worker_is_tracked_with_an_estimated_body():
    w = worker(100, NO_HELMET_S, body=False)
    x1, y1, x2, y2 = tracking_box(w)
    assert x1 < 115 and x2 > 145 and y2 > 250  # wider and much taller than the head
    ct = ComplianceTracker(T, 5, 1.0)
    frames = [[worker(100, NO_HELMET_S, body=i % 2 == 0)] for i in range(10)]  # body found every other frame
    ups = run(ct, frames)
    assert {u.track_ids[0] for u in ups[1:]} == {1}
    assert sum(len(u.events) for u in ups) == 1


def test_mask_source_hides_credentials():
    assert mask_source("rtsp://admin:secret@10.0.0.5:554/stream1") == "rtsp://***@10.0.0.5:554/stream1"
    assert mask_source("0") == "0"


def test_sample_file_samples_at_the_requested_rate(tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(30):
        vw.write(np.full((48, 64, 3), i * 8, np.uint8))
    vw.release()
    times = [t for t, f in sample_file(p, 2)]
    assert times == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    assert [t for t, _ in sample_file(p, 2, max_seconds=1.0)] == pytest.approx([0.0, 0.5, 1.0])


# --------------------------------------------------------------------------- store

def test_store_logs_seeds_and_deletes_demo(tmp_path):
    st = Store(tmp_path / "log.db")
    assert st.seed_demo() > 0
    assert st.seed_demo() == 0  # never seeds a non-empty log
    n_demo = st.count("violations", demo=True)
    vid = st.log_violation(camera="cam-a", source="clip.mp4", kind="video", track_id=3, seconds=2.4)
    assert vid > 0
    assert len(st.violations(include_demo=False)) == 1
    assert len(st.violations()) == n_demo + 1
    st.delete_demo()
    v = st.violations()
    assert len(v) == 1 and v.iloc[0]["camera"] == "cam-a" and isinstance(v.iloc[0]["ts"], pd.Timestamp)


# --------------------------------------------------------------------------- alerts

def settings(**kw):
    base = dict(enabled=True, user="sender@example.com", password="app-password", to=["safety@example.com"],
                cooldown_seconds=60)
    return AlertSettings(**{**base, **kw})


def test_alerts_respect_the_cooldown_per_camera_and_worker():
    sent, now = [], [0.0]
    a = Alerter(settings(), sender=lambda s, m: sent.append(m), clock=lambda: now[0], background=False)
    row = {"ts": "2026-01-01T10:00:00", "source": "clip.mp4", "seconds": 2.0}
    assert a.notify("cam-a", 1, row) == "sent"
    assert a.notify("cam-a", 1, row) == "cool-down"
    assert a.notify("cam-a", 2, row) == "sent"       # another worker
    assert a.notify("cam-b", 1, row) == "sent"       # another camera
    now[0] = 61
    assert a.notify("cam-a", 1, row) == "sent"
    assert len(sent) == 4
    assert "No helmet" in sent[0]["Subject"] and "app-password" not in sent[0].as_string()


def test_alerts_off_or_incomplete_never_send():
    sender = lambda s, m: pytest.fail("must not send")  # noqa: E731
    assert Alerter(settings(enabled=False), sender=sender).notify("c", 1, {}) == "off"
    a = Alerter(settings(password=""), sender=sender)
    assert not a.active and "SMTP_PASSWORD" in a.s.problem


def test_alert_failure_is_reported_not_raised():
    def boom(s, m):
        raise OSError("no network")
    a = Alerter(settings(), sender=boom, background=False)
    assert a.notify("c", 1, {}) == "failed" and a.failed == 1


def test_alert_settings_from_env(monkeypatch):
    monkeypatch.setenv("ALERTS_ENABLED", "1")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setenv("ALERT_TO", "a@example.com, b@example.com")
    s = AlertSettings.from_env()
    assert s.enabled and s.password == "abcdefghijklmnop" and s.to == ["a@example.com", "b@example.com"]
    assert "abcd" not in repr(s)


# --------------------------------------------------------------------------- monitor + app handlers

class StubDetector:
    """Three workers walking right with helmeted, bare and unclear heads."""

    def __init__(self):
        self.thresholds, self.device, self.i = T, "cpu", 0
        self.weights = SimpleNamespace(name="stub.pt")
        self.missing = []

    def analyse(self, image, second_look=True):
        self.i += 1
        ws = [worker(20 + self.i, HELMET_OK), worker(200 + self.i, NO_HELMET_S),
              worker(350 + self.i, UNKNOWN, head=False)]
        return Analysis(ws, verdict([w.status for w in ws])), SimpleNamespace(total_ms=5.0)


def test_monitor_logs_snapshot_and_run(tmp_path):
    st = Store(tmp_path / "log.db")
    m = Monitor(StubDetector(), camera="bay 1", source="rtsp://u:p@cam/1", kind="stream", sample_fps=5,
                violation_seconds=1.0, out_dir=tmp_path, store=st, alerter=None)
    img = np.zeros((360, 480, 3), np.uint8)
    for i in range(10):
        drawn, _ = m.process(img, i / 5)
    assert drawn.shape[0] > 360  # banner added
    assert len(m.events) == 1 and m.events[0]["track_id"] == 2
    assert (tmp_path / "snapshots").is_dir() and len(list((tmp_path / "snapshots").rglob("*.jpg"))) == 1
    run = m.finish()
    assert m.finish() is run  # stopping twice logs once
    assert run["workers"] == 3 and run["violations"] == 1 and run["source"] == "rtsp://***@cam/1"
    assert len(st.runs()) == 1 and st.violations().iloc[0]["source"] == "rtsp://***@cam/1"


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    import app
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("HELMETWATCH_PUBLIC_DEMO", raising=False)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "log.db"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("SEED_DEMO_DATA", "1")
    monkeypatch.setenv("ALERTS_ENABLED", "0")
    monkeypatch.setattr(app, "_store", None)
    monkeypatch.setattr(app, "_alerter", None)
    monkeypatch.setattr(app, "get_detector", lambda: (StubDetector(), None))
    return app


def test_check_video_handler_end_to_end(app_env, tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (480, 240))
    for _ in range(40):
        vw.write(np.zeros((240, 480, 3), np.uint8))
    vw.release()
    outs = list(app_env.check_video(str(p), 5, 1.0, 60, "test-cam"))
    frame, md, video, workers, events, gallery = outs[-1]
    assert "Finished" in md and "1 violation" in md
    assert video and video.endswith((".webm", ".mp4"))
    assert list(workers["status"]) == [HELMET_OK, NO_HELMET_S, UNKNOWN]
    assert workers.loc[1, "violation at (s)"] == 1.0
    assert len(events) == 1 and len(gallery) == 1
    md, per_day, per_cam, per_hour, recent, gal = app_env.dashboard(False, 14)
    assert len(recent) == 1 and recent.iloc[0]["camera"] == "test-cam"
    assert "| 50% |" in md and "Includes" not in md
    md, *_ = app_env.dashboard(True, 14)
    assert "Includes made-up demo rows" in md


def test_handlers_without_input(app_env):
    out = list(app_env.check_video(None, 5, 2, 60, "x"))
    assert out[0][1].startswith("Upload a video")
    assert app_env.stop_session(None)[0] == "Not running."



def test_public_demo_keeps_uploads_out_of_shared_dashboard(app_env, monkeypatch):
    monkeypatch.setenv("HELMETWATCH_PUBLIC_DEMO", "1")
    monitor = app_env.new_monitor(StubDetector(), "visitor", "clip.mp4", "video", 5, 1.0)
    for i in range(10):
        monitor.process(np.zeros((240, 480, 3), np.uint8), i / 5)
    assert monitor.finish()["violations"] == 1
    assert len(monitor.events) == 1
    assert app_env.get_store().violations(include_demo=False).empty
    assert app_env.get_store().runs(include_demo=False).empty
    assert "Live" not in [c.get("props", {}).get("label") for c in app_env.build_ui().config["components"]]
