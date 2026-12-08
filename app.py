"""HelmetWatch Gradio app.

Tabs: Image (one photo -> per-worker status, verdict, PDF), Video (a file -> tracked workers, violations
after the persistence window, annotated video), Live (browser webcam, or a webcam / RTSP stream read by the
server), Dashboard (the SQLite violation log) and About.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import gradio as gr
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from helmetwatch import __version__

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # optional: every setting has a safe default

from helmetwatch.alerts import Alerter, AlertSettings  # noqa: E402
from helmetwatch.config import Runtime, VideoSettings, load_thresholds  # noqa: E402
from helmetwatch.draw import annotate  # noqa: E402
from helmetwatch.report import build_report, report_path  # noqa: E402
from helmetwatch.store import Store  # noqa: E402
from helmetwatch.video import LatestFrameReader, Monitor, VideoWriter, mask_source, sample_file, video_info  # noqa: E402

log = logging.getLogger("helmetwatch")
SAMPLES = ROOT / "samples"
VERDICT_TEXT = {
    "UNSAFE": "At least one worker has **no helmet**.",
    "CHECK NEEDED": "No bare head seen, but at least one worker's head **could not be checked**.",
    "SAFE": "Every worker found is wearing a helmet.",
    "NO WORKERS FOUND": "No workers were found in this image.",
}

# ------------------------------------------------------------------ model (loaded once, on first use)

_detector, _detector_error = None, None
_lock = threading.Lock()


def get_detector():
    """(Detector or None, error message or None). Loading can take a while the first time (Hub download)."""
    global _detector, _detector_error
    with _lock:
        if _detector is None and _detector_error is None:
            try:
                from helmetwatch.detector import Detector
                _detector = Detector(hosted=public_demo(), warmup=not public_demo())
            except Exception as e:  # missing settings, no network, bad file: shown in the UI, not a crash
                _detector_error = str(e)
                log.warning("model not loaded: %s", e)
        return _detector, _detector_error


def model_status() -> str:
    det, err = get_detector()
    if det is None:
        return "**Model not loaded.** " + (err or "") + " Restart the app after changing `.env`."
    t = det.thresholds
    note = f" (no {', '.join(det.missing)} class)" if det.missing else ""
    return (f"Model `{det.weights.name}`{note} · input {t.model.imgsz} px · thresholds from {t.source}: "
            + ", ".join(f"{k} {v:.2f}" for k, v in t.class_thresholds.items()))


# ------------------------------------------------------------------ image tab

EMPTY_TABLE = pd.DataFrame(columns=["#", "status", "head conf.", "found by", "note"])


def check_image(image: np.ndarray | None, second_look: bool, make_pdf: bool):
    """Gradio handler: (annotated image, verdict markdown, workers table, PDF file, JSON)."""
    if image is None:
        return None, "Upload an image or pick a sample first.", EMPTY_TABLE, None, None
    det, err = get_detector()
    if det is None:
        return None, f"**The model is not available.** {err}", EMPTY_TABLE, None, None
    try:
        image = np.ascontiguousarray(image[..., :3])  # drop an alpha channel (PNG)
        result, timing = det.analyse(image, second_look=second_look)
        drawn = annotate(image, result)
        rows = [[w.id, w.status, "-" if w.head_conf is None else round(w.head_conf, 2), w.source, w.reason or ""]
                for w in result.workers]
        table = pd.DataFrame(rows, columns=EMPTY_TABLE.columns) if rows else EMPTY_TABLE
        c = result.counts
        md = (f"## {result.verdict}\n{VERDICT_TEXT[result.verdict]}\n\n"
              f"**{len(result.workers)} workers:** {c['HELMET']} helmet · {c['NO HELMET']} no helmet · "
              f"{c['UNKNOWN']} unknown"
              + (f" · {len(result.loose_helmets)} helmet(s) not on a head ignored" if result.loose_helmets else "")
              + f"\n\n⏱ **{timing.total_ms / 1000:.2f} s** on {det.device.upper()} "
              f"(detection {timing.detect_ms:.0f} ms, worker logic and {result.second_looks} zoomed re-check(s) "
              f"{timing.second_look_ms:.0f} ms)")
        pdf = None
        if make_pdf:
            rt = Runtime.from_env()
            pdf = build_report(report_path(rt.output_dir), drawn, result, source_name="uploaded image",
                               model_name=det.weights.name, thresholds=det.thresholds.class_thresholds,
                               thresholds_source=det.thresholds.source, timing_ms=vars(timing))
            pdf = str(pdf)
        payload = {"checked_at": datetime.now().isoformat(timespec="seconds"), **result.to_dict(),
                   "timing_ms": vars(timing)}
        return drawn, md, table, pdf, payload
    except Exception as e:  # never show a stack trace page to the user
        log.error("image check failed: %s\n%s", e, traceback.format_exc())
        return None, f"**Something went wrong while checking this image:** {e}", EMPTY_TABLE, None, None


def sample_images() -> list[str]:
    if not SAMPLES.is_dir():
        return []
    return sorted(str(p) for p in SAMPLES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


# ------------------------------------------------------------------ shared: log, alerts

_store, _alerter = None, None


def public_demo() -> bool:
    return os.getenv("HELMETWATCH_PUBLIC_DEMO") == "1" or bool(os.getenv("SPACE_ID"))


def get_store() -> Store:
    """The SQLite log (created on first use; filled with clearly-marked demo rows if empty and SEED_DEMO_DATA=1)."""
    global _store
    with _lock:
        if _store is None:
            vs = VideoSettings.from_env()
            _store = Store(vs.db_path)
            if vs.seed_demo_data:
                _store.seed_demo()
        return _store


def get_alerter() -> Alerter:
    global _alerter
    with _lock:
        if _alerter is None:
            _alerter = Alerter(AlertSettings.from_env())
        return _alerter


def alerts_line() -> str:
    if public_demo():
        return "E-mail alerts are available in local mode."
    p = get_alerter().s.problem
    return "E-mail alerts: **on**" if p is None else f"E-mail alerts: {p}."


EVENT_COLS = ["time", "worker", "no helmet for (s)", "bare head first seen (s)", "alert", "snapshot"]
WORKER_COLS = ["worker", "status", "in view from (s)", "to (s)", "frames", "violation at (s)", "note"]


def events_table(events: list[dict]) -> pd.DataFrame:
    rows = [[e["ts"][11:], e["track_id"], e["seconds"], e["stream_time"], e.get("alert", "-"),
             Path(e["snapshot"]).name if e.get("snapshot") else "-"] for e in events]
    return pd.DataFrame(rows, columns=EVENT_COLS)


def snapshots(events: list[dict]) -> list[tuple[str, str]]:
    return [(e["snapshot"], f"worker #{e['track_id']} · {e['ts'][11:]}") for e in events if e.get("snapshot")]


def new_monitor(det, camera: str, source: str, kind: str, fps: float, seconds: float) -> Monitor:
    return Monitor(det, camera=(camera or "").strip() or VideoSettings.from_env().camera_name, source=source,
                   kind=kind, sample_fps=fps, violation_seconds=seconds, out_dir=Runtime.from_env().output_dir,
                   store=None if public_demo() else get_store(),
                   alerter=None if public_demo() else get_alerter())


def run_summary_md(m: Monitor, run: dict | None = None, done: bool = False) -> str:
    c = m.tracker.counts()
    ms = f"{np.mean(m.ms) / 1000:.2f} s per frame" if m.ms else "-"
    head = "### Finished" if done else "### Analysing…"
    return (f"{head}\n**{c['workers']} workers** counted once each: {c['HELMET']} helmet · {c['NO HELMET']} no helmet · "
            f"{c['UNKNOWN']} unknown · **{c['violations']} violation(s) "
            f"{'detected' if public_demo() else 'logged'}** "
            f"(NO HELMET for ≥ {m.violation_seconds:g} s)\n\n"
            f"{m.tracker.frames} frames analysed at {m.sample_fps:g} per second of video · {ms} on "
            f"{m.det.device.upper()} · camera `{m.camera}` · {alerts_line()}")


# ------------------------------------------------------------------ video tab

def check_video(path, fps: float, seconds: float, max_seconds: float, camera: str):
    """Generator: (current frame, status md, annotated video, workers table, events table, snapshots)."""
    empty_w, empty_e = pd.DataFrame(columns=WORKER_COLS), pd.DataFrame(columns=EVENT_COLS)
    if not path:
        yield None, "Upload a video first.", None, empty_w, empty_e, []
        return
    det, err = get_detector()
    if det is None:
        yield None, f"**The model is not available.** {err}", None, empty_w, empty_e, []
        return
    writer, m = None, None
    try:
        info = video_info(path)
        m = new_monitor(det, camera, Path(path).name, "video", float(fps), float(seconds))
        out_dir = Runtime.from_env().output_dir / "videos"
        writer = VideoWriter(out_dir / f"helmetwatch_{uuid4().hex}", float(fps))
        total = info["seconds"] and min(info["seconds"], float(max_seconds))
        last_ui = 0.0
        for t, frame in sample_file(path, float(fps), float(max_seconds)):
            drawn, _ = m.process(frame, t)
            writer.write(drawn)
            if time.monotonic() - last_ui > 1.0:  # refresh the page about once a second
                last_ui = time.monotonic()
                prog = f" · {t:.0f} / {total:.0f} s" if total else f" · {t:.0f} s"
                yield (drawn, run_summary_md(m) + prog, None, pd.DataFrame(m.tracker.workers_summary(), columns=WORKER_COLS),
                       events_table(m.events), snapshots(m.events))
        if not m.tracker.frames:
            yield None, "**No frames could be read from this file.** Is it a video (MP4, AVI, MOV, WebM)?", None, empty_w, empty_e, []
            return
        run = m.finish()
        video = writer.close()
        writer = None
        yield (m.last_frame, run_summary_md(m, run, done=True), str(video) if video else None,
               pd.DataFrame(m.tracker.workers_summary(), columns=WORKER_COLS), events_table(m.events), snapshots(m.events))
    except Exception as e:
        log.error("video check failed: %s\n%s", e, traceback.format_exc())
        yield None, f"**Something went wrong while checking this video:** {e}", None, empty_w, empty_e, []
    finally:
        if writer is not None:
            writer.close()


# ------------------------------------------------------------------ live tab

class LiveSession:
    """Per-browser-session live state (kept in gr.State)."""

    def __init__(self, monitor: Monitor):
        self.monitor, self.start, self.last = monitor, time.monotonic(), 0.0
        self.stop = threading.Event()


def webcam_frame(frame, state: LiveSession | None, fps: float, seconds: float, camera: str):
    """Streaming handler for the browser webcam: (annotated frame, status md, events table, state)."""
    if frame is None:
        return gr.skip(), gr.skip(), gr.skip(), state
    det, err = get_detector()
    if det is None:
        return None, f"**The model is not available.** {err}", gr.skip(), state
    if state is None:
        state = LiveSession(new_monitor(det, camera or "webcam", "browser webcam", "webcam", float(fps), float(seconds)))
    now = time.monotonic()
    if now - state.last < 1.0 / float(fps):  # the browser sends frames faster than we analyse them
        return gr.skip(), gr.skip(), gr.skip(), state
    state.last = now
    try:
        drawn, _ = state.monitor.process(np.ascontiguousarray(frame[..., :3]), now - state.start)
        return drawn, run_summary_md(state.monitor), events_table(state.monitor.events), state
    except Exception as e:
        log.error("webcam frame failed: %s", e)
        return gr.skip(), f"**Error:** {e}", gr.skip(), state


def stop_session(state: LiveSession | None):
    """Stop button: end the live session and write its summary to the log."""
    if state is None:
        return "Not running.", None
    state.stop.set()
    run = state.monitor.finish()
    return run_summary_md(state.monitor, run, done=True), None


def stream_camera(source: str, fps: float, seconds: float, camera: str, state: LiveSession | None):
    """Generator for a webcam / RTSP stream opened by the server: (frame, status md, events table, state)."""
    det, err = get_detector()
    if det is None:
        yield None, f"**The model is not available.** {err}", gr.skip(), None
        return
    vs = VideoSettings.from_env()
    src = (source or "").strip() or vs.camera_source
    if state is not None:
        state.stop.set()
    try:
        reader = LatestFrameReader(src)
    except Exception as e:
        yield None, (f"**Could not open `{mask_source(src)}`.** {e}. A webcam index (0, 1…) works only when the app runs "
                     f"on the computer the camera is plugged into; on a hosted app use the browser webcam above."), gr.skip(), None
        return
    state = LiveSession(new_monitor(det, camera or vs.camera_name, src, "stream", float(fps), float(seconds)))
    try:
        while not state.stop.is_set():
            frame = reader.read(timeout=10)
            if frame is None:
                yield gr.skip(), f"**The stream stopped:** {reader.error or 'no frame for 10 s'}.", gr.skip(), state
                break
            now = time.monotonic()
            drawn, _ = state.monitor.process(frame, now - state.start)
            yield drawn, run_summary_md(state.monitor), events_table(state.monitor.events), state
            wait = 1.0 / float(fps) - (time.monotonic() - now)
            if wait > 0:
                state.stop.wait(wait)
    finally:
        reader.close()
        if not state.stop.is_set():  # ended by itself (stream lost); the Stop button logs the run otherwise
            state.stop.set()
            state.monitor.finish()


# ------------------------------------------------------------------ dashboard tab

def dashboard(include_demo: bool, days: float):
    """(KPI markdown, per-day df, per-camera df, per-hour df, recent violations df, snapshot gallery)."""
    st = get_store()
    days = int(days)
    v, r = st.violations(include_demo, days), st.runs(include_demo, days)
    n_demo = st.count("violations", demo=True) + st.count("runs", demo=True)
    workers = int(r["workers"].sum()) if len(r) else 0
    bad = int(r["no_helmet"].sum()) if len(r) else 0
    good = int(r["helmet"].sum()) if len(r) else 0
    rate = f"{good / (good + bad):.0%}" if good + bad else "-"
    today = v[v["ts"].dt.date == datetime.now().date()] if len(v) else v
    demo_note = (f"\n\n> ⚠ **Includes made-up demo rows** (cameras named `demo-…`; {n_demo} rows). Untick "
                 f"*Show demo rows* to hide them, using the dashboard filter." if include_demo and n_demo else "")
    md = (f"### Last {days} days\n| violations | today | videos / sessions | workers counted | compliance |\n"
          f"|---:|---:|---:|---:|---:|\n| **{len(v)}** | {len(today)} | {len(r)} | {workers} | {rate} |\n\n"
          f"Compliance = helmeted workers ÷ workers with a decided status. {alerts_line()}" + demo_note)
    if len(v):
        per_day = v.assign(day=v["ts"].dt.strftime("%Y-%m-%d")).groupby("day").size().reset_index(name="violations")
        per_cam = v.groupby("camera").size().reset_index(name="violations")
        per_hour = (v.assign(hour=v["ts"].dt.hour).groupby("hour").size()
                    .reindex(range(24), fill_value=0).reset_index(name="violations"))
        per_hour["hour"] = per_hour["hour"].map(lambda h: f"{h:02d}:00")
    else:
        per_day = pd.DataFrame({"day": [], "violations": []})
        per_cam = pd.DataFrame({"camera": [], "violations": []})
        per_hour = pd.DataFrame({"hour": [], "violations": []})
    recent = v.head(200).copy()
    if len(recent):
        recent["ts"] = recent["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
        recent["demo"] = recent["demo"].map({1: "DEMO", 0: ""})
        recent["snapshot"] = recent["snapshot"].map(lambda p: Path(p).name if isinstance(p, str) and p else "-")
        recent = recent[["ts", "camera", "source", "track_id", "seconds", "head_conf", "snapshot", "demo"]]
    else:
        recent = pd.DataFrame(columns=["ts", "camera", "source", "track_id", "seconds", "head_conf", "snapshot", "demo"])
    gallery = [(p, f"{c} · {str(t)[:16]}") for p, c, t in zip(v["snapshot"], v["camera"], v["ts"])
               if isinstance(p, str) and p and Path(p).exists()][:24]
    return md, per_day, per_cam, per_hour, recent, gallery


def delete_demo(include_demo: bool, days: float):
    if public_demo():
        return dashboard(include_demo, days)
    n = get_store().delete_demo()
    gr.Info(f"Deleted {n} demo rows.")
    return dashboard(include_demo, days)


# ------------------------------------------------------------------ about tab

def dataset_summary() -> str:
    """Markdown table from data/yolo/report.json if the dataset has been prepared locally."""
    report = ROOT / "data" / "yolo" / "report.json"
    if not report.exists():
        return "_The training dataset is not prepared on this machine (it is built on Kaggle)._"
    v = json.loads(report.read_text(encoding="utf-8"))["validation"]
    rows = ["| split | images | person | helmet | no_helmet |", "|---|---:|---:|---:|---:|"]
    for s in ("train", "val", "test"):
        c = v["instances"][s]
        rows.append(f"| {s} | {v['images'][s]} | {c.get('person', 0)} | {c.get('helmet', 0)} | {c.get('no_helmet', 0)} |")
    return "\n".join(rows)


def about_text() -> str:
    t = load_thresholds()
    L = t.linking
    return f"""
### How a worker is checked
1. A YOLO26 model fine-tuned on public helmet datasets finds **people**, **helmets on heads** and **bare heads**.
2. Each head is linked to at most one body. A head counts only if it sits at the **top** of that body
   (within about one head-height of the top edge, upper {L.zone_below:.0%} of the box). A helmet carried at chest
   height or lying nearby therefore never makes a worker compliant.
3. A body without a head gets one zoomed **second look** around where its head should be.
4. Each worker is **HELMET**, **NO HELMET** or **UNKNOWN** (no head could be checked). A bare head whose
   body was not detected still counts as a NO HELMET worker.
5. Verdict: any NO HELMET → **UNSAFE**; otherwise any UNKNOWN → **CHECK NEEDED**; otherwise **SAFE**.

All thresholds are in `configs/thresholds.yaml`; the per-class confidences are chosen on the validation
split during training (the bare-head threshold keeps validation recall ≥ 0.90, because a missed bare head
is the costly mistake).

### Video and live
* Frames are sampled ({VideoSettings.from_env().sample_fps:g} per second by default) and each one is checked as
  above. Workers are then tracked with **ByteTrack**, so a worker keeps one ID and is **counted once**.
* A **violation** needs NO HELMET to last {VideoSettings.from_env().violation_seconds:g} s
  across consecutive observations. Local mode saves one log row per track with a snapshot.
* Optional e-mail alerts (Gmail App Password in `.env`) have a cool-down per camera and worker.

### Limits
* Training photos are mostly eye-level construction sites; high overhead cameras, caps, hoods and helmets
  held in the hand are rare in the data, so treat those results with more care.
* This is a decision aid: a person should confirm UNSAFE and CHECK NEEDED results.

### Training data on this machine
{dataset_summary()}
"""


# ------------------------------------------------------------------ layout

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="HelmetWatch") as demo:
        gr.Markdown(f"# HelmetWatch `v{__version__}`\nPer-worker safety-helmet compliance from camera images.")
        if not public_demo():
            status = gr.Markdown("_Loading model…_")
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="numpy", label="Camera image", sources=["upload", "clipboard"])
                    with gr.Row():
                        second = gr.Checkbox(True, label="Second look for workers without a visible head")
                        pdf_on = gr.Checkbox(True, label="Make a PDF report")
                    btn = gr.Button("Check image", variant="primary")
                    samples = sample_images()
                    if samples:
                        gr.Examples(examples=[[s] for s in samples], inputs=[inp], label="Samples (click one)")
                with gr.Column(scale=1):
                    out_img = gr.Image(type="numpy", label="Result", show_label=False, interactive=False)
                    verdict = gr.Markdown()
            table = gr.Dataframe(value=EMPTY_TABLE, label="Workers", interactive=False)
            with gr.Row():
                pdf = gr.File(label="PDF report", interactive=False)
                raw = gr.JSON(label="Raw result (JSON)")
            btn.click(check_image, [inp, second, pdf_on], [out_img, verdict, table, pdf, raw],
                      concurrency_id="inference")
        vs = VideoSettings.from_env()
        with gr.Tab("Video"):
            gr.Markdown("Each tracked worker is counted once. A violation requires consecutive bare-head "
                        "observations for the full persistence window. Start with a short clip.")
            if public_demo():
                gr.Markdown("Upload results are returned for this run. The shared dashboard shows sample data.")
            with gr.Row():
                with gr.Column(scale=1):
                    vid = gr.Video(label="Video file", sources=["upload"])
                    with gr.Row():
                        v_fps = gr.Slider(0.5, 10, value=vs.sample_fps, step=0.5, label="Frames analysed per second")
                        v_sec = gr.Slider(0.5, 10, value=vs.violation_seconds, step=0.5,
                                          label="Persistence window (s of NO HELMET)")
                    with gr.Row():
                        v_max = gr.Slider(5, 600, value=60, step=5, label="Analyse at most the first … s")
                        v_cam = gr.Textbox(value=vs.camera_name, label="Camera name (stored with violations)")
                    v_btn = gr.Button("Check video", variant="primary")
                with gr.Column(scale=1):
                    v_frame = gr.Image(type="numpy", show_label=False, interactive=False)
                    v_md = gr.Markdown()
            v_out = gr.Video(label="Annotated video (analysed frames only)", interactive=False)
            v_workers = gr.Dataframe(value=pd.DataFrame(columns=WORKER_COLS), label="Workers (one row each)",
                                     interactive=False)
            with gr.Row():
                v_events = gr.Dataframe(value=pd.DataFrame(columns=EVENT_COLS), label="Violations",
                                        interactive=False)
                v_gallery = gr.Gallery(label="Violation snapshots", columns=3, height=260)
            v_btn.click(check_video, [vid, v_fps, v_sec, v_max, v_cam],
                        [v_frame, v_md, v_out, v_workers, v_events, v_gallery], concurrency_limit=1,
                        concurrency_id="inference")

        if not public_demo():
            with gr.Tab("Live"):
                gr.Markdown("**Browser webcam**: allow camera access, then press record; frames are analysed while it "
                            "streams. Press *Stop and save* to write the session to the log.")
                with gr.Row():
                    l_fps = gr.Slider(0.5, 5, value=min(vs.sample_fps, 2.0), step=0.5, label="Frames analysed per second")
                    l_sec = gr.Slider(0.5, 10, value=vs.violation_seconds, step=0.5, label="Persistence window (s)")
                    l_cam = gr.Textbox(value=vs.camera_name, label="Camera name")
                with gr.Row():
                    cam_in = gr.Image(sources=["webcam"], type="numpy", streaming=True, label="Webcam")
                    cam_out = gr.Image(type="numpy", show_label=False, interactive=False)
                cam_md = gr.Markdown()
                cam_events = gr.Dataframe(value=pd.DataFrame(columns=EVENT_COLS), label="Violations", interactive=False)
                cam_state = gr.State(None)
                cam_stop = gr.Button("Stop and save session")
                cam_in.stream(webcam_frame, [cam_in, cam_state, l_fps, l_sec, l_cam],
                              [cam_out, cam_md, cam_events, cam_state], stream_every=0.25, concurrency_limit=1)
                cam_stop.click(stop_session, [cam_state], [cam_md, cam_state])

                gr.Markdown("---\n**Camera opened by the server** (a USB webcam on the computer running the app, or an "
                            "RTSP camera on its network). Leave the source empty to use `CAMERA_SOURCE` from `.env`, so "
                            "a stream password never has to be typed here.")
                with gr.Row():
                    s_src = gr.Textbox(label="Source (webcam index like 0, or rtsp://…)", placeholder="empty = CAMERA_SOURCE",
                                       type="password")
                    s_start = gr.Button("Start", variant="primary")
                    s_stop = gr.Button("Stop and save")
                s_out = gr.Image(type="numpy", show_label=False, interactive=False)
                s_md = gr.Markdown()
                s_events = gr.Dataframe(value=pd.DataFrame(columns=EVENT_COLS), label="Violations", interactive=False)
                s_state = gr.State(None)
                s_start.click(stream_camera, [s_src, l_fps, l_sec, l_cam, s_state], [s_out, s_md, s_events, s_state],
                              concurrency_limit=2)
                s_stop.click(stop_session, [s_state], [s_md, s_state])

        with gr.Tab("Dashboard") as dash_tab:
            with gr.Row():
                d_demo = gr.Checkbox(True, label="Show demo rows")
                d_days = gr.Slider(1, 90, value=14, step=1, label="Days")
                d_refresh = gr.Button("Refresh")
                if not public_demo():
                    d_delete = gr.Button("Delete demo rows", variant="stop")
            d_md = gr.Markdown()
            with gr.Row():
                d_day = gr.BarPlot(x="day", y="violations", title="Violations per day", height=260, y_lim=[0, None])
                d_cam = gr.BarPlot(x="camera", y="violations", title="By camera", height=260, y_lim=[0, None])
            d_hour = gr.BarPlot(x="hour", y="violations", title="By hour of day", height=240, y_lim=[0, None])
            d_recent = gr.Dataframe(label="Recent violations", interactive=False)
            d_gallery = gr.Gallery(label="Latest snapshots", columns=6, height=240)
            d_out = [d_md, d_day, d_cam, d_hour, d_recent, d_gallery]
            for ev in (d_refresh.click, d_demo.change, d_days.release, dash_tab.select):
                ev(dashboard, [d_demo, d_days], d_out)
            if not public_demo():
                d_delete.click(delete_demo, [d_demo, d_days], d_out)

        with gr.Tab("About"):
            gr.Markdown(about_text())
        if not public_demo():
            demo.load(model_status, None, status, concurrency_id="inference")
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_ui().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=[] if public_demo() else [str(Runtime.from_env().output_dir)],
    )
