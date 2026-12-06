"""HelmetWatch Gradio app.

Phase 4: the Image tab (upload or pick a sample, see each worker's status, the verdict, the time it
took, and download a PDF report) and the About tab. Video / live / dashboard tabs arrive in Phase 5.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import traceback
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from helmetwatch import __version__

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # optional: every setting has a safe default

from helmetwatch.config import Runtime, load_thresholds  # noqa: E402
from helmetwatch.draw import annotate  # noqa: E402
from helmetwatch.report import build_report, report_path  # noqa: E402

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
                _detector = Detector()
            except Exception as e:  # missing settings, no network, bad file: shown in the UI, not a crash
                _detector_error = str(e)
                log.warning("model not loaded: %s", e)
        return _detector, _detector_error


def model_status() -> str:
    det, err = get_detector()
    if det is None:
        return ("**Model not loaded.** " + (err or "") + "\n\nSet `HF_MODEL_REPO` (or `LOCAL_MODEL_PATH`) in `.env`, "
                "see `.env.example`, then restart the app.")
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
            btn.click(check_image, [inp, second, pdf_on], [out_img, verdict, table, pdf, raw])
        with gr.Tab("About"):
            gr.Markdown(about_text())
        demo.load(model_status, None, status)
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_ui().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=[str(Runtime.from_env().output_dir)],
    )
