"""HelmetWatch Gradio app.

Phase 1 placeholder: proves the one-command start works and shows the prepared dataset
statistics. Image / video / live / dashboard tabs arrive in Phases 4-5.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from helmetwatch import __version__

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # optional: every setting has a safe default


def dataset_summary() -> str:
    """Markdown table from data/yolo/report.json if the dataset has been prepared locally."""
    report = ROOT / "data" / "yolo" / "report.json"
    if not report.exists():
        return ("_Dataset not prepared on this machine yet._ Run `python scripts/download_data.py` "
                "then `python scripts/prepare_data.py` to build it.")
    v = json.loads(report.read_text(encoding="utf-8"))["validation"]
    rows = ["| split | images | person | helmet | no_helmet |", "|---|---:|---:|---:|---:|"]
    for s in ("train", "val", "test"):
        c = v["instances"][s]
        rows.append(f"| {s} | {v['images'][s]} | {c.get('person', 0)} | {c.get('helmet', 0)} | {c.get('no_helmet', 0)} |")
    return "\n".join(rows)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="HelmetWatch") as demo:
        gr.Markdown(f"# HelmetWatch `v{__version__}`\nPer-worker safety-helmet compliance from camera images and video.")
        with gr.Tab("About"):
            gr.Markdown(
                "**Status:** the detector has not been trained yet (Phase 2 runs on Kaggle). "
                "This page confirms the app starts correctly.\n\n"
                "### Prepared dataset\n" + dataset_summary()
            )
    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
