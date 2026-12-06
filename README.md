# HelmetWatch

Per-worker safety-helmet compliance for factory and warehouse camera footage: it detects every worker, decides
whether **that worker** is wearing a hard hat, and flags the scene as UNSAFE / CHECK NEEDED / SAFE.

> **Status: work in progress.** The data pipeline (Phase 1) and the training notebook (Phase 2) are done; the model is
> being trained. The app, video tracking and the live demo follow in the next phases. See [`CLAUDE.md`](CLAUDE.md) for the phase plan and progress.

## Data so far

- Public **Hard Hat Workers** dataset (7,063 images, public domain), converted to 3 classes: `person`, `helmet`, `no_helmet`.
- Near-duplicates removed with two perceptual hashes (whole image + centre crop). Duplicate groups never cross splits (checked: 0 leaks).
- Test split: 1,057 images with **955 bare heads** (`no_helmet`), so the most important metric rests on a meaningful sample.
- A 56-image **hard-case set** tagged by difficulty (tiny heads, crowds, low light, odd poses, back of head, ...).

Details, licences and citations: [`data/README.md`](data/README.md).

## Training

[`training/train_kaggle.ipynb`](training/train_kaggle.ipynb) runs top to bottom on Kaggle's free T4 GPU (setup steps are in
its first cell). It trains two YOLO26 sizes at 1280 px, keeps the one that is best at finding bare heads, picks
per-class confidence thresholds on validation (recall-first for `no_helmet`), evaluates on the test split and every
hard-case tag (per-class P/R/mAP, confusion matrix, worker-level accuracy, image verdict), and exports `best.pt`,
`best.onnx`, `class_thresholds.json` and `metrics.json` to the Hugging Face Hub. An optional CCTV-style set
(overhead factory views, see [`data/README.md`](data/README.md)) adds training images and its own test score. The same code runs as a 2-minute CPU
smoke test: `python training/kaggle_pipeline.py --smoke`.

## The app

`run.bat` (Windows) or `./run.sh` starts it at http://127.0.0.1:7860. **Image tab:** upload or paste a camera image
and press *Check image*. You get the image with a coloured box per worker (green helmet, red bare head, amber head
not checkable) under a verdict banner, a table of workers, the processing time, a two-page PDF report and the raw
JSON.

**Video tab:** upload a clip. Frames are sampled (`SAMPLE_FPS`, default 5 per second), each one is checked like an
image, and the workers are tracked with ByteTrack so each one keeps an ID and is **counted once**. A worker becomes a
**violation** only after NO HELMET has lasted `VIOLATION_SECONDS` (default 2 s) with no helmet frame in between, and
each worker is logged at most once, with an annotated snapshot. You get the annotated video (WebM), one row per
worker and the violations. **Live tab:** the browser webcam, or a USB webcam / RTSP camera opened by the
computer running the app (`CAMERA_SOURCE` in `.env`, so a stream password never sits in code or in the UI).
**Dashboard tab:** charts and tables from the SQLite log (`DB_PATH`): violations per day, per camera and per hour,
compliance rate and the latest snapshots. On first start an empty log is filled with made-up rows marked
**DEMO** (cameras `demo-…`) so the charts are not blank; untick *Show demo rows* or press *Delete demo rows*.
Optional **e-mail alerts** (`ALERTS_ENABLED=1`, a Gmail App Password in `.env`) attach the snapshot and wait
`ALERT_COOLDOWN_SECONDS` before alerting again for the same camera and worker. **About tab:** how the decision is made and its limits. The model is downloaded from the Hugging Face repo
set in `.env` (`HF_MODEL_REPO`), or loaded from `LOCAL_MODEL_PATH`.

## Check an image from the command line

```bash
python -m helmetwatch.predict path/to/image.jpg            # model from HF_MODEL_REPO / LOCAL_MODEL_PATH in .env
python -m helmetwatch.predict image.jpg --weights best.pt --json
```

Each worker gets HELMET, NO HELMET or UNKNOWN, and the image gets UNSAFE / CHECK NEEDED / SAFE / NO WORKERS FOUND.
A helmet only counts when it is on a head: one held at chest height or lying on a shelf is ignored. All decision
thresholds are in [`configs/thresholds.yaml`](configs/thresholds.yaml); the per-class confidences chosen on validation
during training (`class_thresholds.json`) are loaded with the model. Exit code 1 means at least one image needs
attention, so the command also works in scripts.

## Quick start

Windows: double-click `run.bat`. macOS / Linux: `./run.sh`. Either one creates a virtual environment, installs pinned
packages (Python 3.11 or 3.12 required) and opens the app at http://127.0.0.1:7860.

Rebuild the dataset and run the tests:

```bash
pip install -r requirements-dev.txt
python scripts/download_data.py
python scripts/prepare_data.py
python -m pytest
```

## Licence

AGPL-3.0 (see [`LICENSE`](LICENSE)), matching the Ultralytics YOLO library it builds on.
