---
title: HelmetWatch
sdk: docker
app_port: 7860
license: agpl-3.0
---

# HelmetWatch

Per-worker safety-helmet compliance for factory and warehouse camera footage: it detects every worker, decides
whether **that worker** is wearing a hard hat, and flags the scene as UNSAFE / CHECK NEEDED / SAFE.

> **Model status:** the recovery run reused both trained checkpoints, evaluated the selected YOLO26s model,
> and exported PyTorch and ONNX weights, class thresholds, and metrics. Test results are below.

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
JSON. **About tab:** how the decision is made and its limits. The model is downloaded from the Hugging Face repo
set in `.env` (`HF_MODEL_REPO`), or loaded from `LOCAL_MODEL_PATH`.

**Video** tracks workers with ByteTrack. An ID is counted once while the tracker retains it. A violation is confirmed
after consecutive sampled bare-head observations span the configured persistence window (default 2 s).
A helmet, an unclear head, or a missed frame interrupts the timer. Each track produces at most one violation.
A worker can receive a new ID after leaving view or if the tracker loses them.

**Live** handles a browser webcam or a camera connected to the app host, including RTSP.
**Dashboard** shows SQLite run totals, violations by day, hour and camera, and recent snapshots. Compliance is
the helmeted share of workers with a decided status. An empty dashboard can start with labelled sample data.
Optional SMTP email alerts are off by default. See [the environment template](.env.example) for local settings.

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

## Worker-level evaluation

Prepare the held-out test split using [the data guide](data/README.md), then run:

```bash
python eval/evaluate.py --weights path/to/best.onnx
```

Place the matching `class_thresholds.json` next to the weights. The report goes to
`outputs/worker_metrics.json`. It matches labelled heads one-to-one against the workers produced by the
app, reports worker accuracy, bare-head recall and verdict agreement for the test set and each hard-case
tag, and measures median and 95th-percentile CPU analysis latency after model warm-up. It reports the loaded
thresholds and the model input size. Image decoding and report generation are outside that latency measurement.
The dataset has sparse person labels and no explicit unclear-head labels, so there is no UNKNOWN accuracy score.
The image verdict comparison uses labelled heads and can disagree with the app when additional workers are unclear.

The Kaggle evaluation scores each labelled head at validation thresholds of `0.379` for `person`,
`0.357` for `helmet`, and `0.563` for `no_helmet`.

| Evaluation set | Images | Labelled-head accuracy | Bare-head recall |
| --- | ---: | ---: | ---: |
| Hard Hat Workers test | 1,057 | 95.25% | 90.68% |
| Tagged hard cases | 56 | 86.02% | 79.89% |
| Synthetic CCTV test | 16 | 91.67% | 84.62% |

The held-out box mAP50 was 0.975 overall, and mAP50–95 was 0.747. Bare-head recall fell to 42.86% in the
18 low-light hard cases. The CCTV split contains 13 labelled bare heads. These Kaggle results measure
labelled-head decisions. The local evaluator measures the app's worker decisions and CPU latency.

On the same 1,057 held-out images, the local CPU app correctly classified 90.42% of 3,829 labelled
workers and recalled 90.89% of bare heads. Image verdicts agreed with the labels 83.54% of the time.
The app flagged 173 of 187 images labelled unsafe (92.51%). CPU analysis latency was 671 ms median
and 1,791 ms at the 95th percentile after warm-up. Bare-head recall on the 18 low-light cases was 47.62%.

The ONNX export ran locally on six sample stills and three short clips generated from those stills. In the
mixed clip, five tracks remained stable across 18 frames. Its three bare-head tracks each logged a single
violation at the configured 2.0 seconds. Other samples showed a missed bare head and an extra track, so
detector errors can still affect counts and verdicts. The clips exercise short tracks under camera motion.

## Hosted demo

Use the included Dockerfile on port 7860 with a Docker-capable host. Hugging Face Docker Spaces require an
account eligible to create compute Spaces. HelmetWatch uses CPU inference.

Set `HF_MODEL_REPO` to the model repository and, for a private model, add `HF_TOKEN` as a Space secret.
The demo accepts image and video uploads when weights are configured. Its shared dashboard contains labelled
sample data and upload results are kept out of that dashboard. Live cameras and email alerts are available locally.
Free hosts can sleep and their temporary files can reset. The dashboard can be explored while the model is unavailable.

### Browser demo on Vercel

Import this repository into a Vercel Hobby project with `browser` as its Root Directory and no framework preset.
The static app runs the published 1280 px ONNX model in a Web Worker. Footage stays in the browser.
The first check downloads roughly 39 MB of weights. Use a current desktop browser and an MP4 or WebM clip.

The browser demo applies the published class thresholds to individual frames, samples video at 2 FPS, and
associates worker boxes by overlap. Its dashboard keeps up to 100 completed clip summaries in that browser.
For photos, **Look again for bare heads** runs the detector on zoomed crops for up to three unclear workers.
A helmet candidate from a recheck requires manual review. This optional check takes longer and can miss
workers the first pass did not detect. Video uses a single pass per frame. The desktop app provides ByteTrack,
downloadable annotated videos, live cameras, and email alerts.

Dark photos and clips with at least half of their sampled frames in low light prompt manual review.
Confirmed violations still appear in the results. The browser dashboard retains the count of low-light clips.
The **Brighten preview for manual review** option adjusts only the displayed photo or sampled video frame.

To run the static demo locally, use `python -m http.server 8765 --directory browser` and open
`http://127.0.0.1:8765`. Run `node --test tests/browser_logic.test.mjs` for the browser decision and timing checks.

## Licence

AGPL-3.0 (see [`LICENSE`](LICENSE)), matching the Ultralytics YOLO library it builds on.
