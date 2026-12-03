# HelmetWatch

Per-worker safety-helmet compliance for factory and warehouse camera footage: it detects every worker, decides
whether **that worker** is wearing a hard hat, and flags the scene as UNSAFE / CHECK NEEDED / SAFE.

> **Status: work in progress.** The data pipeline is done (Phase 1). Training, the app, video tracking and the live demo
> follow in the next phases. See [`CLAUDE.md`](CLAUDE.md) for the phase plan and progress.

## Data so far

- Public **Hard Hat Workers** dataset (7,063 images, public domain), converted to 3 classes: `person`, `helmet`, `no_helmet`.
- Near-duplicates removed with two perceptual hashes (whole image + centre crop). Duplicate groups never cross splits (checked: 0 leaks).
- Test split: 1,057 images with **955 bare heads** (`no_helmet`), so the most important metric rests on a meaningful sample.
- A 56-image **hard-case set** tagged by difficulty (tiny heads, crowds, low light, odd poses, back of head, ...).

Details, licences and citations: [`data/README.md`](data/README.md).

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
