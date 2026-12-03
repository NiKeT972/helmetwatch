# CLAUDE.md — HelmetWatch

## Project summary

HelmetWatch is a computer-vision portfolio project that checks safety-helmet compliance
in factory and warehouse camera footage, **per worker**. A YOLO detector, fine-tuned on
public datasets, finds `person`, `helmet` (worn) and `no_helmet` (bare head) boxes. A
rule layer then links each head to a body, labels each worker HELMET / NO HELMET /
UNKNOWN, and gives the image a verdict: UNSAFE / CHECK NEEDED / SAFE / NO WORKERS FOUND.
Beyond single images, it handles video, webcam and RTSP with ByteTrack IDs (each worker
counted once, and a violation only after NO HELMET has lasted N seconds). It also keeps a
SQLite violation log, can send optional email alerts with a cool-down, and has a
dashboard and PDF evidence. Training runs on Kaggle's free T4. Inference runs on CPU,
locally and on a free Hugging Face Space. Weights live on the Hugging Face Hub, never in git.

## Stack

- Python 3.11 / 3.12 (pinned in `requirements.txt`)
- Ultralytics YOLO (small model, chosen on validation), PyTorch CPU, OpenCV, NumPy
- Gradio (UI, local and HF Spaces), ReportLab (PDF), SQLite (violation log), pandas
- `imagehash` (near-duplicate detection in data prep), `huggingface_hub` (weights download/upload)
- pytest (tests)

## Folder layout (target — created phase by phase)

```
helmetwatch/              # Python package
  config.py               # loads configs/thresholds.yaml + .env
  geometry.py             # IoU, containment, dedupe, head-zone tests (pure NumPy)
  core.py                 # worker linking, status, verdict, second look
  detector.py             # model loading (HF Hub download) + inference wrapper
  draw.py / report.py     # annotated image, PDF report
  predict.py              # CLI: python -m helmetwatch.predict image.jpg
  video.py                # frame sampling, ByteTrack, persistence window
  store.py                # SQLite violation log
  alerts.py               # optional e-mail alerts with cool-down
configs/thresholds.yaml   # every threshold in one commented file
app.py                    # Gradio app (Image / Video / Webcam / Dashboard / About)
data/README.md            # dataset sources, licences, citations
scripts/                  # download + convert + check + split + hard-case tools
training/train_kaggle.ipynb
eval/evaluate.py          # worker-level metrics + CPU benchmark
tests/                    # pytest unit tests
samples/                  # 6–8 public-licence demo images (+ CREDITS.md)
docs/                     # REFERENCE_NOTES.md, screenshots, diagrams
run.bat / run.sh          # one-command start
```

## Commands

Windows (PowerShell or cmd):
```
run.bat                          :: creates .venv, installs, starts the app
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m helmetwatch.predict path\to\image.jpg
```

macOS / Linux:
```
./run.sh
.venv/bin/python -m pytest -q
.venv/bin/python -m helmetwatch.predict path/to/image.jpg
```

## Rules (apply in every phase)

- Never copy code or text from `_reference/` (gitignored, private). Learn, then write fresh code.
- Never use real company names or any real person's name, email or phone number anywhere in the repo.
- Never commit secrets, `.env`, `_reference/`, model weights, raw datasets or personal data.
  Run `git status` and check what is staged before every commit.
- The repo is **public**: every push is visible. Keep commit messages professional.
- Pin dependency versions. If unsure about a library's current API, read the installed version's docs or source.
- End of each phase: run tests → start the app and fix errors → update **Progress** below → commit → push →
  tell the user exactly how to check it on Windows → wait for "continue".
- Git: develop on the branch named by the session (currently `claude/festive-franklin-n8b9k1`);
  push with `git push -u origin <branch>`.
- To resume in a new session: "Read CLAUDE.md and continue from the next unfinished phase."

## Progress

- [x] **Phase 0** — `.gitignore` (first commit), `docs/REFERENCE_NOTES.md`, `CLAUDE.md`, `.env.example`, phase plan
- [ ] **Phase 1** — repo skeleton, licence, pinned requirements, run scripts; dataset download + convert to 3 classes + checks
      (class counts, empty labels, out-of-image boxes, pHash duplicates across splits); split with ≥ 200 test no_helmet;
      hard-case set tooling; `data/README.md` with licences/citations
- [ ] **Phase 2** — `training/train_kaggle.ipynb` (1280 px, small vs medium, auto-resume, OOM halving, recall-first per-class
      thresholds, test + hard-case eval, worker-level accuracy, export pt/ONNX/json, HF Hub upload).
      **Stop: user runs it on Kaggle and returns the exported files/metrics.**
- [ ] **Phase 3** — `core.py` worker logic + config file + unit tests + CLI `python -m helmetwatch.predict`
- [ ] **Phase 4** — Gradio image app, annotated output, PDF report, sample images with credits, timing shown
- [ ] **Phase 5** — video/webcam/RTSP with ByteTrack, persistence window, SQLite log, e-mail alerts, dashboard
- [ ] **Phase 6** — `eval/evaluate.py`: worker-level accuracy on test + hard-case sets, CPU speed benchmark, results in README
- [ ] **Phase 7** — deploy to HF Spaces, README (badge, screenshots, Mermaid diagram, metrics, limitations, credits),
      repo description/topics, resume bullets + 60-second pitch

## Decisions log

- No `main` branch existed on the remote. Work is pushed to the session branch; the user can make it the default or merge it.
- Model weights: HF Hub model repo, set by `HF_MODEL_REPO` in `.env` (never committed).
