"""Write training/train_kaggle.ipynb from the cells below (python training/build_notebook.py).

The notebook is generated so its code stays reviewable in plain Python and in git diffs.
Cells use subprocess instead of `!` shell magics, so the same code also runs outside Jupyter
(the smoke test runs it with HELMETWATCH_WORK pointing at a scratch folder).
"""

from __future__ import annotations

import json
from pathlib import Path

INTRO = """# HelmetWatch: train the helmet detector on Kaggle (free GPU)

This notebook downloads the public **Hard Hat Workers** dataset, cleans and splits it, adds person boxes,
trains **two YOLO26 sizes** at 1280 px, keeps the one that is best at finding **bare heads**, chooses
per-class confidence thresholds, evaluates on the test split and the tagged hard-case set, and exports
`best.pt`, `best.onnx`, `class_thresholds.json` and `metrics.json`. Weights never go into git: if you add a
Hugging Face token they are uploaded to your Hugging Face account.

## Setup, once (about 5 minutes)

1. **Kaggle account**: sign in at kaggle.com. In *Settings → Phone verification*, verify your phone
   (Kaggle allows Internet and GPU only on verified accounts).
2. **Import this notebook**: *Create → New Notebook*, then *File → Import Notebook* and upload
   `train_kaggle.ipynb` (download it from the GitHub repo: open the file, then *Download raw file*).
3. **Right-hand panel → Session options**: *Accelerator* = **GPU T4 x2** (one GPU is used), *Internet* = **On**.
4. **Hugging Face token** (optional, recommended): on huggingface.co open *Settings → Access Tokens →
   Create new token*, type **Write**, copy it. In Kaggle: *Add-ons → Secrets → Add Secret*, label
   **`HF_TOKEN`**, paste the value, and tick the box that attaches it to this notebook.
   Without a token everything still runs; you then download the `export` folder by hand.
5. **CCTV-style images** (optional, recommended): *Add Input → Datasets → Your Datasets* →
   the private dataset you made from `helmetwatch_cctv.zip`. The notebook finds it under `/kaggle/input`,
   adds its training images and reports its test images separately. Without it, training uses Hard Hat Workers only.

## Run (about 10-11 hours, no need to keep the browser open)

* Optional 10-minute check first: set `SMOKE = True` in the settings cell and click *Run All*.
  Set it back to `False` afterwards.
* Real run: *Save Version* (top right) → **Save & Run All (Commit)** → *Save*.
  Kaggle runs it in the background. Follow it under *View Active Events*.

If the run stops before the end (Kaggle's 12-hour limit), open the stopped version, then *Add Input →
Your Work → Notebooks* → this notebook's last version, and commit again: finished models are skipped
and an unfinished one resumes from its last checkpoint.

## When it is done

Open the finished version → **Output** tab → download `export/metrics.json` and `export/class_thresholds.json`
(and `best.onnx` / `best.pt` if you did not set a Hugging Face token). Send `metrics.json` back.
"""

SETTINGS = """# ---- settings ---------------------------------------------------------------
import os
from pathlib import Path

REPO_URL = "https://github.com/NiKeT972/helmetwatch.git"
BRANCH = "claude/festive-franklin-n8b9k1"   # change to "main" once the work is merged there
SMOKE = False      # True = 10-minute trial (tiny data, small images, 1 epoch per model) to check the setup

IMGSZ = 1280
CANDIDATES = [     # run name, COCO-pretrained weights, starting batch size, training hours
    ("yolo26s", "yolo26s.pt", 16, 4.5),
    ("yolo26m", "yolo26m.pt", 8, 5.0),
]
HF_MODEL_REPO = ""  # empty = <your-hf-username>/helmetwatch

WORK = Path(os.environ.get("HELMETWATCH_WORK", "/kaggle/working"))  # kept as the notebook's output
CODE = Path(os.environ.get("HELMETWATCH_CODE", "/tmp/helmetwatch"))  # code + dataset (not kept)
"""

SETUP = """# ---- install pinned packages, get the code ------------------------------------
import subprocess, sys, time
T0 = time.time()

def run(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

run("nvidia-smi || echo 'no GPU found - check Session options -> Accelerator'")
run(f'{sys.executable} -m pip install -q "ultralytics==8.4.226" "ImageHash==4.3.2" "onnx==1.23.2" "onnxslim==0.1.99"')
if (CODE / ".git").exists():
    run(f"git -C {CODE} pull --ff-only")
else:
    run(f"git clone --depth 1 -b {BRANCH} {REPO_URL} {CODE}")
sys.path[:0] = [str(CODE), str(CODE / "training")]

# no experiment-tracking logins in a headless run
os.environ["WANDB_MODE"] = "disabled"
from ultralytics import settings
settings.update({k: False for k in ("wandb", "comet", "clearml", "mlflow", "dvc", "raytune", "tensorboard")})

import torch
import kaggle_pipeline as kp
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only - training would take days)")

try:  # the Hugging Face token comes from Kaggle Secrets; it is never printed or saved
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
print("Hugging Face upload:", "on" if HF_TOKEN and not SMOKE else "off")
"""

CONFIG = """cfg = kp.Config(
    data_dir=CODE / "data" / "yolo", hardcase_dir=CODE / "data" / "hardcase",
    runs_dir=WORK / "runs", export_dir=WORK / "export", resume_roots=[Path("/kaggle/input")],
    imgsz=IMGSZ, device="0" if torch.cuda.is_available() else "cpu",
    candidates=[kp.Candidate(*c) for c in CANDIDATES],
)
if SMOKE:
    cfg.smoke, cfg.imgsz = True, 320
    cfg.candidates = [kp.Candidate("smoke_n", "yolo26n.pt", 8, None, 1), kp.Candidate("smoke_s", "yolo26s.pt", 8, None, 1)]
cfg
"""

DATA_MD = """## 1. Data
Download (~255 MB) → convert to 3 classes with box checks → near-duplicate grouping → leak-free split →
person boxes from a COCO model (human labels win) → the committed hard-case selection (56 test images) →
the CCTV-style set, if attached (its training part joins the train split; its test part is scored on its own)."""

DATA = """data_report = kp.prepare_data(cfg, limit=150 if SMOKE else None,
                              pseudo_model="yolo26n.pt" if SMOKE else "yolo26m.pt")
v = data_report["validation"]
print("images:", v["images"])
print("labelled boxes (before person pseudo-labels):")
for split, counts in v["instances"].items():
    print(f"  {split:5s}", counts)
print("person boxes added by pseudo-labelling:",
      {s: d["persons_added"] for s, d in data_report["pseudo_persons"]["splits"].items()})
cctv = data_report.get("cctv")
print("CCTV-style set:", cctv["counts"] if cctv else "not attached")
"""

TRAIN_MD = """## 2. Train both sizes
Each model trains for its time budget (Ultralytics fits the epoch count to it). Mosaic is switched off
for the last 10 epochs; colour jitter, flips and scaling stay on. A model already trained (`done.json`)
is skipped; an interrupted one resumes from `last.pt`; on GPU out-of-memory the batch is halved."""

TRAIN = """trained = kp.train_and_validate(cfg)
for name, val in trained["vals"].items():
    nh = val["per_class"].get("no_helmet", {})
    print(f"{name}: score {trained['scores'][name]}  no_helmet mAP50-95 {nh.get('mAP50-95')}  "
          f"all mAP50-95 {val['all']['mAP50-95']}  trained {trained['timing'][name]} min this session")
"""

SELECT_MD = """## 3. Pick the model and the thresholds (validation split only)
Score = 0.5 × no_helmet mAP50-95 + 0.25 × no_helmet recall at precision ≥ 0.80 + 0.25 × all-class mAP50-95.
The bigger model must win by more than 0.01, because the app runs on a CPU.
Thresholds: `no_helmet` gets the highest confidence that keeps validation recall ≥ 0.90 (a missed bare
head is the costly error); `person` and `helmet` get their best-F1 confidence."""

SELECT = """sel = kp.select(cfg, trained)
for cls, t in sel["thresholds"].items():
    print(f"  {cls:10s} conf {t['conf']:.3f}  val precision {t['precision']}  val recall {t['recall']}  ({t['rule']})")
"""

EVAL_MD = """## 4. Evaluate on the test split, the hard-case set and the CCTV-style test images
Ultralytics metrics (P, R, mAP50, mAP50-95 per class) plus, at the chosen thresholds: confusion matrix,
worker-level results (each labelled head = one worker) and the image verdict, overall and per hard-case tag."""

EVAL = """results = kp.evaluate(cfg, sel)
cm = results["test"]["at_thresholds"]["all"]["confusion_matrix"]
print("test confusion matrix (rows = true, columns = predicted):", cm["labels"])
for label, row in zip(cm["labels"], cm["rows_true_cols_pred"]):
    print(f"  {label:10s}", row)
if results["cctv"]:
    print("CCTV-style test, workers:", results["cctv"]["at_thresholds"]["workers"])
"""

EXPORT_MD = """## 5. Export (and upload to Hugging Face if `HF_TOKEN` is set)"""

EXPORT = """metrics = kp.build_metrics(cfg, data_report, trained, sel, results, (time.time() - T0) / 60)
out = kp.save_and_upload(cfg, sel, metrics, results["predictions"],
                         hf_token=None if SMOKE else HF_TOKEN, hf_repo=HF_MODEL_REPO or None)
print(kp.summary_table(metrics))
print("\\nfiles:", sorted(p.name for p in out.iterdir()))
"""

PLOTS = """# training curves and the test confusion matrix
try:
    from IPython.display import Image, display
    for png in [out / "results.png", cfg.runs_dir / "eval" / "test" / "confusion_matrix.png"]:
        if png.exists():
            display(Image(filename=str(png), width=900))
except ImportError:
    pass
"""

END = """## Done
Download `export/metrics.json` (and `class_thresholds.json`) from the **Output** tab and send them back.
The next phase builds the worker logic and the app around this model."""


def cell(kind: str, src: str) -> dict:
    lines = src.strip("\n").splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build() -> dict:
    cells = [cell("markdown", INTRO), cell("code", SETTINGS), cell("code", SETUP), cell("code", CONFIG),
             cell("markdown", DATA_MD), cell("code", DATA), cell("markdown", TRAIN_MD), cell("code", TRAIN),
             cell("markdown", SELECT_MD), cell("code", SELECT), cell("markdown", EVAL_MD), cell("code", EVAL),
             cell("markdown", EXPORT_MD), cell("code", EXPORT), cell("code", PLOTS), cell("markdown", END)]
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }, "nbformat": 4, "nbformat_minor": 5}


def code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


if __name__ == "__main__":
    path = Path(__file__).with_name("train_kaggle.ipynb")
    nb = build()
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", path)
