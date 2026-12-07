"""Training / evaluation / export pipeline behind training/train_kaggle.ipynb.

The notebook keeps the steps visible; the code lives here so it can be smoke-tested on a CPU:

    python training/kaggle_pipeline.py --smoke      # tiny data, 320 px, 1 epoch per candidate

Steps: prepare data -> train each candidate (auto-resume, OOM batch halving) -> validate and pick
the model with a no_helmet-weighted score -> choose per-class thresholds on val -> evaluate on
test + hard-case set (per tag) -> export best.pt / best.onnx / class_thresholds.json / metrics.json
-> optionally upload to the Hugging Face Hub.

Optional extra data: the CCTV-style set built by scripts/prepare_cctv.py (helmetwatch_cctv.zip, attached
to the notebook as a private Kaggle dataset). Its augmented train part is added to the training split;
its test part is evaluated on its own ("cctv" in metrics.json), so the Hard Hat Workers numbers stay
comparable between runs with and without it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch import evaluation as ev  # noqa: E402
from helmetwatch.data_prep import IMG_EXTS, read_yolo_labels  # noqa: E402


# --------------------------------------------------------------------------- configuration

@dataclass
class Candidate:
    name: str            # run folder name
    weights: str         # COCO-pretrained starting weights (downloaded by Ultralytics)
    batch: int           # starting batch size (halved on out-of-memory)
    hours: float | None  # training time budget; Ultralytics fits the epoch count to it
    epochs: int = 100    # upper bound; with `hours` set, the epoch count is re-estimated after epoch 1


@dataclass
class Config:
    data_dir: Path = ROOT / "data" / "yolo"
    hardcase_dir: Path = ROOT / "data" / "hardcase"
    runs_dir: Path = Path("runs")
    export_dir: Path = Path("export")
    resume_roots: list[Path] = field(default_factory=lambda: [Path("/kaggle/input")])
    cctv_roots: list[Path] = field(default_factory=lambda: [Path("/kaggle/input")])  # where to look for the CCTV set
    cctv_dir: Path | None = None  # CCTV test set goes here (default: next to data_dir)
    candidates: list[Candidate] = field(default_factory=lambda: [
        Candidate("yolo26s", "yolo26s.pt", batch=16, hours=4.5),
        Candidate("yolo26m", "yolo26m.pt", batch=8, hours=5.0),
    ])
    imgsz: int = 1280            # source images are ~500 px wide: upscaling helps the tiny heads
    device: str | None = None    # None = auto (GPU 0 on Kaggle)
    workers: int = 4             # Kaggle gives 4 CPU cores
    patience: int = 30
    close_mosaic: int = 10       # last N epochs without mosaic, so the model sees whole, natural images
    seed: int = 0
    # model selection: the bigger model must beat the smaller one by this much to be chosen,
    # because the app runs on a CPU (target < 1.5 s per 1280 px image)
    bigger_model_margin: float = 0.01
    precision_floor: float = 0.80  # "no_helmet recall at precision >= 0.80" in the selection score
    recall_target: float = 0.90    # no_helmet threshold: highest confidence keeping val recall >= this
    eval_conf: float = 0.01        # predictions are made at this confidence, thresholds applied after
    smoke: bool = False


# --------------------------------------------------------------------------- helpers

def sh(*cmd: str) -> None:
    """Run a command, streaming its output; raise if it fails."""
    print("$", " ".join(cmd), flush=True)
    subprocess.run(list(cmd), check=True, cwd=ROOT)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or "CUBLAS_STATUS_ALLOC_FAILED" in str(e)


def free_gpu() -> None:
    """Release cached GPU memory (a finished trainer can leave several GB behind)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def with_batch_fallback(fn, batch: int, what: str):
    """Call fn(batch); on a CUDA out-of-memory error free memory and retry with half the batch (down to 1)."""
    while True:
        try:
            return fn(batch)
        except Exception as e:  # torch.OutOfMemoryError is a RuntimeError subclass; some paths wrap it
            if not is_oom(e) or batch <= 1:
                raise
            batch //= 2
            print(f"[{what}] out of GPU memory - retrying with batch {batch}", flush=True)
            free_gpu()


def environment() -> dict:
    import torch
    import ultralytics
    env = {"python": platform.python_version(), "ultralytics": ultralytics.__version__, "torch": torch.__version__}
    env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return env


# --------------------------------------------------------------------------- 1. data

def prepare_data(cfg: Config, limit: int | None = None, pseudo_model: str = "yolo26m.pt") -> dict:
    """Download -> convert/check/dedupe/split -> person pseudo-labels -> hard-case set."""
    py = sys.executable
    sh(py, "scripts/download_data.py")
    cmd = [py, "scripts/prepare_data.py", "--out", str(cfg.data_dir)]
    if limit:
        cmd += ["--limit", str(limit)]
    sh(*cmd)
    cmd = [py, "scripts/pseudo_label_persons.py", "--data", str(cfg.data_dir), "--model", pseudo_model,
           "--batch", "32" if not cfg.smoke else "8"]
    if cfg.device is not None:
        cmd += ["--device", str(cfg.device)]
    sh(*cmd)
    committed = ROOT / "data" / "hardcase" / "hardcase.csv"
    cmd = [py, "scripts/build_hardcase.py", "--data", str(cfg.data_dir), "--out", str(cfg.hardcase_dir)]
    if cfg.smoke:  # the tiny smoke dataset lacks the committed files: select from what is there
        cmd += ["--per-tag", "3"]
    else:          # exactly the committed, hand-checked selection
        cmd += ["--from-csv", str(committed)]
        cfg.hardcase_dir.mkdir(parents=True, exist_ok=True)
        if cfg.hardcase_dir.resolve() != committed.parent.resolve():
            shutil.copy2(committed, cfg.hardcase_dir / "hardcase.csv")
    sh(*cmd)
    report = json.loads((cfg.data_dir / "report.json").read_text())
    report["pseudo_persons"] = json.loads((cfg.data_dir / "pseudo_persons.json").read_text())
    report["cctv"] = add_cctv(cfg)  # after pseudo-labelling: the CCTV set has its own person boxes
    return report


CCTV_ZIP = "helmetwatch_cctv*.zip"


def find_cctv(roots: list[Path]) -> Path | None:
    """Folder of the CCTV set (summary.json + train/ + test/), extracting a zip if only that is found."""
    for root in roots:
        if not root.exists():
            continue
        for summary in sorted(root.rglob("summary.json")):
            d = summary.parent
            if (d / "train" / "images").is_dir() and (d / "test" / "images").is_dir():
                return d
        for z in sorted(root.rglob(CCTV_ZIP)):
            import zipfile
            out = Path("/tmp/helmetwatch_cctv") if root.parts[:3] == ("/", "kaggle", "input") else z.with_suffix("")
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
            return out
    return None


def cctv_test_dir(cfg: Config) -> Path:
    return cfg.cctv_dir or cfg.data_dir.parent / "cctv_test"


def add_cctv(cfg: Config) -> dict | None:
    """Add the CCTV train images to the training split; set up the CCTV test set for evaluation."""
    src = find_cctv(cfg.cctv_roots)
    if src is None:
        print("CCTV set not attached - training on Hard Hat Workers only")
        return None
    summary = json.loads((src / "summary.json").read_text())
    for sub in ("images", "labels"):
        dst = cfg.data_dir / "train" / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted((src / "train" / sub).iterdir()):
            name = f.name if f.name.startswith("cctv_") else "cctv_" + f.name
            shutil.copy2(f, dst / name)
    test = cctv_test_dir(cfg)
    if test.exists():
        shutil.rmtree(test)
    shutil.copytree(src / "test", test)
    (test / "data.yaml").write_text(f"path: {test.resolve()}\ntrain: images\nval: images\n"
                                    f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(ev.CLASSES)))
    print(f"CCTV set from {src}: +{summary['counts']['train']['images']} training images, "
          f"{summary['counts']['test']['images']} test images kept apart")
    return {"source": str(src), **summary}


# --------------------------------------------------------------------------- 2. training

def find_previous_run(cfg: Config, name: str) -> Path | None:
    """A run folder from an earlier Kaggle session, attached as notebook input (Add Input ->
    Your Work -> this notebook's previous version). Any `<...>/runs/<name>/weights/last.pt` counts."""
    for root in cfg.resume_roots:
        if root.exists():
            for last in sorted(root.glob(f"**/{cfg.runs_dir.name}/{name}/weights/last.pt")):
                return last.parents[1]
    return None


def train_candidate(cfg: Config, cand: Candidate) -> Path:
    """Train one model size. Finished runs are skipped; an interrupted run resumes from last.pt;
    a CUDA out-of-memory error resumes (or restarts) with half the batch."""
    from ultralytics import YOLO

    run_dir = cfg.runs_dir / cand.name
    done, last, best = run_dir / "done.json", run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt"
    if not last.exists():
        prev = find_previous_run(cfg, cand.name)
        if prev is not None:
            print(f"[{cand.name}] copying earlier run from {prev}")
            shutil.copytree(prev, run_dir, dirs_exist_ok=True)
    if done.exists() and best.exists():
        print(f"[{cand.name}] already trained - skipped ({done})")
        return best

    batch, t0 = cand.batch, time.time()
    while True:
        try:
            if last.exists():
                print(f"[{cand.name}] resuming from {last} with batch {batch}")
                # time=0: finish the epoch count that time mode saved in the checkpoint,
                # instead of starting a new time budget
                try:
                    YOLO(str(last)).train(resume=True, data=str(cfg.data_dir / "data.yaml"), batch=batch,
                                          time=0, workers=cfg.workers)
                except AssertionError as e:  # the run had already finished before done.json was written
                    if "nothing to resume" not in str(e):
                        raise
                    print(f"[{cand.name}] {e}")
            else:
                YOLO(cand.weights).train(
                    data=str(cfg.data_dir / "data.yaml"), imgsz=cfg.imgsz, epochs=cand.epochs,
                    time=cand.hours, batch=batch, device=cfg.device, workers=cfg.workers,
                    project=str(cfg.runs_dir.resolve()), name=cand.name, exist_ok=True,
                    patience=cfg.patience, close_mosaic=cfg.close_mosaic, seed=cfg.seed,
                    # augmentation: mosaic (off for the last epochs), colour jitter, flips, scale
                    mosaic=1.0, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, fliplr=0.5, scale=0.5, translate=0.1,
                    cache=False, plots=True, amp=True,
                )
            break
        except (RuntimeError, MemoryError) as e:
            if not is_oom(e) or batch <= 1:
                raise
            batch //= 2
            print(f"[{cand.name}] out of memory - retrying with batch {batch}")
            import torch
            torch.cuda.empty_cache()
    write_json(done, {"name": cand.name, "weights": cand.weights, "final_batch": batch,
                      "seconds_this_session": round(time.time() - t0, 1)})
    return best


# --------------------------------------------------------------------------- 3. validation / selection

def validate(cfg: Config, weights: Path, data_yaml: Path, split: str, name: str) -> dict:
    """Ultralytics validation: per-class P/R/mAP50/mAP50-95 + the confidence curves."""
    from ultralytics import YOLO

    free_gpu()
    model = YOLO(str(weights))
    m = with_batch_fallback(
        lambda b: model.val(data=str(data_yaml), split=split, imgsz=cfg.imgsz, batch=b, conf=0.001, device=cfg.device,
                            plots=True, project=str((cfg.runs_dir / "eval").resolve()), name=name, exist_ok=True,
                            verbose=False),
        8 if not cfg.smoke else 4, f"val {name}")
    box, names = m.box, ev.CLASSES
    per_class = {}
    for i, c in enumerate(np.asarray(box.ap_class_index).astype(int)):
        p, r, ap50, ap = box.class_result(i)
        per_class[names[c]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                               "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4)}
    nh = ev.NO_HELMET
    nh_row = list(np.asarray(box.ap_class_index).astype(int)).index(nh) if nh in box.ap_class_index else None
    rec_at_p = (ev.recall_at_precision(box.p_curve[nh_row], box.r_curve[nh_row], cfg.precision_floor)
                if nh_row is not None else 0.0)
    return {
        "split": split,
        "all": {"precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
                "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4)},
        "per_class": per_class,
        f"no_helmet_recall_at_precision_{cfg.precision_floor:.2f}": round(rec_at_p, 4),
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "save_dir": str(m.save_dir),
        "_curves": {"px": box.px, "p": box.p_curve, "r": box.r_curve, "f1": box.f1_curve,
                    "class_index": box.ap_class_index},
    }


def candidate_score(cfg: Config, val: dict) -> float:
    nh = val["per_class"].get("no_helmet", {}).get("mAP50-95", 0.0)
    return ev.selection_score(nh, val[f"no_helmet_recall_at_precision_{cfg.precision_floor:.2f}"], val["all"]["mAP50-95"])


def pick_model(cfg: Config, scores: dict[str, float]) -> str:
    """Highest score wins, but a later (bigger) candidate must beat every earlier one by the margin."""
    names = [c.name for c in cfg.candidates if c.name in scores]
    chosen = names[0]
    for n in names[1:]:
        if scores[n] > scores[chosen] + cfg.bigger_model_margin:
            chosen = n
    return chosen


def thresholds_from_val(cfg: Config, val: dict) -> dict:
    c = val["_curves"]
    return ev.choose_thresholds(c["px"], c["p"], c["r"], c["f1"], c["class_index"], recall_target=cfg.recall_target)


# --------------------------------------------------------------------------- 4. evaluation at the thresholds

def list_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def predict(cfg: Config, weights: Path, images: list[Path]) -> dict[str, ev.Detections]:
    """Raw predictions (confidence >= eval_conf) for each image, in pixels."""
    from ultralytics import YOLO

    free_gpu()
    model, out = YOLO(str(weights)), {}

    def run(batch: int) -> None:  # resumable: images already predicted are skipped after a retry
        # Ultralytics treats a list of paths as ONE batch whatever `batch` says (the first Kaggle run tried to put
        # all 1,056 test images on the GPU at once: 19 GiB), so hand it exactly `batch` paths per call
        todo = [str(p) for p in images if p.name not in out]
        for i in range(0, len(todo), batch):
            for r in model.predict(todo[i:i + batch], imgsz=cfg.imgsz, conf=cfg.eval_conf, device=cfg.device,
                                   stream=True, verbose=False, batch=batch):
                b = r.boxes
                out[Path(r.path).name] = ev.Detections(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(),
                                                       b.conf.cpu().numpy())

    with_batch_fallback(run, 8, "predict")
    return out


def ground_truth(image: Path, label_dir: Path) -> ev.Detections:
    from PIL import Image
    with Image.open(image) as im:
        w, h = im.size
    return ev.Detections.from_yolo_rows(read_yolo_labels(label_dir / f"{image.stem}.txt"), w, h)


def evaluate_at_thresholds(images: list[Path], label_dir: Path, preds: dict[str, ev.Detections],
                           thresholds: dict[str, dict], tags: dict[str, set[str]] | None = None) -> dict:
    """Confusion matrix, per-class P/R, worker-level and image-verdict results, overall and per tag."""
    thr = {ev.CLASSES.index(k): v["conf"] for k, v in thresholds.items()}
    accs: dict[str, ev.EvalAccumulator] = {"all": ev.EvalAccumulator()}
    for img in images:
        gt = ground_truth(img, label_dir)
        pred = ev.resolve_heads(ev.apply_thresholds(preds[img.name], thr), thr)
        keys = ["all", *sorted((tags or {}).get(img.name, ()))]
        for k in keys:
            accs.setdefault(k, ev.EvalAccumulator()).add(gt, pred)
    return {k: a.result() for k, a in accs.items()}


def read_hardcase_tags(hardcase_dir: Path) -> dict[str, set[str]]:
    rows = csv.DictReader(open(hardcase_dir / "hardcase.csv", encoding="utf-8"))
    present = {p.name for p in list_images(hardcase_dir / "images")}
    return {r["file"]: set(filter(None, r["tags"].split(";"))) for r in rows if r["file"] in present}


def dump_predictions(path: Path, preds: dict[str, ev.Detections], min_conf: float = 0.05) -> None:
    """Compact predictions file (pixels, conf >= min_conf) so thresholds can be studied without a GPU."""
    out = {}
    for name, d in preds.items():
        k = d.conf >= min_conf
        out[name] = [[int(c), round(float(s), 4), *[round(float(x), 1) for x in b]]
                     for c, s, b in zip(d.cls[k], d.conf[k], d.boxes[k])]
    write_json(path, {"format": "cls, conf, x1, y1, x2, y2 (pixels)", "min_conf": min_conf, "images": out})


# --------------------------------------------------------------------------- 5. export / upload

MODEL_CARD = """---
license: agpl-3.0
library_name: ultralytics
tags: [object-detection, yolo, ppe, safety, helmet]
---
# HelmetWatch detector

YOLO model fine-tuned to find `person`, `helmet` (a worn safety helmet) and `no_helmet` (a bare head)
boxes. It is the detector of the HelmetWatch project; the per-worker HELMET / NO HELMET / UNKNOWN
decision is made by rules on top of these boxes.

* Base model: `{weights}` (COCO), image size {imgsz}
* Data: Hard Hat Workers (public domain), person boxes partly pseudo-labelled; see the project's `data/README.md`
* Per-class confidence thresholds (chosen on validation, recall-first for `no_helmet`): `class_thresholds.json`
* Metrics on the held-out test split and the tagged hard-case set: `metrics.json`

Test split (at the chosen thresholds): no_helmet precision {nh_p}, recall {nh_r};
worker-level accuracy {wacc}; mAP50-95 (all classes) {map}.

Limitations: the training photos rarely show caps, hoods or helmets carried in the hand, so those
cases are handled by rules and are not measured here. Use as a decision aid, not as a sole safety control.
"""


def export(cfg: Config, best: Path, chosen: Candidate, thresholds: dict, metrics: dict) -> Path:
    from ultralytics import YOLO

    out = cfg.export_dir
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out / "best.pt")
    onnx = YOLO(str(best)).export(format="onnx", imgsz=cfg.imgsz, dynamic=False, simplify=True)
    shutil.copy2(onnx, out / "best.onnx")
    write_json(out / "class_thresholds.json", {
        "imgsz": cfg.imgsz, "classes": ev.CLASSES,
        "thresholds": {k: v["conf"] for k, v in thresholds.items()},
        "how_chosen": {k: v["rule"] for k, v in thresholds.items()},
        "val_precision_recall_at_threshold": {k: {"precision": v["precision"], "recall": v["recall"]}
                                              for k, v in thresholds.items()},
    })
    write_json(out / "metrics.json", metrics)
    run_dir = best.parents[1]
    for f in ("results.csv", "results.png", "args.yaml"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, out / f)
    test = metrics["test"]
    (out / "README.md").write_text(MODEL_CARD.format(
        weights=chosen.weights, imgsz=cfg.imgsz,
        nh_p=test["at_thresholds"]["all"]["per_class"]["no_helmet"]["precision"],
        nh_r=test["at_thresholds"]["all"]["per_class"]["no_helmet"]["recall"],
        wacc=test["at_thresholds"]["all"]["workers"]["worker_accuracy"],
        map=test["ultralytics"]["all"]["mAP50-95"]), encoding="utf-8")
    return out


def upload_to_hub(export_dir: Path, token: str, repo_id: str | None = None) -> str:
    """Upload the export folder to a Hugging Face model repo (created if needed).
    Without repo_id it uses <your-hf-username>/helmetwatch."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo_id = repo_id or f"{api.whoami()['name']}/helmetwatch"
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(export_dir), repo_id=repo_id, repo_type="model",
                      commit_message="Upload HelmetWatch detector, thresholds and metrics",
                      allow_patterns=["*.pt", "*.onnx", "*.json", "*.md", "*.csv", "*.png", "*.yaml"],
                      ignore_patterns=["*_predictions.json"])
    return repo_id


# --------------------------------------------------------------------------- whole run

def train_and_validate(cfg: Config) -> dict:
    """Train every candidate, validate each on the val split and score it."""
    vals, scores, timing = {}, {}, {}
    for cand in cfg.candidates:
        t = time.time()
        best = train_candidate(cfg, cand)
        free_gpu()
        timing[cand.name] = round((time.time() - t) / 60, 1)
        vals[cand.name] = validate(cfg, best, cfg.data_dir / "data.yaml", "val", f"{cand.name}_val")
        scores[cand.name] = round(candidate_score(cfg, vals[cand.name]), 4)
        print(f"[{cand.name}] validation score {scores[cand.name]}")
    return {"vals": vals, "scores": scores, "timing": timing}


def select(cfg: Config, trained: dict) -> dict:
    """Pick the model size, then choose its per-class thresholds on the val curves."""
    name = pick_model(cfg, trained["scores"])
    sel = {"name": name, "candidate": next(c for c in cfg.candidates if c.name == name),
           "best": cfg.runs_dir / name / "weights" / "best.pt",
           "thresholds": thresholds_from_val(cfg, trained["vals"][name])}
    print("chosen:", name, "thresholds:", {k: v["conf"] for k, v in sel["thresholds"].items()})
    return sel


def evaluate(cfg: Config, sel: dict) -> dict:
    """Test split and hard-case set: Ultralytics metrics + results at the chosen thresholds."""
    best, thresholds = sel["best"], sel["thresholds"]
    test_images = list_images(cfg.data_dir / "test" / "images")
    preds = predict(cfg, best, test_images)
    test = {"ultralytics": strip_curves(validate(cfg, best, cfg.data_dir / "data.yaml", "test", "test")),
            "at_thresholds": evaluate_at_thresholds(test_images, cfg.data_dir / "test" / "labels", preds, thresholds)}

    hc_dir = cfg.hardcase_dir
    hc_images = list_images(hc_dir / "images")
    if not hc_images:
        raise SystemExit(f"no hard-case images in {hc_dir} - did build_hardcase.py run?")
    tags = read_hardcase_tags(hc_dir)
    hc_preds = {k: v for k, v in preds.items() if k in tags}  # hard cases are test images
    hard = {"images": len(hc_images),
            "ultralytics": {"all": strip_curves(validate(cfg, best, hc_dir / "data.yaml", "val", "hardcase"))},
            "at_thresholds": evaluate_at_thresholds(hc_images, hc_dir / "labels", hc_preds, thresholds, tags)}
    for y in sorted(hc_dir.glob("data_*.yaml")):
        tag = y.stem.removeprefix("data_")
        hard["ultralytics"][tag] = strip_curves(validate(cfg, best, y, "val", f"hardcase_{tag}"))
    return {"test": test, "hardcase": hard, "cctv": evaluate_cctv(cfg, sel), "predictions": preds}


def evaluate_cctv(cfg: Config, sel: dict) -> dict | None:
    """CCTV-style test images (AI-generated factory scenes, labelled by hand), if the set was attached."""
    d = cctv_test_dir(cfg)
    if not (d / "data.yaml").exists():
        return None
    images = list_images(d / "images")
    preds = predict(cfg, sel["best"], images)
    return {"images": len(images),
            "ultralytics": strip_curves(validate(cfg, sel["best"], d / "data.yaml", "val", "cctv")),
            "at_thresholds": evaluate_at_thresholds(images, d / "labels", preds, sel["thresholds"])["all"]}


def build_metrics(cfg: Config, data_report: dict, trained: dict, sel: dict, results: dict, minutes: float) -> dict:
    return {
        "chosen_model": sel["name"],
        "selection": {"rule": "0.5 * no_helmet mAP50-95 + 0.25 * no_helmet recall at precision >= "
                              f"{cfg.precision_floor:.2f} + 0.25 * all-class mAP50-95 (validation); a bigger model "
                              f"must win by > {cfg.bigger_model_margin}",
                      "scores": trained["scores"]},
        "candidates": {k: {**strip_curves(v), "train_minutes_this_session": trained["timing"][k]}
                       for k, v in trained["vals"].items()},
        "thresholds": sel["thresholds"],
        "test": results["test"],
        "hardcase": results["hardcase"],
        "cctv": results.get("cctv"),
        "data": {k: data_report.get(k) for k in ("validation", "per_source", "cross_split_duplicates", "pseudo_persons",
                                                  "cctv")},
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items() if k != "resume_roots"},
        "environment": environment(),
        "total_minutes": round(minutes, 1),
    }


def save_and_upload(cfg: Config, sel: dict, metrics: dict, preds: dict, hf_token: str | None = None,
                    hf_repo: str | None = None) -> Path:
    out = export(cfg, sel["best"], sel["candidate"], sel["thresholds"], metrics)
    dump_predictions(out / "test_predictions.json", preds)
    if hf_token:
        metrics["hf_repo"] = upload_to_hub(out, hf_token, hf_repo)
        write_json(out / "metrics.json", metrics)
        print("uploaded to https://huggingface.co/" + metrics["hf_repo"])
    else:
        print("HF_TOKEN not set - skipped the Hugging Face upload; download the export folder instead")
    return out


def run_all(cfg: Config, data_limit: int | None = None, pseudo_model: str = "yolo26m.pt",
            hf_token: str | None = None, hf_repo: str | None = None) -> dict:
    """The whole pipeline (the notebook runs the same steps cell by cell)."""
    t0 = time.time()
    data_report = prepare_data(cfg, data_limit, pseudo_model)
    trained = train_and_validate(cfg)
    sel = select(cfg, trained)
    results = evaluate(cfg, sel)
    metrics = build_metrics(cfg, data_report, trained, sel, results, (time.time() - t0) / 60)
    save_and_upload(cfg, sel, metrics, results["predictions"], hf_token, hf_repo)
    return metrics


def strip_curves(v: dict) -> dict:
    return {k: x for k, x in v.items() if not k.startswith("_")}


def summary_table(metrics: dict) -> str:
    """A short plain-text summary for the end of the notebook."""
    t = metrics["test"]["at_thresholds"]["all"]
    lines = [f"chosen model: {metrics['chosen_model']}   scores: {metrics['selection']['scores']}",
             "thresholds: " + ", ".join(f"{k}={v['conf']}" for k, v in metrics["thresholds"].items()),
             "", "TEST (Ultralytics, conf 0.001):"]
    for c, r in metrics["test"]["ultralytics"]["per_class"].items():
        lines.append(f"  {c:10s} P {r['precision']:.3f}  R {r['recall']:.3f}  mAP50 {r['mAP50']:.3f}  mAP50-95 {r['mAP50-95']:.3f}")
    lines += ["", "TEST at the chosen thresholds:"]
    for c, r in t["per_class"].items():
        lines.append(f"  {c:10s} P {r['precision']:.3f}  R {r['recall']:.3f}  (tp {r['tp']}, fp {r['fp']}, fn {r['fn']})")
    w = t["workers"]
    lines += [f"  workers {w['workers']}: accuracy {w['worker_accuracy']}, bare-head recall {w['no_helmet_worker_recall']}, "
              f"false NO-HELMET alarms {w['false_no_helmet_alarms']}",
              f"  image verdict accuracy {t['image_verdict']['accuracy']}, UNSAFE recall {t['image_verdict']['unsafe_recall']}",
              "", "HARD CASES (at thresholds): tag  images  worker-acc  bare-head-recall"]
    for tag, r in metrics["hardcase"]["at_thresholds"].items():
        lines.append(f"  {tag:20s} {r['images']:4d}  {r['workers']['worker_accuracy']}  {r['workers']['no_helmet_worker_recall']}")
    c = metrics.get("cctv")
    if c:
        w = c["at_thresholds"]["workers"]
        lines += ["", f"CCTV-STYLE TEST ({c['images']} images, at thresholds): workers {w['workers']}, accuracy "
                      f"{w['worker_accuracy']}, bare-head recall {w['no_helmet_worker_recall']}, "
                      f"false NO-HELMET alarms {w['false_no_helmet_alarms']}"]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU trial: 150 images per source, 320 px, 1 epoch")
    ap.add_argument("--work", default=None, help="folder for data/runs/export in smoke mode")
    args = ap.parse_args()
    if not args.smoke:
        raise SystemExit("Full runs are started from training/train_kaggle.ipynb (GPU). Use --smoke here.")
    work = Path(args.work or ROOT / "outputs" / "smoke").resolve()
    cfg = Config(data_dir=work / "yolo", hardcase_dir=work / "hardcase", runs_dir=work / "runs",
                 export_dir=work / "export", resume_roots=[], cctv_roots=[ROOT / "data" / "cctv" / "dataset"], imgsz=320, device="cpu", workers=2, smoke=True,
                 candidates=[Candidate("yolo26n", "yolo26n.pt", batch=8, hours=None, epochs=1),
                             Candidate("yolo26s", "yolo26s.pt", batch=8, hours=None, epochs=1)])
    metrics = run_all(cfg, data_limit=150, pseudo_model="yolo26n.pt")
    print(summary_table(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
