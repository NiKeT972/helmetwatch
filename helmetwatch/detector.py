"""Model loading and inference.

Weights come from, in order: an explicit path, ``LOCAL_MODEL_PATH``, or the Hugging Face Hub repo in
``HF_MODEL_REPO`` (file ``HF_MODEL_FILE``, default best.onnx). Next to the weights the training notebook
puts ``class_thresholds.json``; when it is there, its validation-chosen thresholds are used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from helmetwatch.config import Runtime, Thresholds, load_thresholds
from helmetwatch.core import Analysis, analyse
from helmetwatch.evaluation import CLASSES, Detections


class ModelNotConfigured(RuntimeError):
    pass


def resolve_weights(weights: str | Path | None = None, rt: Runtime | None = None) -> tuple[Path, Path | None]:
    """(weights file, class_thresholds.json or None)."""
    rt = rt or Runtime.from_env()
    path = weights or rt.local_model_path
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"model file not found: {p}")
        ct = p.with_name("class_thresholds.json")
        return p, ct if ct.exists() else None
    if not rt.hf_model_repo:
        raise ModelNotConfigured(
            "No model configured. Set HF_MODEL_REPO (Hugging Face repo with the trained weights) or "
            "LOCAL_MODEL_PATH in .env, or pass --weights path/to/best.pt.")
    from huggingface_hub import hf_hub_download
    token = rt.hf_token or None
    p = Path(hf_hub_download(rt.hf_model_repo, rt.hf_model_file, token=token))
    try:
        ct = Path(hf_hub_download(rt.hf_model_repo, "class_thresholds.json", token=token))
    except Exception:  # an older upload without thresholds: the YAML fallbacks are used
        ct = None
    return p, ct


@dataclass
class Timing:
    detect_ms: float = 0.0
    second_look_ms: float = 0.0
    total_ms: float = 0.0


class Detector:
    """One YOLO model (PyTorch .pt or ONNX) whose classes include person / helmet / no_helmet."""

    def __init__(self, weights: str | Path | None = None, thresholds: Thresholds | None = None,
                 device: str | None = None, config: str | Path | None = None, warmup: bool = True):
        from ultralytics import YOLO

        rt = Runtime.from_env()
        self.weights, ct_json = resolve_weights(weights, rt)
        self.thresholds = thresholds or load_thresholds(config, ct_json)
        self.device = device or rt.device
        self.model = YOLO(str(self.weights), task="detect")
        names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        # model class id -> our class id (person 0, helmet 1, no_helmet 2); other classes are ignored
        self.class_map = {int(k): CLASSES.index(v) for k, v in names.items() if v in CLASSES}
        if not self.class_map:
            raise ValueError(f"{self.weights.name} has none of the classes {CLASSES} (it has {sorted(names.values())})")
        self.missing = [c for c in CLASSES if c not in names.values()]
        if warmup:  # the first inference builds the graph and is several times slower: do it now, not on a user's image
            self.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    # ------------------------------------------------------------------ raw detection
    def detect(self, image: np.ndarray, imgsz: int | None = None, conf: float | None = None) -> Detections:
        """Raw detections for an RGB image (H, W, 3), in pixels, from ``conf_floor`` upwards."""
        t = self.thresholds
        bgr = np.ascontiguousarray(image[..., ::-1])  # Ultralytics reads numpy arrays as BGR (OpenCV order)
        r = self.model.predict(bgr, imgsz=imgsz or t.model.imgsz, conf=conf or t.model.conf_floor,
                               device=self.device, verbose=False)[0]
        b = r.boxes
        cls = b.cls.cpu().numpy().astype(int)
        keep = np.isin(cls, list(self.class_map))
        mapped = np.array([self.class_map[c] for c in cls[keep]], dtype=int)
        return Detections(b.xyxy.cpu().numpy()[keep], mapped, b.conf.cpu().numpy()[keep])

    def second_look_fn(self, image: np.ndarray):
        """Callback for core.analyse: re-run the model on an upscaled crop around a body's head zone."""
        H, W = image.shape[:2]
        sl, lk = self.thresholds.second_look, self.thresholds.linking

        def look(person_box, relaxed_thr) -> Detections:
            x1, y1, x2, y2 = person_box
            pw, ph = x2 - x1, y2 - y1
            cx1, cx2 = max(0, int(x1 - sl.crop_expand * pw)), min(W, int(x2 + sl.crop_expand * pw))
            cy1 = max(0, int(y1 - lk.zone_above * ph - 0.1 * ph))
            cy2 = min(H, int(y1 + lk.relaxed_zone_below * ph))
            if cx2 - cx1 < 4 or cy2 - cy1 < 4:
                return Detections(np.zeros((0, 4)), [])
            crop = np.ascontiguousarray(image[cy1:cy2, cx1:cx2])
            d = self.detect(crop, imgsz=sl.imgsz, conf=max(0.01, min(relaxed_thr.values())))
            d.boxes = d.boxes + np.array([cx1, cy1, cx1, cy1], dtype=float)
            return d

        return look

    # ------------------------------------------------------------------ full analysis
    def analyse(self, image: np.ndarray, second_look: bool = True) -> tuple[Analysis, Timing]:
        t0 = time.perf_counter()
        det = self.detect(image)
        t1 = time.perf_counter()
        result = analyse(det, self.thresholds, self.second_look_fn(image) if second_look else None)
        t2 = time.perf_counter()
        return result, Timing(round((t1 - t0) * 1000, 1), round((t2 - t1) * 1000, 1), round((t2 - t0) * 1000, 1))


def load_image(path: str | Path) -> np.ndarray:
    """RGB uint8 array; respects EXIF rotation (phone photos)."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
