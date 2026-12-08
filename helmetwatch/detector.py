"""Model loading and inference.

Weights come from, in order: an explicit path, ``LOCAL_MODEL_PATH``, or the Hugging Face Hub repo in
``HF_MODEL_REPO`` (file ``HF_MODEL_FILE``, default best.onnx). Next to the weights the training notebook
puts ``class_thresholds.json``; when it is there, its validation-chosen thresholds are used.
"""

from __future__ import annotations

import time
from ast import literal_eval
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


class HostedOnnx:
    """CPU inference for the static, raw-output YOLO export used by the public demo."""

    def __init__(self, weights: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        model_input, = self.session.get_inputs()
        self.input_name = model_input.name
        batch, channels, self.height, self.width = model_input.shape
        model_output, = self.session.get_outputs()
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = literal_eval(metadata["names"])
        self.names = names if isinstance(names, dict) else dict(enumerate(names))
        if (batch != 1 or channels != 3 or model_input.type != "tensor(float)"
                or not isinstance(self.height, int) or not isinstance(self.width, int)
                or len(model_output.shape) != 3 or model_output.shape[1] != 4 + len(self.names)
                or metadata.get("end2end", "False") != "False"):
            raise ValueError("The public demo requires a static YOLO ONNX export with raw detection output.")

    def predict(self, image: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import cv2

        height, width = image.shape[:2]
        gain = min(self.height / height, self.width / width)
        scaled_w, scaled_h = round(width * gain), round(height * gain)
        scaled = cv2.resize(image, (scaled_w, scaled_h)) if (scaled_w, scaled_h) != (width, height) else image
        left = (self.width - scaled_w) // 2
        top = (self.height - scaled_h) // 2
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top:top + scaled_h, left:left + scaled_w] = scaled
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255.0
        output, = self.session.run(None, {self.input_name: tensor})
        rows = output[0].T
        scores = rows[:, 4:].max(axis=1)
        keep = scores > conf
        scores = scores[keep]
        rows = rows[keep]
        classes = rows[:, 4:].argmax(axis=1)
        boxes = rows[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        indexes = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(), conf, 0.5)
        indexes = np.asarray(indexes, dtype=int).reshape(-1)[:300]
        boxes = boxes[indexes]
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2] = ((boxes[:, 0::2] - left) / gain).clip(0, width)
        boxes[:, 1::2] = ((boxes[:, 1::2] - top) / gain).clip(0, height)
        return boxes, classes[indexes], scores[indexes]


class Detector:
    """One YOLO model (PyTorch .pt or ONNX) whose classes include person / helmet / no_helmet."""

    def __init__(self, weights: str | Path | None = None, thresholds: Thresholds | None = None,
                 device: str | None = None, config: str | Path | None = None, warmup: bool = True,
                 hosted: bool = False):
        rt = Runtime.from_env()
        self.weights, ct_json = resolve_weights(weights, rt)

        self.thresholds = thresholds or load_thresholds(config, ct_json)
        self.device = device or rt.device
        self.hosted_onnx = hosted and self.device == "cpu" and self.weights.suffix.lower() == ".onnx"
        if self.hosted_onnx:
            self.model = HostedOnnx(self.weights)
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights), task="detect")
        model_names = self.model.names
        names = model_names if isinstance(model_names, dict) else dict(enumerate(model_names))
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
        conf = conf or t.model.conf_floor
        if self.hosted_onnx:
            boxes, cls, scores = self.model.predict(image, conf)
        else:
            bgr = np.ascontiguousarray(image[..., ::-1])  # Ultralytics reads numpy arrays as BGR
            r = self.model.predict(bgr, imgsz=imgsz or t.model.imgsz, conf=conf, device=self.device, verbose=False)[0]
            b = r.boxes
            boxes, cls, scores = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
        keep = np.isin(cls, list(self.class_map))
        mapped = np.array([self.class_map[c] for c in cls[keep]], dtype=int)
        return Detections(boxes[keep], mapped, scores[keep])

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
