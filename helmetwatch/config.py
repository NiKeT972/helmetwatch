"""Settings: decision thresholds from ``configs/thresholds.yaml`` plus runtime options from ``.env``.

Every field has a safe default, so the app also runs with no config file and no ``.env``.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "thresholds.yaml"


@dataclass
class ModelCfg:
    imgsz: int = 1280
    conf_floor: float = 0.05


@dataclass
class DedupeCfg:
    head_iou: float = 0.5
    head_containment: float = 0.8
    person_iou: float = 0.7
    person_containment: float = 0.9
    person_area_ratio: float = 0.5
    duplicate_unlinked_person: float = 0.8


@dataclass
class LinkCfg:
    zone_above: float = 0.15
    zone_below: float = 0.40
    max_top_gap_heads: float = 1.0
    head_width_min: float = 0.12
    head_width_max: float = 1.3
    bare_head_relaxed: bool = True
    relaxed_zone_below: float = 0.60


@dataclass
class SecondLookCfg:
    enabled: bool = True
    min_person_height: int = 40
    crop_expand: float = 0.5
    imgsz: int = 640
    conf_factor: float = 0.7


@dataclass
class TrackingCfg:
    second_look: bool = False
    keep_lost_seconds: float = 3.0
    match_iou: float = 0.2
    min_frames: int = 2
    max_gap_seconds: float = 1.0


@dataclass
class Thresholds:
    model: ModelCfg = field(default_factory=ModelCfg)
    class_thresholds: dict[str, float] = field(
        default_factory=lambda: {"person": 0.35, "helmet": 0.40, "no_helmet": 0.25})
    dedupe: DedupeCfg = field(default_factory=DedupeCfg)
    linking: LinkCfg = field(default_factory=LinkCfg)
    second_look: SecondLookCfg = field(default_factory=SecondLookCfg)
    tracking: TrackingCfg = field(default_factory=TrackingCfg)
    source: str = "defaults"  # where class_thresholds came from (for the UI / report)

    def to_dict(self) -> dict:
        return asdict(self)


def _fill(cls, data: dict | None):
    """Build dataclass ``cls`` from a dict, recursing into nested dataclasses; unknown keys are an error
    (a typo in the YAML should not be silently ignored)."""
    data = dict(data or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown setting(s) in {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        default = known[name].default_factory() if callable(known[name].default_factory) else known[name].default
        if is_dataclass(default):
            kwargs[name] = _fill(type(default), value)
        elif isinstance(default, dict):
            kwargs[name] = {**default, **{k: float(v) for k, v in (value or {}).items()}}
        else:
            kwargs[name] = type(default)(value) if default is not None else value
    return cls(**kwargs)


def load_thresholds(path: str | Path | None = None, class_thresholds_json: str | Path | None = None) -> Thresholds:
    """Read the YAML file (default: configs/thresholds.yaml); then, if given, take the per-class
    confidences from the model's class_thresholds.json (chosen on the validation split)."""
    path = Path(path or os.environ.get("HELMETWATCH_CONFIG") or DEFAULT_CONFIG)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    t = _fill(Thresholds, raw)
    t.source = str(path.name) if path.exists() else "defaults"
    if class_thresholds_json and Path(class_thresholds_json).exists():
        apply_class_thresholds(t, json.loads(Path(class_thresholds_json).read_text(encoding="utf-8")))
    return t


def apply_class_thresholds(t: Thresholds, data: dict) -> None:
    """Merge a class_thresholds.json (``{"thresholds": {"no_helmet": 0.2, ...}, "imgsz": 1280}``)."""
    for k, v in (data.get("thresholds") or {}).items():
        if k in t.class_thresholds:
            t.class_thresholds[k] = float(v)
    if data.get("imgsz"):
        t.model.imgsz = int(data["imgsz"])
    t.source = "class_thresholds.json (validation split)"


@dataclass
class Runtime:
    """Options from environment variables / .env (see .env.example)."""
    hf_model_repo: str = ""
    hf_model_file: str = "best.onnx"
    local_model_path: str = ""
    hf_token: str = ""
    device: str = "cpu"
    output_dir: Path = ROOT / "outputs"

    @classmethod
    def from_env(cls) -> "Runtime":
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        e = os.environ.get
        repo = e("HF_MODEL_REPO", "").strip()
        if repo.startswith("your-"):  # the placeholder from .env.example
            repo = ""
        out = Path(e("OUTPUT_DIR", "") or ROOT / "outputs")
        return cls(hf_model_repo=repo, hf_model_file=e("HF_MODEL_FILE", "best.onnx").strip() or "best.onnx",
                   local_model_path=e("LOCAL_MODEL_PATH", "").strip(), hf_token=e("HF_TOKEN", "").strip(),
                   device=e("DEVICE", "cpu").strip() or "cpu", output_dir=out if out.is_absolute() else ROOT / out)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


@dataclass
class VideoSettings:
    """Video / live / log options from environment variables (see .env.example)."""
    db_path: Path = ROOT / "outputs" / "helmetwatch.db"
    sample_fps: float = 5.0
    violation_seconds: float = 2.0
    camera_source: str = "0"
    camera_name: str = "camera-1"
    seed_demo_data: bool = True

    @classmethod
    def from_env(cls) -> "VideoSettings":
        Runtime.from_env()  # loads .env
        e = os.environ.get
        db = Path(e("DB_PATH", "") or ROOT / "outputs" / "helmetwatch.db")
        return cls(db_path=db if db.is_absolute() else ROOT / db,
                   sample_fps=min(30.0, max(0.2, _env_float("SAMPLE_FPS", 5.0))),
                   violation_seconds=max(0.0, _env_float("VIOLATION_SECONDS", 2.0)),
                   camera_source=e("CAMERA_SOURCE", "0").strip() or "0",
                   camera_name=e("CAMERA_NAME", "camera-1").strip() or "camera-1",
                   seed_demo_data=e("SEED_DEMO_DATA", "1").strip().lower() in {"1", "true", "yes", "on"})
