"""Evaluate the app's worker decisions and warm CPU latency on held-out YOLO labels."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch.core import HELMET_OK, NO_HELMET_S, UNKNOWN, UNSAFE, Analysis, verdict
from helmetwatch.data_prep import IMG_EXTS, read_yolo_labels
from helmetwatch.detector import Detector, load_image
from helmetwatch.evaluation import HELMET, NO_HELMET, PERSON, Detections, _greedy_pairs
from helmetwatch.geometry import iou_matrix

STATUS = {HELMET: HELMET_OK, NO_HELMET: NO_HELMET_S}


def score_image(labels: Detections, result: Analysis, iou: float) -> Counter:
    """Match labelled heads to app workers regardless of their predicted status."""
    heads = labels.subset(np.isin(labels.cls, list(STATUS)))
    visible = [worker for worker in result.workers if worker.head_box is not None]
    pairs = _greedy_pairs(iou_matrix(heads.boxes, [worker.head_box for worker in visible]), iou)
    predicted = {head: visible[worker].status for head, worker in pairs}
    counts = Counter(images=1, labelled_workers=len(heads.cls), app_unknown=result.counts[UNKNOWN])
    for index, cls in enumerate(heads.cls):
        expected = STATUS[cls]
        actual = predicted.get(index)
        counts[expected] += 1
        counts[f"correct {expected}"] += actual == expected
        counts["unmatched_labelled_heads"] += actual is None
        counts["bare_called_helmet"] += expected == NO_HELMET_S and actual == HELMET_OK
    counts["unmatched_decided_workers"] = len(visible) - len(pairs)
    counts["false_no_helmet_flags"] = sum(w.status == NO_HELMET_S for w in result.workers) - counts["correct NO HELMET"]
    # A body-only scene is unclear. Body-only labels in a mixed scene are too sparse to establish
    # that a separate worker was unclear, so the reference verdict uses the labelled heads.
    statuses = [STATUS[cls] for cls in heads.cls]
    if not statuses and (labels.cls == PERSON).any():
        statuses = [UNKNOWN]
    expected_verdict = verdict(statuses)
    counts["correct_verdict"] = result.verdict == expected_verdict
    counts["unsafe_images"] = expected_verdict == UNSAFE
    counts["correct_unsafe"] = expected_verdict == result.verdict == UNSAFE
    return counts


def summarise(counts: Counter, times: list[float]) -> dict:
    def rate(numerator: float, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    correct = counts["correct HELMET"] + counts["correct NO HELMET"]
    return {
        "counts": dict(counts),
        "worker_accuracy": rate(correct, counts["labelled_workers"]),
        "no_helmet_recall": rate(counts["correct NO HELMET"], counts[NO_HELMET_S]),
        "helmet_accuracy": rate(counts["correct HELMET"], counts[HELMET_OK]),
        "verdict_agreement_with_labels": rate(counts["correct_verdict"], counts["images"]),
        "unsafe_recall": rate(counts["correct_unsafe"], counts["unsafe_images"]),
        "latency_ms": {"median": round(float(np.median(times)), 1), "p95": round(float(np.percentile(times, 95)), 1)},
    }


def evaluate(detector: Detector, test_dir: Path, tags_file: Path, iou: float, second_look: bool) -> dict:
    paths = sorted(p for p in (test_dir / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise ValueError(f"No test images in {test_dir / 'images'}")
    with tags_file.open(encoding="utf-8", newline="") as handle:
        tags = {row["file"]: set(filter(None, row["tags"].split(";"))) for row in csv.DictReader(handle)}
    missing = tags.keys() - {p.name for p in paths}
    if not tags or missing:
        raise ValueError(f"{tags_file} must select images from this test split; {len(missing)} images missing")
    counts, times = defaultdict(Counter), defaultdict(list)
    for path in paths:
        label_path = test_dir / "labels" / f"{path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"Missing labels for {path.name}")
        image = load_image(path)
        height, width = image.shape[:2]
        labels = Detections.from_yolo_rows(read_yolo_labels(label_path), width, height)
        result, timing = detector.analyse(image, second_look=second_look)
        scored = score_image(labels, result, iou)
        groups = [("test", "all")]
        if path.name in tags:
            groups.extend(("hardcase", tag) for tag in ["all", *sorted(tags[path.name])])
        for group in groups:
            counts[group].update(scored)
            times[group].append(timing.total_ms)
    return {
        "model": detector.weights.name,
        "device": detector.device,
        "host": platform.platform(),
        "thresholds": detector.thresholds.to_dict(),
        "match_iou": iou,
        "second_look": second_look and detector.thresholds.second_look.enabled,
        "test": summarise(counts["test", "all"], times["test", "all"]),
        "hardcase": {tag: summarise(n, times[group, tag]) for (group, tag), n in sorted(counts.items())
                     if group == "hardcase"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Path to the trained weights (otherwise use app settings)")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "data/yolo/test")
    parser.add_argument("--hardcase-csv", type=Path, default=ROOT / "data/hardcase/hardcase.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/worker_metrics.json")
    parser.add_argument("--match-iou", type=float, default=0.4)
    parser.add_argument("--no-second-look", action="store_true")
    args = parser.parse_args()
    if not 0 < args.match_iou <= 1:
        parser.error("--match-iou must be in (0, 1]")
    try:
        detector = Detector(weights=args.weights, device="cpu")
        if detector.missing:
            raise ValueError(f"Model is missing required classes: {', '.join(detector.missing)}")
        metrics = evaluate(detector, args.test_dir, args.hardcase_csv, args.match_iou, not args.no_second_look)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
