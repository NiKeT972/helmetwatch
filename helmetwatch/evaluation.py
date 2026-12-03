"""Metrics used by the training notebook (and later by eval/evaluate.py).

Pure NumPy, so it is unit-tested without a model. The notebook feeds it:
  * the precision / recall / F1-vs-confidence curves of an Ultralytics validation run
    (``metrics.box.px``, ``p_curve``, ``r_curve``, ``f1_curve``, ``ap_class_index``), to choose
    one confidence threshold per class;
  * raw predictions on the test / hard-case images, to compute a confusion matrix and the
    worker-level and image-level results at those thresholds.

Worker-level here is *head-centric*: every labelled head (helmet or no_helmet) is one worker, and
the question is whether the model gives that head the right status. The full rule layer (linking
heads to bodies, UNKNOWN for a body without a visible head) lives in ``helmetwatch/core.py`` and is
evaluated end-to-end in ``eval/evaluate.py``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from helmetwatch.geometry import as_boxes, dedupe, iou_matrix

CLASSES = ["person", "helmet", "no_helmet"]
PERSON, HELMET, NO_HELMET = 0, 1, 2
HEADS = (HELMET, NO_HELMET)

VERDICTS = ["UNSAFE", "CHECK NEEDED", "SAFE", "NO WORKERS FOUND"]


# --------------------------------------------------------------------------- thresholds

def _curve_row(curves: np.ndarray, class_index, cls: int) -> np.ndarray | None:
    """Ultralytics stores one curve row per class that appears in the labels, ordered as
    ``ap_class_index``. Return the row for class id ``cls`` (None if the class is absent)."""
    idx = list(np.asarray(class_index).astype(int))
    return np.asarray(curves)[idx.index(cls)] if cls in idx else None


def recall_at_precision(p: np.ndarray, r: np.ndarray, min_precision: float) -> float:
    """Best recall reachable at any confidence where precision >= ``min_precision`` (0 if none)."""
    ok = np.asarray(p) >= min_precision
    return float(np.asarray(r)[ok].max()) if ok.any() else 0.0


def choose_thresholds(
    px: np.ndarray,
    p_curve: np.ndarray,
    r_curve: np.ndarray,
    f1_curve: np.ndarray,
    class_index,
    names: list[str] = CLASSES,
    recall_first: tuple[str, ...] = ("no_helmet",),
    recall_target: float = 0.90,
    beta: float = 2.0,
    min_conf: float = 0.05,
    max_conf: float = 0.90,
) -> dict[str, dict]:
    """One confidence threshold per class, chosen on the VALIDATION set.

    * Classes in ``recall_first`` (bare heads: missing one is the costly error): the HIGHEST
      confidence that still keeps recall >= ``recall_target``, i.e. the fewest false alarms
      without dropping below the target. If the target cannot be reached, the confidence
      with the best F-beta score (beta=2 weighs recall twice as much as precision).
    * Other classes: the confidence with the best F1.
    The result is clamped to [min_conf, max_conf] so a noisy curve cannot pick an extreme value.
    """
    px = np.asarray(px, dtype=float)
    out: dict[str, dict] = {}
    for cls, name in enumerate(names):
        p, r, f1 = (_curve_row(c, class_index, cls) for c in (p_curve, r_curve, f1_curve))
        if p is None:
            out[name] = {"conf": 0.25, "precision": None, "recall": None, "rule": "default (class absent)"}
            continue
        if name in recall_first:
            ok = np.where(r >= recall_target)[0]
            if len(ok):
                i, rule = int(ok.max()), f"highest conf with recall >= {recall_target:.2f}"
            else:
                fb = (1 + beta**2) * p * r / np.maximum(beta**2 * p + r, 1e-9)
                i, rule = int(np.argmax(fb)), f"best F{beta:g} (recall target {recall_target:.2f} not reachable)"
        else:
            i, rule = int(np.argmax(f1)), "best F1"
        conf = float(np.clip(px[i], min_conf, max_conf))
        j = int(np.argmin(np.abs(px - conf)))
        out[name] = {"conf": round(conf, 3), "precision": round(float(p[j]), 4),
                     "recall": round(float(r[j]), 4), "rule": rule}
    return out


def selection_score(no_helmet_map: float, no_helmet_recall_at_p: float, all_map: float,
                    weights: tuple[float, float, float] = (0.5, 0.25, 0.25)) -> float:
    """Validation score used to pick the model size. It weights the bare-head class most:
    no_helmet mAP50-95, no_helmet recall at a fixed precision, and the all-class mAP50-95."""
    w1, w2, w3 = weights
    return float(w1 * no_helmet_map + w2 * no_helmet_recall_at_p + w3 * all_map)


# --------------------------------------------------------------------------- per-image matching

@dataclass
class Detections:
    """Boxes of one image: ``boxes`` (N, 4) xyxy, ``cls`` (N,), ``conf`` (N,) (1.0 for labels)."""

    boxes: np.ndarray
    cls: np.ndarray
    conf: np.ndarray = None

    def __post_init__(self):
        self.boxes = as_boxes(self.boxes)
        self.cls = np.asarray(self.cls, dtype=int).reshape(-1)
        self.conf = np.ones(len(self.cls)) if self.conf is None else np.asarray(self.conf, dtype=float).reshape(-1)

    def subset(self, mask) -> "Detections":
        mask = np.asarray(mask, dtype=bool)
        return Detections(self.boxes[mask], self.cls[mask], self.conf[mask])

    @staticmethod
    def from_yolo_rows(rows, width: float = 1.0, height: float = 1.0) -> "Detections":
        """From YOLO label rows (cls, cx, cy, w, h), normalised; scaled by width/height."""
        a = np.asarray(rows, dtype=float).reshape(-1, 5)
        cx, cy, w, h = a[:, 1] * width, a[:, 2] * height, a[:, 3] * width, a[:, 4] * height
        return Detections(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1), a[:, 0])


def apply_thresholds(det: Detections, thresholds: dict[int, float]) -> Detections:
    """Keep detections whose confidence reaches their class threshold."""
    thr = np.array([thresholds.get(int(c), 1.01) for c in det.cls])
    return det.subset(det.conf >= thr)


def resolve_heads(det: Detections, thresholds: dict[int, float], iou_thr: float = 0.6) -> Detections:
    """A head can get both a `helmet` and a `no_helmet` box. Keep one per head: the box whose
    confidence is highest *relative to its class threshold* (so the recall-first, lower
    no_helmet threshold is respected). Person boxes are left alone."""
    is_head = np.isin(det.cls, HEADS)
    heads, others = det.subset(is_head), det.subset(~is_head)
    if not len(heads.cls):
        return det
    rel = heads.conf / np.array([max(thresholds.get(int(c), 0.25), 1e-6) for c in heads.cls])
    keep = np.zeros(len(heads.cls), dtype=bool)
    keep[dedupe(heads.boxes, rel, iou_thr)] = True
    kept = heads.subset(keep)
    return Detections(np.vstack([others.boxes, kept.boxes]), np.concatenate([others.cls, kept.cls]),
                      np.concatenate([others.conf, kept.conf]))


def _greedy_pairs(iou: np.ndarray, iou_thr: float) -> list[tuple[int, int]]:
    """One-to-one matching, highest IoU first."""
    pairs, used_g, used_p = [], set(), set()
    if iou.size == 0:
        return pairs
    gi, pi = np.where(iou >= iou_thr)
    for k in np.argsort(-iou[gi, pi], kind="stable"):
        g, p = int(gi[k]), int(pi[k])
        if g not in used_g and p not in used_p:
            pairs.append((g, p))
            used_g.add(g)
            used_p.add(p)
    return pairs


def confusion_matrix(gt: Detections, pred: Detections, nc: int = 3, iou_thr: float = 0.5) -> np.ndarray:
    """(nc+1, nc+1) counts; rows = true class, columns = predicted class, last index = background.
    Boxes are matched regardless of class (IoU >= iou_thr, one-to-one), so a bare head detected as
    a helmet shows up as cell [no_helmet, helmet]."""
    cm = np.zeros((nc + 1, nc + 1), dtype=int)
    pairs = _greedy_pairs(iou_matrix(gt.boxes, pred.boxes), iou_thr)
    mg, mp = {g for g, _ in pairs}, {p for _, p in pairs}
    for g, p in pairs:
        cm[gt.cls[g], pred.cls[p]] += 1
    for g in set(range(len(gt.cls))) - mg:
        cm[gt.cls[g], nc] += 1
    for p in set(range(len(pred.cls))) - mp:
        cm[nc, pred.cls[p]] += 1
    return cm


def per_class_pr(cm: np.ndarray, names: list[str] = CLASSES) -> dict[str, dict]:
    """Precision / recall / F1 per class from a confusion matrix (counts at the chosen thresholds)."""
    out = {}
    for c, name in enumerate(names):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
                     "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    return out


# --------------------------------------------------------------------------- worker / image level

def image_verdict(det: Detections) -> str:
    """Simplified image verdict from boxes: any bare head -> UNSAFE; heads all helmeted -> SAFE;
    people but no visible head -> CHECK NEEDED; nothing -> NO WORKERS FOUND."""
    if (det.cls == NO_HELMET).any():
        return "UNSAFE"
    if (det.cls == HELMET).any():
        return "SAFE"
    if (det.cls == PERSON).any():
        return "CHECK NEEDED"
    return "NO WORKERS FOUND"


def worker_counts(gt: Detections, pred: Detections, iou_thr: float = 0.4) -> Counter:
    """Head-centric worker counts for one image. ``pred`` must already be thresholded and
    head-resolved. Each labelled head is a worker; it is matched to at most one predicted head."""
    c = Counter()
    g, p = gt.subset(np.isin(gt.cls, HEADS)), pred.subset(np.isin(pred.cls, HEADS))
    pairs = _greedy_pairs(iou_matrix(g.boxes, p.boxes), iou_thr)
    status = {gi: int(p.cls[pi]) for gi, pi in pairs}
    for gi, true in enumerate(g.cls):
        got = status.get(gi)
        c["workers"] += 1
        c["correct"] += int(got == true)
        c["missed"] += int(got is None)
        if true == NO_HELMET:
            c["gt_no_helmet"] += 1
            c["no_helmet_caught"] += int(got == NO_HELMET)
            c["no_helmet_called_helmet"] += int(got == HELMET)
        else:
            c["gt_helmet"] += 1
            c["helmet_correct"] += int(got == HELMET)
            c["helmet_false_alarm"] += int(got == NO_HELMET)
    matched = {pi for _, pi in pairs}
    c["extra_no_helmet"] += int(sum(1 for k, cl in enumerate(p.cls) if cl == NO_HELMET and k not in matched))
    return c


def summarise_workers(c: Counter) -> dict:
    """Rates from summed worker counts."""
    def rate(a, b):
        return round(c[a] / c[b], 4) if c[b] else None
    alarms = c["helmet_false_alarm"] + c["extra_no_helmet"]
    return {
        "workers": c["workers"],
        "worker_accuracy": rate("correct", "workers"),
        "no_helmet_worker_recall": rate("no_helmet_caught", "gt_no_helmet"),
        "helmet_worker_accuracy": rate("helmet_correct", "gt_helmet"),
        "missed_heads": c["missed"],
        "bare_heads_called_helmet": c["no_helmet_called_helmet"],
        "false_no_helmet_alarms": alarms,
        "false_alarm_rate_per_helmeted_worker": round(alarms / c["gt_helmet"], 4) if c["gt_helmet"] else None,
        "counts": dict(c),
    }


@dataclass
class EvalAccumulator:
    """Collects per-image results for one image set (and its tags) at fixed thresholds."""

    nc: int = 3
    cm: np.ndarray = field(default=None)
    workers: Counter = field(default_factory=Counter)
    verdicts: Counter = field(default_factory=Counter)  # (true, predicted) -> images

    def __post_init__(self):
        if self.cm is None:
            self.cm = np.zeros((self.nc + 1, self.nc + 1), dtype=int)

    def add(self, gt: Detections, pred: Detections) -> None:
        self.cm += confusion_matrix(gt, pred, self.nc)
        self.workers += worker_counts(gt, pred)
        self.verdicts[(image_verdict(gt), image_verdict(pred))] += 1

    def result(self, names: list[str] = CLASSES) -> dict:
        n = sum(self.verdicts.values())
        correct = sum(v for (t, p), v in self.verdicts.items() if t == p)
        unsafe_true = sum(v for (t, _), v in self.verdicts.items() if t == "UNSAFE")
        unsafe_hit = self.verdicts[("UNSAFE", "UNSAFE")]
        safe_true = sum(v for (t, _), v in self.verdicts.items() if t == "SAFE")
        safe_flagged = self.verdicts[("SAFE", "UNSAFE")]
        return {
            "images": n,
            "per_class": per_class_pr(self.cm, names),
            "confusion_matrix": {"labels": [*names, "background"], "rows_true_cols_pred": self.cm.tolist()},
            "workers": summarise_workers(self.workers),
            "image_verdict": {
                "accuracy": round(correct / n, 4) if n else None,
                "unsafe_recall": round(unsafe_hit / unsafe_true, 4) if unsafe_true else None,
                "safe_images_flagged_unsafe": round(safe_flagged / safe_true, 4) if safe_true else None,
                "pairs_true_pred": {f"{t} -> {p}": v for (t, p), v in sorted(self.verdicts.items())},
            },
        }
