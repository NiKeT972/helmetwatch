import numpy as np
import pytest

from helmetwatch import evaluation as ev
from helmetwatch.geometry import containment, dedupe, head_zone, in_head_zone, iou_matrix


# ---------------------------------------------------------------- geometry

def test_iou_and_containment():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [2, 2, 4, 4]]
    iou = iou_matrix(a, b)[0]
    assert iou[0] == pytest.approx(1.0)
    assert iou[1] == pytest.approx(50 / 150)
    assert iou[2] == 0.0
    # the small box lies fully inside a
    assert containment([[2, 2, 4, 4]], a)[0, 0] == pytest.approx(1.0)
    assert iou_matrix([], b).shape == (0, 4)


def test_head_zone_and_membership():
    person = [100, 100, 200, 400]  # height 300
    z = head_zone(person)
    assert z.tolist() == pytest.approx([100, 55, 200, 235])
    heads = [[140, 90, 160, 110],    # top of the body -> in zone
             [140, 300, 160, 320],   # at the hips (e.g. carried helmet) -> not in zone
             [300, 90, 320, 110]]    # beside the person -> not in zone
    assert in_head_zone(heads, [person])[:, 0].tolist() == [True, False, False]


def test_dedupe_keeps_best_of_each_cluster():
    boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]]
    assert dedupe(boxes, [0.5, 0.9, 0.3]) == [1, 2]
    assert dedupe([], []) == []


# ---------------------------------------------------------------- thresholds

def _curves():
    px = np.linspace(0, 1, 101)
    # recall falls linearly with confidence, precision rises
    r = np.clip(1.0 - px, 0, 1)
    p = np.clip(0.5 + 0.5 * px, 0, 1)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    rows = np.stack([r, r, r])
    return px, np.stack([p, p, p]), rows, np.stack([f1, f1, f1])


def test_thresholds_recall_first_for_no_helmet():
    px, p, r, f1 = _curves()
    t = ev.choose_thresholds(px, p, r, f1, class_index=[0, 1, 2], recall_target=0.9)
    assert t["no_helmet"]["conf"] == pytest.approx(0.1)  # highest conf with recall >= 0.9
    assert t["no_helmet"]["recall"] >= 0.9
    best_f1 = px[np.argmax(f1[0])]
    assert t["helmet"]["conf"] == pytest.approx(best_f1)
    assert t["helmet"]["rule"] == "best F1"


def test_thresholds_fallback_and_absent_class():
    px, p, r, f1 = _curves()
    r_low = r * 0.5  # recall never reaches 0.9 -> F2 fallback
    t = ev.choose_thresholds(px, p[:2], r_low[:2], f1[:2], class_index=[1, 2], recall_target=0.9)
    assert "F2" in t["no_helmet"]["rule"]
    assert t["person"]["rule"].startswith("default")
    assert 0.05 <= t["no_helmet"]["conf"] <= 0.9


def test_recall_at_precision_and_score():
    p = np.array([0.5, 0.7, 0.85, 0.95])
    r = np.array([0.99, 0.9, 0.8, 0.4])
    assert ev.recall_at_precision(p, r, 0.8) == pytest.approx(0.8)
    assert ev.recall_at_precision(p, r, 0.99) == 0.0
    assert ev.selection_score(0.4, 0.8, 0.5) == pytest.approx(0.5 * 0.4 + 0.25 * 0.8 + 0.25 * 0.5)


# ---------------------------------------------------------------- matching / workers

def _gt():
    # person, two helmeted heads, one bare head
    return ev.Detections([[0, 0, 100, 300], [10, 0, 30, 20], [110, 0, 130, 20], [210, 0, 230, 20]],
                         [ev.PERSON, ev.HELMET, ev.HELMET, ev.NO_HELMET])


def test_confusion_matrix_and_pr():
    gt = _gt()
    pred = ev.Detections([[0, 0, 100, 300], [10, 0, 30, 20], [110, 0, 130, 20], [210, 0, 230, 20], [400, 0, 420, 20]],
                         [ev.PERSON, ev.HELMET, ev.NO_HELMET, ev.NO_HELMET, ev.HELMET],
                         [0.9, 0.9, 0.6, 0.8, 0.5])
    cm = ev.confusion_matrix(gt, pred)
    assert cm[ev.HELMET, ev.HELMET] == 1
    assert cm[ev.HELMET, ev.NO_HELMET] == 1  # helmet called bare head
    assert cm[ev.NO_HELMET, ev.NO_HELMET] == 1
    assert cm[3, ev.HELMET] == 1             # spurious helmet on background
    pr = ev.per_class_pr(cm)
    assert pr["no_helmet"]["recall"] == 1.0 and pr["no_helmet"]["precision"] == 0.5


def test_apply_thresholds_and_resolve_heads():
    det = ev.Detections([[10, 0, 30, 20], [10, 0, 30, 20], [0, 0, 100, 300]],
                        [ev.HELMET, ev.NO_HELMET, ev.PERSON], [0.50, 0.30, 0.20])
    thr = {ev.PERSON: 0.3, ev.HELMET: 0.4, ev.NO_HELMET: 0.2}
    kept = ev.apply_thresholds(det, thr)
    assert sorted(kept.cls.tolist()) == [ev.HELMET, ev.NO_HELMET]  # person below its threshold
    # relative scores: helmet 0.50/0.4 = 1.25, no_helmet 0.30/0.2 = 1.5 -> no_helmet wins
    res = ev.resolve_heads(kept, thr)
    assert res.cls.tolist() == [ev.NO_HELMET]


def test_worker_counts_and_verdicts():
    gt = _gt()
    pred = ev.Detections([[10, 0, 30, 20], [110, 0, 130, 20], [500, 0, 520, 20]],
                         [ev.HELMET, ev.NO_HELMET, ev.NO_HELMET])  # bare head at 210 missed
    c = ev.worker_counts(gt, pred)
    assert c["workers"] == 3 and c["correct"] == 1 and c["missed"] == 1
    assert c["helmet_false_alarm"] == 1 and c["extra_no_helmet"] == 1
    assert c["gt_no_helmet"] == 1 and c["no_helmet_caught"] == 0
    s = ev.summarise_workers(c)
    assert s["worker_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["false_no_helmet_alarms"] == 2

    assert ev.image_verdict(gt) == "UNSAFE"
    assert ev.image_verdict(ev.Detections([[0, 0, 1, 1]], [ev.PERSON])) == "CHECK NEEDED"
    assert ev.image_verdict(ev.Detections([], [])) == "NO WORKERS FOUND"

    acc = ev.EvalAccumulator()
    acc.add(gt, gt)
    acc.add(gt, pred)
    out = acc.result()
    assert out["images"] == 2
    assert out["image_verdict"]["accuracy"] == 1.0  # both predicted UNSAFE
    assert out["workers"]["workers"] == 6


def test_from_yolo_rows():
    d = ev.Detections.from_yolo_rows([(2, 0.5, 0.5, 0.2, 0.4)], width=100, height=50)
    assert d.boxes[0].tolist() == pytest.approx([40, 15, 60, 35])
    assert d.cls.tolist() == [2]
