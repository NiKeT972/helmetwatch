import json

import numpy as np
import pytest

from helmetwatch import core
from helmetwatch.config import Runtime, Thresholds, load_thresholds
from helmetwatch.evaluation import HELMET, NO_HELMET, PERSON, Detections

T = Thresholds()  # code defaults (same values as configs/thresholds.yaml)


def det(*rows):
    """rows: (cls, x1, y1, x2, y2, conf)"""
    if not rows:
        return Detections(np.zeros((0, 4)), [])
    a = np.array(rows, dtype=float)
    return Detections(a[:, 1:5], a[:, 0], a[:, 5])


# a 100 x 300 px standing worker at x=100; head box at the top
BODY = (PERSON, 100, 100, 200, 400, 0.9)
HEAD = (100 + 35, 100, 100 + 65, 135)


def test_helmet_and_bare_head_workers():
    a = core.analyse(det(BODY, (HELMET, *HEAD, 0.8),
                         (PERSON, 300, 100, 400, 400, 0.9), (NO_HELMET, 335, 102, 365, 137, 0.6)), T)
    assert [w.status for w in a.workers] == ["HELMET", "NO HELMET"]
    assert a.verdict == "UNSAFE"
    assert a.workers[0].person_box[0] == 100 and a.workers[0].id == 1


def test_thresholds_drop_weak_boxes():
    a = core.analyse(det(BODY, (HELMET, *HEAD, 0.10)), T)  # helmet below its 0.40 threshold
    assert a.workers[0].status == "UNKNOWN" and a.verdict == "CHECK NEEDED"
    assert core.analyse(det((PERSON, 100, 100, 200, 400, 0.1)), T).verdict == "NO WORKERS FOUND"


def test_carried_helmet_does_not_make_worker_compliant():
    # helmet held at chest height (top 120 px below the body top = 3.4 head heights): rejected
    a = core.analyse(det(BODY, (HELMET, 135, 220, 165, 255, 0.9)), T)
    w, = a.workers
    assert w.status == "UNKNOWN" and "not on the head" in w.reason
    assert a.verdict == "CHECK NEEDED"


def test_bare_head_without_body_counts_helmet_without_body_ignored():
    a = core.analyse(det((NO_HELMET, 500, 50, 530, 85, 0.5), (HELMET, 700, 300, 730, 330, 0.9)), T)
    assert [w.status for w in a.workers] == ["NO HELMET"]
    assert a.workers[0].source == "head only" and len(a.loose_helmets) == 1
    assert a.verdict == "UNSAFE"


def test_bending_bare_head_links_by_relaxed_rule():
    # head 1.9 head-heights below the body top (bent over): fails the strict rule, still this worker's head
    a = core.analyse(det(BODY, (NO_HELMET, 135, 165, 165, 200, 0.5)), T)
    assert len(a.workers) == 1 and a.workers[0].status == "NO HELMET" and a.workers[0].person_box


def test_duplicate_boxes_make_one_worker():
    a = core.analyse(det(BODY, (PERSON, 103, 102, 198, 395, 0.7),         # near-identical person
                         (PERSON, 105, 105, 195, 300, 0.5),                # nested partial person box
                         (HELMET, *HEAD, 0.8), (NO_HELMET, 136, 101, 166, 136, 0.30)), T)  # two boxes, one head
    assert len(a.workers) == 1
    # relative to their thresholds: helmet 0.8/0.40 = 2.0 beats no_helmet 0.30/0.25 = 1.2
    assert a.workers[0].status == "HELMET"


def test_two_people_side_by_side_get_their_own_heads():
    a = core.analyse(det((PERSON, 100, 100, 200, 400, 0.9), (PERSON, 190, 110, 290, 410, 0.9),
                         (HELMET, 135, 100, 165, 135, 0.9), (NO_HELMET, 225, 110, 255, 145, 0.9)), T)
    by_x = {w.person_box[0]: w.status for w in a.workers}
    assert by_x == {100: "HELMET", 190: "NO HELMET"}


def test_second_look_resolves_headless_body_and_is_skipped_for_tiny_people():
    calls = []

    def look(box, thr):
        calls.append((box, thr))
        x1, y1 = box[0], box[1]
        return det((NO_HELMET, x1 + 35, y1 + 2, x1 + 65, y1 + 37, 0.2))  # weak: only passes relaxed thresholds

    a = core.analyse(det(BODY, (PERSON, 600, 100, 610, 130, 0.9)), T, second_look=look)
    assert len(calls) == 1                                # the 30 px person is not re-checked
    assert calls[0][1][NO_HELMET] == pytest.approx(0.25 * 0.7)
    big, tiny = a.workers
    assert big.status == "NO HELMET" and big.source == "second look"
    assert tiny.status == "UNKNOWN" and tiny.reason == "too small to check"
    assert a.second_looks == 1 and a.verdict == "UNSAFE"


def test_second_look_cannot_reuse_a_linked_head_or_a_carried_helmet():
    other = (PERSON, 90, 90, 210, 420, 0.8)  # a second, overlapping detection of a different shape

    def look(box, thr):
        return det((HELMET, *HEAD, 0.9), (HELMET, 135, 220, 165, 255, 0.9))

    a = core.analyse(det(BODY, (HELMET, *HEAD, 0.9), (PERSON, 400, 100, 500, 400, 0.9)), T, second_look=look)
    assert [w.status for w in a.workers] == ["HELMET", "UNKNOWN"]  # crop heads are not this body's head
    assert core.analyse(det(other), T, second_look=lambda b, t: det()).workers[0].status == "UNKNOWN"


def test_verdict_order():
    assert core.verdict(["HELMET", "UNKNOWN", "NO HELMET"]) == "UNSAFE"
    assert core.verdict(["HELMET", "UNKNOWN"]) == "CHECK NEEDED"
    assert core.verdict(["HELMET"]) == "SAFE"
    assert core.verdict([]) == "NO WORKERS FOUND"


def test_analysis_to_dict_is_json_ready():
    a = core.analyse(det(BODY, (HELMET, *HEAD, 0.8)), T)
    d = json.loads(json.dumps(a.to_dict()))
    assert d["verdict"] == "SAFE" and d["counts"]["HELMET"] == 1 and d["workers"][0]["head_conf"] == 0.8


# ---------------------------------------------------------------- config

def test_yaml_matches_code_defaults_and_json_override(tmp_path):
    t = load_thresholds()
    assert t.to_dict() | {"source": ""} == Thresholds().to_dict() | {"source": ""}
    ct = tmp_path / "class_thresholds.json"
    ct.write_text(json.dumps({"imgsz": 960, "thresholds": {"no_helmet": 0.12, "helmet": 0.5}}))
    t = load_thresholds(class_thresholds_json=ct)
    assert t.class_thresholds == {"person": 0.35, "helmet": 0.5, "no_helmet": 0.12}
    assert t.model.imgsz == 960 and "validation" in t.source


def test_yaml_typo_is_an_error(tmp_path):
    bad = tmp_path / "t.yaml"
    bad.write_text("linking:\n  zone_belwo: 0.3\n")
    with pytest.raises(ValueError, match="zone_belwo"):
        load_thresholds(bad)


def test_runtime_ignores_placeholder_repo(monkeypatch):
    monkeypatch.setenv("HF_MODEL_REPO", "your-hf-username/helmetwatch")
    monkeypatch.setenv("DEVICE", "")
    rt = Runtime.from_env()
    assert rt.hf_model_repo == "" and rt.device == "cpu"


# ---------------------------------------------------------------- CLI (no model needed)

def test_cli_reports_missing_model(monkeypatch, capsys):
    from helmetwatch import predict
    monkeypatch.setenv("HF_MODEL_REPO", "")
    monkeypatch.setenv("LOCAL_MODEL_PATH", "")
    assert predict.main(["some.jpg"]) == 2
    assert "No model configured" in capsys.readouterr().err


def test_cli_with_a_stub_detector(monkeypatch, tmp_path, capsys):
    from PIL import Image

    from helmetwatch import predict
    from helmetwatch.detector import Timing

    class Stub:
        weights = tmp_path / "best.onnx"
        thresholds = T
        missing: list = []

        def __init__(self, *a, **k):
            pass

        def analyse(self, image, second_look=True):
            return core.analyse(det(BODY, (NO_HELMET, *HEAD, 0.7)), T), Timing(10, 2, 12)

    monkeypatch.setattr(predict, "Detector", Stub)
    img = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48)).save(img)
    assert predict.main([str(img)]) == 1
    out = capsys.readouterr().out
    assert "a.jpg: UNSAFE" in out and "NO HELMET" in out
    assert predict.main([str(img), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["results"][0]["verdict"] == "UNSAFE"
