import re

import numpy as np
import pytest

from helmetwatch import core
from helmetwatch.config import Thresholds
from helmetwatch.draw import STATUS_COLOURS, VERDICT_COLOURS, annotate
from helmetwatch.evaluation import HELMET, NO_HELMET, PERSON, Detections
from helmetwatch.report import build_report, report_path

T = Thresholds()


def _analysis():
    a = np.array([(PERSON, 20, 40, 60, 160, 0.9), (HELMET, 32, 40, 48, 56, 0.8),
                  (PERSON, 120, 40, 160, 160, 0.9), (NO_HELMET, 132, 41, 148, 57, 0.7),
                  (PERSON, 200, 40, 240, 160, 0.9)], dtype=float)
    return core.analyse(Detections(a[:, 1:5], a[:, 0], a[:, 5]), T)


def test_annotate_adds_banner_and_coloured_boxes():
    img = np.full((200, 300, 3), 255, np.uint8)
    out = annotate(img, _analysis())
    assert out.shape[1] == 300 and out.shape[0] > 200       # banner added above, scene not covered
    assert tuple(out[2, 2]) == VERDICT_COLOURS["UNSAFE"]
    bh = out.shape[0] - 200
    assert tuple(out[bh + 100, 20]) == STATUS_COLOURS["HELMET"]     # left edge of worker 1's body box
    assert tuple(out[bh + 100, 120]) == STATUS_COLOURS["NO HELMET"]


def test_report_is_a_two_page_pdf_with_unique_names(tmp_path):
    p1, p2 = report_path(tmp_path), report_path(tmp_path)
    assert p1 != p2 and p1.parent.name == "reports"
    img = annotate(np.full((200, 300, 3), 200, np.uint8), _analysis())
    out = build_report(p1, img, _analysis(), model_name="best.onnx", thresholds=T.class_thresholds,
                       thresholds_source="test", timing_ms={"total_ms": 12, "detect_ms": 10, "second_look_ms": 2})
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page(?!s)", data)) == 2


def test_report_with_no_workers(tmp_path):
    a = core.analyse(Detections(np.zeros((0, 4)), []), T)
    out = build_report(tmp_path / "r.pdf", np.zeros((50, 50, 3), np.uint8), a)
    assert out.stat().st_size > 1000


# ---------------------------------------------------------------- app handler (stub model)

class StubDetector:
    device = "cpu"
    missing: list = []

    def __init__(self, tmp_path):
        self.weights = tmp_path / "best.onnx"
        self.thresholds = T

    def analyse(self, image, second_look=True):
        from helmetwatch.detector import Timing
        assert image.shape[2] == 3  # alpha dropped
        return _analysis(), Timing(10.0, 2.0, 12.0)


@pytest.fixture()
def app_mod(monkeypatch, tmp_path):
    import app
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "get_detector", lambda: (StubDetector(tmp_path), None))
    return app


def test_check_image_returns_everything(app_mod, tmp_path):
    rgba = np.full((200, 300, 4), 255, np.uint8)
    drawn, md, table, pdf, payload = app_mod.check_image(rgba, True, True)
    assert drawn.shape[1] == 300 and "UNSAFE" in md and "0.01 s" in md
    assert list(table["status"]) == ["HELMET", "NO HELMET", "UNKNOWN"]
    assert pdf.endswith(".pdf") and str(tmp_path) in pdf
    assert payload["verdict"] == "UNSAFE"
    assert app_mod.check_image(rgba, True, False)[3] is None   # no PDF when switched off


def test_check_image_handles_missing_input_model_and_errors(app_mod, monkeypatch):
    assert "Upload an image" in app_mod.check_image(None, True, True)[1]
    monkeypatch.setattr(app_mod, "get_detector", lambda: (None, "No model configured."))
    assert "No model configured" in app_mod.check_image(np.zeros((10, 10, 3), np.uint8), True, True)[1]

    class Broken(StubDetector):
        def analyse(self, image, second_look=True):
            raise RuntimeError("boom")
    monkeypatch.setattr(app_mod, "get_detector", lambda: (Broken(__import__("pathlib").Path(".")), None))
    out = app_mod.check_image(np.zeros((10, 10, 3), np.uint8), True, True)
    assert out[0] is None and "boom" in out[1]


def test_ui_builds_and_about_mentions_rules(app_mod):
    assert app_mod.build_ui() is not None
    assert "UNSAFE" in app_mod.about_text() and "thresholds.yaml" in app_mod.about_text()
