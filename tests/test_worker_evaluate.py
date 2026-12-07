from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from eval.evaluate import evaluate
from helmetwatch.config import Thresholds
from helmetwatch.core import HELMET_OK, UNKNOWN, Analysis, Worker, verdict


def test_evaluator_scores_app_workers_and_reuses_test_results_for_tags(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for name, cls in [("bare", 2), ("helmeted", 1)]:
        Image.new("RGB", (100, 100)).save(images / f"{name}.png")
        (labels / f"{name}.txt").write_text(f"{cls} 0.2 0.2 0.2 0.2\n", encoding="utf-8")
    tags = tmp_path / "tags.csv"
    tags.write_text("file,tags\nbare.png,low_light;tiny_heads\n", encoding="utf-8")

    results = iter([Worker(1, UNKNOWN, person_box=(5, 5, 35, 85)),
                    Worker(1, HELMET_OK, head_box=(10, 10, 30, 30))])

    class Detector:
        weights = Path("test.onnx")
        device = "cpu"
        thresholds = Thresholds()

        def analyse(self, image, second_look):
            assert image.shape == (100, 100, 3) and second_look
            worker = next(results)
            return Analysis([worker], verdict([worker.status])), SimpleNamespace(total_ms=8.0)

    report = evaluate(Detector(), tmp_path, tags, 0.4, second_look=True)
    test = report["test"]
    assert test["worker_accuracy"] == 0.5 and test["no_helmet_recall"] == 0
    assert test["counts"]["app_unknown"] == 1 and test["unsafe_recall"] == 0
    assert report["hardcase"]["all"]["counts"]["images"] == 1
    assert report["hardcase"]["low_light"] == report["hardcase"]["tiny_heads"]
    assert test["latency_ms"] == {"median": 8.0, "p95": 8.0}
