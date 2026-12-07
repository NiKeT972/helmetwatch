import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_cctv", ROOT / "scripts" / "prepare_cctv.py")
pc = importlib.util.module_from_spec(spec)
sys.modules["prepare_cctv"] = pc
spec.loader.exec_module(pc)

sys.path.insert(0, str(ROOT / "training"))
import kaggle_pipeline as kp  # noqa: E402


def _kpts(**pts):
    k = np.zeros((17, 3))
    names = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh"]
    for n, (x, y) in pts.items():
        k[names.index(n)] = (x, y, 0.9)
    return k


def test_head_box_from_face_keypoints_covers_crown_and_stays_in_person():
    person = (100, 100, 160, 400)  # 60 x 300 standing worker
    k = _kpts(nose=(130, 125), l_eye=(134, 120), r_eye=(126, 120), l_ear=(140, 122), r_ear=(120, 122),
              l_sh=(148, 160), r_sh=(112, 160))
    (x1, y1, x2, y2), method = pc.head_box_from_keypoints(person, k)
    assert y1 <= 105          # snapped to the top of the person box: a helmet's crown is inside
    assert 128 < y2 < 160     # ends below the chin, above the shoulders
    assert x1 >= 94 and x2 <= 166 and x1 < 130 < x2
    assert method


def test_head_box_without_keypoints_uses_top_of_person():
    (x1, y1, x2, y2), _ = pc.head_box_from_keypoints((0, 0, 40, 280), np.zeros((17, 3)))
    assert y1 == pytest.approx(0)
    assert 0 < y2 < 280 * 0.35 and x2 - x1 <= 44


def test_split_keeps_groups_together_and_bare_heads_on_both_sides():
    H, N, P = pc.HELMET, pc.NO_HELMET, pc.PERSON
    box = (0, 0, 1, 1)
    labelled = {f"s{i:02d}.jpg": [(P, box), (N if i % 3 == 0 else H, box)] for i in range(20)}
    groups = {"s01.jpg": "cam", "s02.jpg": "cam", "s03.jpg": "cam"}
    for seed in range(5):
        test = pc.split_scenes(labelled, 0.35, 4, seed, groups)
        cam = {n in test for n in groups}
        assert len(cam) == 1  # one camera view never straddles the split
        bare = [n for n, b in labelled.items() if any(c == N for c, _ in b)]
        assert sum(n in test for n in bare) >= 4
        assert any(n not in test for n in bare)
    assert pc.split_scenes(labelled, 0.35, 4, 1, groups) == pc.split_scenes(labelled, 0.35, 4, 1, groups)


def test_zoom_crop_maps_boxes_into_the_crop():
    im = Image.new("RGB", (1000, 600))
    boxes = [(pc.PERSON, (480, 250, 520, 400)), (pc.HELMET, (488, 250, 512, 275))]
    crop, out = pc._zoom_crop(im, boxes, random.Random(0))
    cx1, cy1, cx2, cy2 = crop
    sx, sy = 1000 / (cx2 - cx1), 600 / (cy2 - cy1)
    (c, (x1, y1, x2, y2)), = [b for b in out if b[0] == pc.HELMET]
    assert x1 == pytest.approx((488 - cx1) * sx) and y2 == pytest.approx((275 - cy1) * sy)
    assert all(0 <= v <= 1000 for _, b in out for v in b[::2])


def test_mask_regions_hides_ignored_worker_but_keeps_labelled_one():
    arr = np.zeros((100, 200, 3), np.uint8)
    arr[10:60, 20:40] = 255    # ignored worker
    arr[10:60, 120:140] = 200  # labelled worker
    im = Image.fromarray(arr)
    out = np.asarray(pc.mask_regions(im, [(20, 10, 40, 60)], [(pc.PERSON, (120, 10, 140, 60))]))
    assert out[30, 30].max() < 255
    assert (out[30, 130] == 200).all()
    assert pc.to_yolo((50, 25, 150, 75), 1, 200, 100) == "1 0.500000 0.500000 0.500000 0.500000"


def _fake_cctv(root: Path) -> Path:
    d = root / "some-dataset"
    for split in ("train", "test"):
        (d / split / "images").mkdir(parents=True)
        (d / split / "labels").mkdir(parents=True)
        Image.new("RGB", (64, 48)).save(d / split / "images" / f"cctv_01_{split}.jpg")
        (d / split / "labels" / f"cctv_01_{split}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    (d / "summary.json").write_text('{"counts": {"train": {"images": 1}, "test": {"images": 1}}}')
    return d


def test_pipeline_adds_cctv_train_and_keeps_test_apart(tmp_path):
    src = _fake_cctv(tmp_path / "input")
    cfg = kp.Config(data_dir=tmp_path / "yolo", cctv_roots=[tmp_path / "input"])
    assert kp.find_cctv(cfg.cctv_roots) == src
    info = kp.add_cctv(cfg)
    assert info["source"] == str(src)
    assert (cfg.data_dir / "train" / "images" / "cctv_01_train.jpg").exists()
    assert not (cfg.data_dir / "train" / "images" / "cctv_01_test.jpg").exists()
    test = kp.cctv_test_dir(cfg)
    assert (test / "labels" / "cctv_01_test.txt").exists() and "no_helmet" in (test / "data.yaml").read_text()
    assert kp.add_cctv(kp.Config(data_dir=tmp_path / "y2", cctv_roots=[tmp_path / "none"])) is None


def test_batch_fallback_halves_on_oom_and_reraises_other_errors():
    seen = []

    def fn(b):
        seen.append(b)
        if b > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 19.36 GiB")
        return b

    assert kp.with_batch_fallback(fn, 8, "test") == 2 and seen == [8, 4, 2]
    with pytest.raises(ValueError):
        kp.with_batch_fallback(lambda b: (_ for _ in ()).throw(ValueError("other")), 8, "test")
    with pytest.raises(RuntimeError):
        kp.with_batch_fallback(lambda b: (_ for _ in ()).throw(RuntimeError("out of memory")), 1, "test")
