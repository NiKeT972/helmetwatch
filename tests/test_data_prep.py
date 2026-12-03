"""Unit tests for helmetwatch.data_prep with tiny hand-made inputs (no downloads needed)."""

from __future__ import annotations

import io
import random
from pathlib import Path

import pytest
from PIL import Image

from helmetwatch import data_prep as dp


def make_image(path: Path, size=(100, 80), color=(120, 60, 30), pattern: int = 0) -> Path:
    """Write a small image; `pattern` draws stripes so different patterns hash differently."""
    im = Image.new("RGB", size, color)
    if pattern:
        rng = random.Random(pattern)
        px = im.load()
        for x in range(size[0]):
            for y in range(size[1]):
                if (x // (2 + pattern % 7) + y // (3 + pattern % 5)) % 2:
                    px[x, y] = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
    im.save(path)
    return path


def rec_with(boxes, w=100, h=80, source="s", src_id="1", path="x.jpg") -> dp.Record:
    return dp.Record(source, src_id, Path(path), w, h, [dp.Box(*b) for b in boxes])


# ---------------------------------------------------------------- class mapping
def test_map_class_known_unknown_and_dropped():
    st = dp.Stats()
    cmap = {"Helmet": "helmet", "head": "no_helmet", "helmet_unworn": None}
    assert dp._map_class(" HELMET ", cmap, st, "src") == "helmet"
    assert dp._map_class("head", cmap, st, "src") == "no_helmet"
    assert dp._map_class("helmet_unworn", cmap, st, "src") is None
    assert dp._map_class("vest", cmap, st, "src") is None
    assert st.c["src:unknown_label:vest"] == 1
    assert st.c["src:dropped_label:helmet_unworn"] == 1


def test_map_class_rejects_bad_target():
    with pytest.raises(ValueError):
        dp._map_class("hat", {"hat": "cap"}, dp.Stats(), "src")


# ---------------------------------------------------------------- box cleaning
def test_clean_boxes_clips_drops_and_dedupes():
    st = dp.Stats()
    r = rec_with([
        ("helmet", 10, 10, 30, 30),        # fine
        ("helmet", 10, 10, 30, 30),        # exact duplicate -> dropped
        ("no_helmet", 90, 70, 110, 90),    # 75% outside -> dropped (max_outside 0.5)
        ("no_helmet", 95, 10, 105, 30),    # 50% outside -> clipped
        ("person", 200, 200, 220, 220),    # fully outside -> dropped
        ("person", 40, 40, 41, 60),        # 1 px wide -> dropped
        ("person", 60, 50, 50, 20),        # swapped corners -> fixed
    ])
    dp.clean_boxes(r, min_box_px=2, max_outside_frac=0.5, stats=st)
    got = [(b.cls, b.x1, b.y1, b.x2, b.y2) for b in r.boxes]
    assert got == [("helmet", 10, 10, 30, 30), ("no_helmet", 95, 10, 100, 30), ("person", 50, 20, 60, 50)]
    assert st.c["box_dropped_duplicate"] == 1
    assert st.c["box_dropped_mostly_outside"] == 1
    assert st.c["box_clipped"] == 1
    assert st.c["box_dropped_empty_or_outside"] == 1
    assert st.c["box_dropped_too_small"] == 1


def test_yolo_lines_are_normalised():
    r = rec_with([("no_helmet", 10, 20, 30, 60)], w=100, h=80)
    assert dp.yolo_lines(r) == ["2 0.200000 0.500000 0.200000 0.500000"]


# ---------------------------------------------------------------- image checks
def test_verify_image_fixes_wrong_size_and_rescales_boxes(tmp_path):
    p = make_image(tmp_path / "a.png", size=(200, 160))
    r = dp.Record("s", "a", p, 100, 80, [dp.Box("helmet", 10, 10, 20, 20)])
    st = dp.Stats()
    assert dp.verify_image(r, st)
    assert (r.width, r.height) == (200, 160)
    b = r.boxes[0]
    assert (b.x1, b.y1, b.x2, b.y2) == (20, 20, 40, 40)
    assert st.c["size_mismatch_fixed"] == 1
    assert r.phash is not None and r.chash is not None and r.md5


def test_verify_image_rejects_corrupt_file(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"not an image")
    st = dp.Stats()
    assert not dp.verify_image(dp.Record("s", "bad", p, 10, 10), st)
    assert st.c["corrupt_image"] == 1


# ---------------------------------------------------------------- near-duplicates
def test_near_duplicate_pairs_match_brute_force():
    rng = random.Random(0)
    base = [rng.getrandbits(64) for _ in range(40)]
    hashes = []
    for h in base:                       # each base hash plus a few noisy copies
        hashes.append(h)
        for _ in range(rng.randrange(3)):
            flips = rng.sample(range(64), rng.randrange(0, 9))
            v = h
            for f in flips:
                v ^= 1 << f
            hashes.append(v)
    for k in (0, 3, 6, 8):
        brute = {(i, j) for i in range(len(hashes)) for j in range(i + 1, len(hashes))
                 if dp.hamming(hashes[i], hashes[j]) <= k}
        assert dp.near_duplicate_pairs(hashes, k) == brute


def test_group_near_duplicates_uses_any_criterion():
    full = [0b0, 0b1, 0xFFFF_0000_0000_0000, 0x0F0F_0F0F_0F0F_0F0F]
    center = [5, 999, 0xAAAA, 0xAAAB]       # 2 and 3 only match on the centre hash
    groups = dp.group_near_duplicates([(full, 2), (center, 1)])
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_pick_group_representatives_prefers_first_source_and_drops_exact_copies():
    recs = [rec_with([("helmet", 0, 0, 5, 5)], source="b", src_id="1"),
            rec_with([("helmet", 0, 0, 5, 5)], source="a", src_id="1"),
            rec_with([("helmet", 0, 0, 5, 5)], source="a", src_id="2"),
            rec_with([], source="a", src_id="3")]
    for r, m in zip(recs, ["m1", "m1", "m1", "m3"]):
        r.md5 = m
    st = dp.Stats()
    keep = dp.pick_group_representatives(recs, [0, 0, 0, 1], ["a", "b"], st)
    assert keep == [1, 3]                       # source b copy and the exact copy a/2 removed
    assert st.c["cross_source_duplicates_removed"] == 1
    assert st.c["exact_duplicates_removed"] == 1


# ---------------------------------------------------------------- splitting
def test_split_keeps_groups_together_and_tops_up_test_bare_heads():
    recs, groups = [], []
    for g in range(200):
        n_nh = 5 if g % 10 == 0 else 0          # bare heads are rare: 20 groups x 5
        for k in range(2):
            recs.append(rec_with([("no_helmet", 0, 0, 5, 5)] * n_nh + [("helmet", 0, 0, 5, 5)],
                                 src_id=f"{g}-{k}"))
            groups.append(g)
    splits = dp.split_groups(recs, groups, 0.15, 0.15, min_test_no_helmet=60,
                             min_val_no_helmet=20, seed=1)
    by_group = {}
    for g, s in zip(groups, splits):
        assert by_group.setdefault(g, s) == s   # a group never straddles splits
    nh = {s: sum(r.counts()["no_helmet"] for r, sp in zip(recs, splits) if sp == s) for s in dp.SPLITS}
    assert nh["test"] >= 60 and nh["val"] >= 20 and nh["train"] > 0
    assert set(splits) == set(dp.SPLITS)


def test_split_is_deterministic():
    recs = [rec_with([("helmet", 0, 0, 5, 5)], src_id=str(i)) for i in range(50)]
    a = dp.split_groups(recs, list(range(50)), 0.2, 0.2, 0, 0, seed=7)
    b = dp.split_groups(recs, list(range(50)), 0.2, 0.2, 0, 0, seed=7)
    assert a == b


def test_cross_split_duplicates_counts_leaks():
    hs = [([1, 1, 2**40], 0)]
    assert dp.cross_split_duplicates(hs, ["train", "train", "test"]) == 0
    assert dp.cross_split_duplicates(hs, ["train", "test", "test"]) == 1


def test_limit_empty_images():
    recs = [rec_with([("helmet", 0, 0, 5, 5)], src_id=str(i)) for i in range(18)]
    recs += [rec_with([], src_id=f"e{i}") for i in range(10)]
    st = dp.Stats()
    out = dp.limit_empty_images(recs, 0.1, seed=0, stats=st)
    assert sum(1 for r in out if not r.boxes) == 2       # 10% of 28
    assert st.c["empty_images_dropped"] == 8


# ---------------------------------------------------------------- readers
def test_read_voc(tmp_path):
    (tmp_path / "Annotations").mkdir()
    (tmp_path / "JPEGImages").mkdir()
    make_image(tmp_path / "JPEGImages" / "img1.jpg")
    (tmp_path / "Annotations" / "img1.xml").write_text(
        "<annotation><filename>img1.jpg</filename><size><width>100</width><height>80</height></size>"
        "<object><name>hat</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>11</xmax><ymax>12</ymax></bndbox></object>"
        "<object><name>person</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
        "<object><name>dog</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>"
        "</annotation>")
    st = dp.Stats()
    recs = list(dp.read_voc(tmp_path, "shwd", {"hat": "helmet", "person": "no_helmet"}, st))
    assert len(recs) == 1
    assert [(b.cls, b.x1, b.y2) for b in recs[0].boxes] == [("helmet", 1, 12), ("no_helmet", 20, 30)]
    assert st.c["shwd:unknown_label:dog"] == 1


def test_read_hf_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    buf = io.BytesIO()
    Image.new("RGB", (50, 40), (10, 20, 30)).save(buf, format="PNG")
    table = pa.table({
        "image": [{"bytes": buf.getvalue(), "path": None}],
        "image_id": [7], "width": [50], "height": [40],
        "objects": [{"bbox": [[1.0, 2.0, 10.0, 8.0]], "category": ["head"]}],
    })
    pq.write_table(table, tmp_path / "x.parquet")
    recs = list(dp.read_hf_parquet([tmp_path / "x.parquet"], "hhw", {"head": "no_helmet"},
                                   tmp_path / "interim", dp.Stats()))
    assert len(recs) == 1 and recs[0].image_path.suffix == ".png" and recs[0].image_path.exists()
    b = recs[0].boxes[0]
    assert (b.cls, b.x1, b.y1, b.x2, b.y2) == ("no_helmet", 1, 2, 11, 10)


# ---------------------------------------------------------------- end to end write + validate
def test_write_and_validate_dataset(tmp_path):
    recs, splits = [], []
    for i, s in enumerate(["train", "train", "val", "test"]):
        p = make_image(tmp_path / f"im{i}.jpg", pattern=i + 1)
        r = dp.Record("src", str(i), p, 100, 80, [dp.Box("helmet", 10, 10, 20, 20), dp.Box("no_helmet", 50, 5, 60, 15)])
        assert dp.verify_image(r, dp.Stats())
        recs.append(r)
        splits.append(s)
    out = tmp_path / "yolo"
    data_yaml = dp.write_yolo_dataset(recs, splits, [0, 1, 2, 3], out)
    assert data_yaml.exists()
    v = dp.validate_yolo_dataset(out)
    assert v["problems"] == {}
    assert v["images"] == {"train": 2, "val": 1, "test": 1}
    assert v["instances"]["train"] == {"helmet": 2, "no_helmet": 2}


def test_validate_flags_bad_labels(tmp_path):
    for s in dp.SPLITS:
        (tmp_path / s / "images").mkdir(parents=True)
        (tmp_path / s / "labels").mkdir(parents=True)
    make_image(tmp_path / "train" / "images" / "a.jpg")
    (tmp_path / "train" / "labels" / "a.txt").write_text("5 0.5 0.5 0.1 0.1\n0 0.95 0.5 0.2 0.1\n")
    (tmp_path / "train" / "labels" / "orphan.txt").write_text("")
    v = dp.validate_yolo_dataset(tmp_path)
    assert v["problems"] == {"bad_class_id": 1, "box_outside_image": 1, "label_without_image": 1}


# ---------------------------------------------------------------- person pseudo-labels
def test_merge_person_boxes_keeps_human_labels_and_adds_new_ones():
    rows = [(0, 0.5, 0.5, 0.2, 0.6), (1, 0.5, 0.25, 0.05, 0.05)]
    dets = [(0.41, 0.21, 0.61, 0.79),      # same person as the human label -> skipped
            (0.05, 0.1, 0.25, 0.9),        # new person -> added
            (0.05, 0.1, 0.25, 0.9),        # duplicate detection -> skipped
            (0.7, 0.5, 0.7, 0.9)]          # zero width -> skipped
    out, added = dp.merge_person_boxes(rows, dets, iou_thr=0.5)
    assert added == 1
    assert out[:2] == rows
    c, cx, cy, w, h = out[2]
    assert c == 0 and abs(cx - 0.15) < 1e-9 and abs(cy - 0.5) < 1e-9 and abs(w - 0.2) < 1e-9


def test_format_and_read_yolo_rows_roundtrip(tmp_path):
    rows = [(2, 0.1, 0.2, 0.3, 0.4)]
    p = tmp_path / "l.txt"
    p.write_text(dp.format_yolo_rows(rows))
    assert dp.read_yolo_labels(p) == rows
    assert dp.format_yolo_rows([]) == ""
