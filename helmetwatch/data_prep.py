"""Dataset preparation helpers: read sources, clean boxes, find near-duplicates, split, write YOLO format.

The scripts in ``scripts/`` are thin command-line wrappers around these functions, so the
logic can be unit-tested with tiny hand-made inputs (see ``tests/test_data_prep.py``).

Pipeline (see ``scripts/prepare_data.py``):
    read sources -> map classes -> clip / drop bad boxes -> perceptual hash -> group near-duplicates
    -> group-aware split (test gets >= N bare heads) -> write images/labels -> report
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import yaml

CLASSES = ["person", "helmet", "no_helmet"]
SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------
@dataclass
class Box:
    """One labelled box in absolute pixel coordinates (top-left origin)."""

    cls: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


@dataclass
class Record:
    """One image from one source, with its boxes already mapped to HelmetWatch classes."""

    source: str
    src_id: str
    image_path: Path
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    phash: int | None = None      # perceptual hash of the whole image
    chash: int | None = None      # perceptual hash of the central crop (ignores borders / corner watermarks)
    md5: str | None = None

    @property
    def key(self) -> str:
        return f"{self.source}__{self.src_id}"

    def counts(self) -> Counter:
        return Counter(b.cls for b in self.boxes)


@dataclass
class Stats:
    """Counters collected while reading and cleaning; written to the report."""

    c: Counter = field(default_factory=Counter)

    def add(self, key: str, n: int = 1) -> None:
        self.c[key] += n


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------------------
def _map_class(raw: str, class_map: dict, stats: Stats, source: str) -> str | None:
    """Map a source label name to a HelmetWatch class; None means 'drop this box'."""
    name = str(raw).strip().lower()
    cmap = {str(k).lower(): v for k, v in class_map.items()}
    if name not in cmap:
        stats.add(f"{source}:unknown_label:{name}")
        return None
    target = cmap[name]
    if target is None:
        stats.add(f"{source}:dropped_label:{name}")
        return None
    if target not in CLASSES:
        raise ValueError(f"class_map for {source} maps {raw!r} to unknown class {target!r}")
    return target


def _image_ext(data: bytes) -> str:
    """Pick a file extension from the image bytes (falls back to .jpg)."""
    from PIL import Image

    try:
        fmt = (Image.open(io.BytesIO(data)).format or "JPEG").lower()
    except Exception:
        return ".jpg"
    return {"jpeg": ".jpg", "png": ".png", "bmp": ".bmp", "webp": ".webp"}.get(fmt, ".jpg")


def read_hf_parquet(
    parquet_paths: Iterable[Path], source: str, class_map: dict, interim_dir: Path, stats: Stats
) -> Iterator[Record]:
    """Read a Hugging Face parquet export with columns image{bytes}, image_id, width, height,
    objects{bbox[[x, y, w, h]], category[str]} (COCO-style pixel boxes).

    Image bytes are written once to ``interim_dir/<source>/`` so later steps work with files.
    """
    import pyarrow.parquet as pq

    out_dir = Path(interim_dir) / source
    out_dir.mkdir(parents=True, exist_ok=True)
    for pth in parquet_paths:
        pf = pq.ParquetFile(pth)
        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                img = row.get("image") or {}
                data = img.get("bytes")
                if not data:
                    stats.add(f"{source}:missing_image_bytes")
                    continue
                src_id = str(row.get("image_id"))
                dst = out_dir / f"{src_id}{_image_ext(data)}"
                if not dst.exists():
                    dst.write_bytes(data)
                objs = row.get("objects") or {}
                boxes = []
                for bbox, cat in zip(objs.get("bbox") or [], objs.get("category") or []):
                    cls = _map_class(cat, class_map, stats, source)
                    if cls is None:
                        continue
                    x, y, w, h = map(float, bbox)
                    boxes.append(Box(cls, x, y, x + w, y + h))
                yield Record(source, src_id, dst, int(row.get("width") or 0), int(row.get("height") or 0), boxes)


def read_voc(root: Path, source: str, class_map: dict, stats: Stats) -> Iterator[Record]:
    """Read a Pascal VOC folder: every ``*.xml`` anywhere under ``root``; the image is looked up
    by the XML's <filename> (or the XML stem) in any folder under ``root``."""
    root = Path(root)
    images = {p.name: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS}
    by_stem = {p.stem: p for p in images.values()}
    for xml_path in sorted(root.rglob("*.xml")):
        try:
            tree = ET.parse(xml_path).getroot()
        except ET.ParseError:
            stats.add(f"{source}:bad_xml")
            continue
        fname = (tree.findtext("filename") or "").strip()
        img = images.get(fname) or by_stem.get(Path(fname).stem) or by_stem.get(xml_path.stem)
        if img is None:
            stats.add(f"{source}:xml_without_image")
            continue
        size = tree.find("size")
        w = int(float(size.findtext("width") or 0)) if size is not None else 0
        h = int(float(size.findtext("height") or 0)) if size is not None else 0
        boxes = []
        for obj in tree.iter("object"):
            cls = _map_class(obj.findtext("name") or "", class_map, stats, source)
            bb = obj.find("bndbox")
            if cls is None or bb is None:
                continue
            x1, y1, x2, y2 = (float(bb.findtext(k) or 0) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append(Box(cls, x1, y1, x2, y2))
        yield Record(source, xml_path.stem, img, w, h, boxes)


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def verify_image(rec: Record, stats: Stats, center_crop: float = 0.8) -> bool:
    """Open the image, fix width/height from the real pixels, compute md5 + two perceptual
    hashes (whole image and central crop). Returns False for unreadable images (they are dropped)."""
    import imagehash
    from PIL import Image

    try:
        data = Path(rec.image_path).read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            real_w, real_h = im.size
            rgb = im.convert("RGB")
            rec.phash = int(str(imagehash.phash(rgb)), 16)
            m = (1 - center_crop) / 2
            crop = rgb.crop((int(m * real_w), int(m * real_h), int((1 - m) * real_w), int((1 - m) * real_h)))
            rec.chash = int(str(imagehash.phash(crop)), 16)
    except Exception:
        stats.add("corrupt_image")
        return False
    if (rec.width, rec.height) != (real_w, real_h):
        if rec.width and rec.height:
            stats.add("size_mismatch_fixed")
            # Labels were made on the stated size; rescale them to the real pixels.
            sx, sy = real_w / rec.width, real_h / rec.height
            for b in rec.boxes:
                b.x1, b.x2, b.y1, b.y2 = b.x1 * sx, b.x2 * sx, b.y1 * sy, b.y2 * sy
        rec.width, rec.height = real_w, real_h
    rec.md5 = hashlib.md5(data).hexdigest()
    return True


def clean_boxes(rec: Record, min_box_px: float, max_outside_frac: float, stats: Stats) -> None:
    """Clip boxes to the image; drop degenerate ones and ones mostly outside the image."""
    kept = []
    W, H = rec.width, rec.height
    for b in rec.boxes:
        x1, x2 = sorted((b.x1, b.x2))
        y1, y2 = sorted((b.y1, b.y2))
        area = max(x2 - x1, 0) * max(y2 - y1, 0)
        cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        inside = max(cx2 - cx1, 0) * max(cy2 - cy1, 0)
        if area <= 0 or inside <= 0:
            stats.add("box_dropped_empty_or_outside")
            continue
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            if 1 - inside / area > max_outside_frac:
                stats.add("box_dropped_mostly_outside")
                continue
            stats.add("box_clipped")
        if (cx2 - cx1) < min_box_px or (cy2 - cy1) < min_box_px:
            stats.add("box_dropped_too_small")
            continue
        kept.append(Box(b.cls, cx1, cy1, cx2, cy2))
    # Exact duplicate boxes (same class, same coordinates) are a labelling slip.
    uniq, seen = [], set()
    for b in kept:
        k = (b.cls, round(b.x1, 1), round(b.y1, 1), round(b.x2, 1), round(b.y2, 1))
        if k in seen:
            stats.add("box_dropped_duplicate")
            continue
        seen.add(k)
        uniq.append(b)
    rec.boxes = uniq


# --------------------------------------------------------------------------------------
# Near-duplicate grouping (perceptual hash + pigeonhole banding, then union-find)
# --------------------------------------------------------------------------------------
def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _bands(h: int, n_bands: int, bits: int = 64) -> list[tuple[int, int]]:
    """Split a hash into n_bands contiguous bit ranges; returns (band_index, value)."""
    out, start = [], 0
    for i in range(n_bands):
        width = bits // n_bands + (1 if i < bits % n_bands else 0)
        out.append((i, (h >> start) & ((1 << width) - 1)))
        start += width
    return out


def near_duplicate_pairs(hashes: list[int], max_hamming: int) -> set[tuple[int, int]]:
    """All index pairs (i < j) whose hashes differ in <= max_hamming bits.

    Pigeonhole: if two 64-bit hashes differ in at most k bits, splitting them into k + 1 bands
    leaves at least one band identical. So we only compare hashes that share a band value,
    which is fast even for tens of thousands of images.
    """
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        for band in _bands(h, max_hamming + 1):
            buckets[band].append(i)
    pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for a_idx in range(len(members)):
            for b_idx in range(a_idx + 1, len(members)):
                i, j = members[a_idx], members[b_idx]
                if (i, j) in pairs:
                    continue
                if hamming(hashes[i], hashes[j]) <= max_hamming:
                    pairs.add((min(i, j), max(i, j)))
    return pairs


def all_duplicate_pairs(hash_sets: list[tuple[list[int], int]]) -> set[tuple[int, int]]:
    """Union of near-duplicate pairs over several (hashes, max_hamming) criteria."""
    pairs: set[tuple[int, int]] = set()
    for hashes, k in hash_sets:
        pairs |= near_duplicate_pairs(hashes, k)
    return pairs


def group_near_duplicates(hash_sets: list[tuple[list[int], int]]) -> list[int]:
    """Union-find over near-duplicate pairs; returns a group id per image (0..G-1).

    ``hash_sets`` is a list of (hashes, max_hamming): two images are duplicates if ANY
    criterion matches (e.g. whole-image pHash <= 8 or centre-crop pHash <= 6)."""
    n = len(hash_sets[0][0])
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in all_duplicate_pairs(hash_sets):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots: dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(n)]


def pick_group_representatives(
    records: list[Record], groups: list[int], source_order: list[str], stats: Stats
) -> list[int]:
    """Decide which members of each near-duplicate group to keep.

    * The same scene published by two sources (e.g. a resized re-upload) is kept only from the
      source listed first in the config, so it is not trained on twice.
    * Exact byte-identical copies are kept once (the copy with the most boxes).
    * Different-but-similar frames from one source are all kept; they stay in one split anyway.
    """
    rank = {s: i for i, s in enumerate(source_order)}
    best_src: dict[int, int] = {}
    for i, g in enumerate(groups):
        r = rank.get(records[i].source, len(rank))
        best_src[g] = min(best_src.get(g, r), r)
    best: dict[tuple[int, str], int] = {}
    for i, rec in enumerate(records):
        if rank.get(rec.source, len(rank)) != best_src[groups[i]]:
            stats.add("cross_source_duplicates_removed")
            continue
        k = (groups[i], rec.md5 or str(i))
        if k in best:
            stats.add("exact_duplicates_removed")
            if len(rec.boxes) <= len(records[best[k]].boxes):
                continue
        best[k] = i
    return sorted(best.values())


def cross_split_duplicates(hash_sets: list[tuple[list[int], int]], splits: list[str]) -> int:
    """Number of near-duplicate pairs that sit in different splits (must be 0)."""
    return sum(1 for i, j in all_duplicate_pairs(hash_sets) if splits[i] != splits[j])


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------
def split_groups(
    records: list[Record],
    groups: list[int],
    val_frac: float,
    test_frac: float,
    min_test_no_helmet: int,
    min_val_no_helmet: int,
    seed: int,
) -> list[str]:
    """Assign every image a split so that near-duplicate groups never straddle two splits.

    1. Shuffle groups (seeded), per source so each source is spread over all splits.
    2. Fill test, then val, up to their image fractions; the rest is train.
    3. If test / val has too few bare heads, move bare-head-rich groups from train into it.
    """
    rng = random.Random(seed)
    g_imgs: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        g_imgs[g].append(i)
    g_nh = {g: sum(records[i].counts()["no_helmet"] for i in idx) for g, idx in g_imgs.items()}
    g_src = {g: records[idx[0]].source for g, idx in g_imgs.items()}

    assign: dict[int, str] = {}
    by_src: dict[str, list[int]] = defaultdict(list)
    for g in sorted(g_imgs):
        by_src[g_src[g]].append(g)
    for src in sorted(by_src):
        gs = by_src[src]
        rng.shuffle(gs)
        total = sum(len(g_imgs[g]) for g in gs)
        n = {"test": 0, "val": 0}
        for g in gs:
            if n["test"] < test_frac * total:
                assign[g] = "test"
            elif n["val"] < val_frac * total:
                assign[g] = "val"
            else:
                assign[g] = "train"
            if assign[g] in n:
                n[assign[g]] += len(g_imgs[g])

    def top_up(split: str, minimum: int) -> None:
        have = sum(g_nh[g] for g, s in assign.items() if s == split)
        donors = sorted((g for g, s in assign.items() if s == "train" and g_nh[g] > 0),
                        key=lambda g: (-g_nh[g] / len(g_imgs[g]), g))
        for g in donors:
            if have >= minimum:
                break
            assign[g] = split
            have += g_nh[g]

    top_up("test", min_test_no_helmet)
    top_up("val", min_val_no_helmet)
    return [assign[g] for g in groups]


def limit_empty_images(records: list[Record], max_empty_frac: float, seed: int, stats: Stats) -> list[Record]:
    """Keep some label-free images (useful negatives) but not too many."""
    empty = [r for r in records if not r.boxes]
    labelled = [r for r in records if r.boxes]
    cap = int(max_empty_frac * len(records))
    if len(empty) > cap:
        rng = random.Random(seed)
        rng.shuffle(empty)
        stats.add("empty_images_dropped", len(empty) - cap)
        empty = empty[:cap]
    stats.add("empty_images_kept", len(empty))
    return labelled + empty


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------
def yolo_lines(rec: Record) -> list[str]:
    """YOLO label lines: class cx cy w h, all normalised to 0..1."""
    lines = []
    for b in rec.boxes:
        cx = (b.x1 + b.x2) / 2 / rec.width
        cy = (b.y1 + b.y2) / 2 / rec.height
        lines.append(f"{CLASSES.index(b.cls)} {cx:.6f} {cy:.6f} {b.w / rec.width:.6f} {b.h / rec.height:.6f}")
    return lines


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_yolo_dataset(records: list[Record], splits: list[str], groups: list[int], out_dir: Path) -> Path:
    """Write images/labels per split, data.yaml (absolute path) and manifest.csv."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for s in SPLITS:
        (out_dir / s / "images").mkdir(parents=True)
        (out_dir / s / "labels").mkdir(parents=True)
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "split", "source", "src_id", "group", "phash", "chash", "width", "height",
                     "n_person", "n_helmet", "n_no_helmet"])
        for rec, split, g in zip(records, splits, groups):
            name = rec.key + Path(rec.image_path).suffix.lower()
            _link_or_copy(Path(rec.image_path), out_dir / split / "images" / name)
            lines = yolo_lines(rec)
            (out_dir / split / "labels" / f"{rec.key}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            c = rec.counts()
            wr.writerow([name, split, rec.source, rec.src_id, g, f"{rec.phash:016x}", f"{rec.chash:016x}", rec.width, rec.height,
                         c["person"], c["helmet"], c["no_helmet"]])
    data_yaml = out_dir / "data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": str(out_dir.resolve()), "train": "train/images", "val": "val/images",
                        "test": "test/images", "names": dict(enumerate(CLASSES))}, f, sort_keys=False)
    return data_yaml


def read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse a YOLO label file into (cls, cx, cy, w, h) tuples."""
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) == 5:
                rows.append((int(p[0]), *map(float, p[1:])))
    return rows


def validate_yolo_dataset(out_dir: Path) -> dict:
    """Re-read the written dataset and check every label file: class ids, ranges, pairing."""
    out_dir = Path(out_dir)
    problems: Counter = Counter()
    counts = {s: Counter() for s in SPLITS}
    n_images = {}
    for s in SPLITS:
        imgs = {p.stem for p in (out_dir / s / "images").iterdir()}
        lbls = {p.stem for p in (out_dir / s / "labels").iterdir()}
        problems["image_without_label"] += len(imgs - lbls)
        problems["label_without_image"] += len(lbls - imgs)
        n_images[s] = len(imgs)
        for stem in lbls:
            rows = read_yolo_labels(out_dir / s / "labels" / f"{stem}.txt")
            if not rows:
                counts[s]["empty_label_files"] += 1
            for c, cx, cy, w, h in rows:
                if not 0 <= c < len(CLASSES):
                    problems["bad_class_id"] += 1
                    continue
                counts[s][CLASSES[c]] += 1
                if not (0 <= cx - w / 2 + 1e-6 and cx + w / 2 - 1e-6 <= 1 and 0 <= cy - h / 2 + 1e-6
                        and cy + h / 2 - 1e-6 <= 1 and w > 0 and h > 0):
                    problems["box_outside_image"] += 1
    return {"images": n_images, "instances": {s: dict(c) for s, c in counts.items()},
            "problems": {k: v for k, v in problems.items() if v}}


def write_report(out_dir: Path, report: dict) -> None:
    """report.json (machine-readable) + report.md (human-readable)."""
    out_dir = Path(out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    v = report["validation"]
    lines = ["# Prepared dataset report", "", "| split | images | person | helmet | no_helmet | empty |",
             "|---|---:|---:|---:|---:|---:|"]
    for s in SPLITS:
        c = v["instances"][s]
        lines.append(f"| {s} | {v['images'][s]} | {c.get('person', 0)} | {c.get('helmet', 0)} | "
                     f"{c.get('no_helmet', 0)} | {c.get('empty_label_files', 0)} |")
    lines += ["", "## Per source (images)", "", "| source | train | val | test |", "|---|---:|---:|---:|"]
    for src, per in sorted(report["per_source"].items()):
        lines.append(f"| {src} | {per.get('train', 0)} | {per.get('val', 0)} | {per.get('test', 0)} |")
    lines += ["", "## Checks", ""]
    for k, val in sorted(report["stats"].items()):
        lines.append(f"- {k}: {val}")
    lines += [f"- near-duplicate groups: {report['groups']['n_groups']} "
              f"(images in groups of 2+: {report['groups']['images_in_multi_groups']})",
              f"- cross-split near-duplicate pairs: {report['cross_split_duplicates']} (must be 0)",
              f"- validation problems: {v['problems'] or 'none'}", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Person pseudo-labels
# --------------------------------------------------------------------------------------
def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_person_boxes(
    rows: list[tuple[int, float, float, float, float]],
    detections: list[tuple[float, float, float, float]],
    iou_thr: float = 0.5,
) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """Add detected person boxes to YOLO label rows where no labelled person overlaps them.

    ``rows`` are (cls, cx, cy, w, h) normalised YOLO rows; ``detections`` are normalised
    (x1, y1, x2, y2) person boxes from a COCO detector. Human-made person boxes always win.
    Returns the new rows and how many boxes were added.
    """
    person = CLASSES.index("person")
    existing = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                for c, cx, cy, w, h in rows if c == person]
    out, added = list(rows), 0
    for d in detections:
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in d)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        if any(box_iou((x1, y1, x2, y2), e) > iou_thr for e in existing):
            continue
        existing.append((x1, y1, x2, y2))
        out.append((person, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        added += 1
    return out, added


def format_yolo_rows(rows: list[tuple[int, float, float, float, float]]) -> str:
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in rows]
    return "\n".join(lines) + ("\n" if lines else "")
