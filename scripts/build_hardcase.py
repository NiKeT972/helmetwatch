"""Build the tagged hard-case set: a 50-100 image subset of the TEST split, tagged by difficulty.

Usage:
    python scripts/build_hardcase.py --review   # 1) write review sheets for tagging by eye
    python scripts/build_hardcase.py            # 2) select + materialise data/hardcase/
    python scripts/build_hardcase.py --from-csv data/hardcase/hardcase.csv
                                                # rebuild exactly the committed selection

Tags found automatically from labels / pixels:
    tiny_heads  a head shorter than 4.5 % of the image height (the smallest ~5 % of test images)
    crowd       10 or more labelled heads
    low_light   mean brightness below 70 / 255
    mixed       helmets and bare heads in the same image
    odd_pose    a labelled head outside the top band of every person box (bending, climbing, arms
                raised, body hidden) - the cases where head-to-body linking is hardest
                (needs person boxes, i.e. run scripts/pseudo_label_persons.py first)
Tags confirmed by eye (listed in data/hardcase/manual_tags.csv, committed):
    back_of_head         heads seen from behind
    non_helmet_headwear  caps, hoods, turbans, scarves labelled as bare heads
    helmet_off_head      a helmet that is carried / on the floor / on a rack (none found in the
                         current test split; add your own images here)

Output (only the CSVs are committed; images are rebuilt from data/yolo/test):
    data/hardcase/hardcase.csv            file, tags (';'-separated), origin
    data/hardcase/images/, labels/        copies of the selected test images + labels
    data/hardcase/data.yaml               whole set (Ultralytics val)
    data/hardcase/data_<tag>.yaml         one per tag (image list per tag) for per-tag metrics
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageStat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch.data_prep import CLASSES, read_yolo_labels  # noqa: E402

AUTO_TAGS = ["tiny_heads", "crowd", "low_light", "mixed", "odd_pose"]
MANUAL_TAGS = ["back_of_head", "non_helmet_headwear", "helmet_off_head"]
PERSON, HELMET, NO_HELMET = (CLASSES.index(c) for c in ("person", "helmet", "no_helmet"))


def auto_tags(img_path: Path, rows: list[tuple], tiny: float, crowd: int, dark: float) -> set[str]:
    heads = [r for r in rows if r[0] in (HELMET, NO_HELMET)]
    tags = set()
    if heads and min(r[4] for r in heads) < tiny:
        tags.add("tiny_heads")
    if len(heads) >= crowd:
        tags.add("crowd")
    if any(r[0] == HELMET for r in heads) and any(r[0] == NO_HELMET for r in heads):
        tags.add("mixed")
    if off_head_candidates(rows, classes=(HELMET, NO_HELMET)):
        tags.add("odd_pose")
    with Image.open(img_path) as im:
        if ImageStat.Stat(im.convert("L")).mean[0] < dark:
            tags.add("low_light")
    return tags


def off_head_candidates(rows: list[tuple], classes: tuple = (HELMET,)) -> list[tuple]:
    """Heads (of the given classes) whose centre is not in the head zone (top 45 %) of any
    person box. Only meaningful when the image has person boxes."""
    persons = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for c, cx, cy, w, h in rows if c == PERSON]
    out = []
    for c, cx, cy, w, h in rows:
        if c not in classes or not persons:
            continue
        on_head = any(x1 <= cx <= x2 and y1 - 0.15 * (y2 - y1) <= cy <= y1 + 0.45 * (y2 - y1)
                      for x1, y1, x2, y2 in persons)
        if not on_head:
            out.append((c, cx, cy, w, h))
    return out


def write_review_sheets(test_dir: Path, review_dir: Path, min_head_px: int) -> None:
    """Contact sheets to tag by eye: bare-head crops (headwear / back of head) and
    images with a helmet that is not on a person's head (carried / floor)."""
    review_dir.mkdir(parents=True, exist_ok=True)
    crops, off_head = [], []
    for lbl in sorted((test_dir / "labels").glob("*.txt")):
        rows = read_yolo_labels(lbl)
        img = next((test_dir / "images").glob(lbl.stem + ".*"), None)
        if img is None:
            continue
        with Image.open(img) as im:
            W, H = im.size
            for k, (c, cx, cy, w, h) in enumerate(rows):
                if c == NO_HELMET and h * H >= min_head_px:
                    pad = 0.4
                    box = (int((cx - w / 2 - pad * w) * W), int((cy - h / 2 - pad * h) * H),
                           int((cx + w / 2 + pad * w) * W), int((cy + h / 2 + pad * h) * H))
                    crops.append((lbl.stem, k, im.convert("RGB").crop(box)))
        if off_head_candidates(rows):
            off_head.append((img, rows))

    # Sheet type 1: bare-head crops, 8 x 6 grid, each cell labelled with its index.
    cell, per = 128, 48
    index_rows = []
    for s in range(0, len(crops), per):
        sheet = Image.new("RGB", (cell * 8, (cell + 14) * 6), "white")
        d = ImageDraw.Draw(sheet)
        for n, (stem, k, crop) in enumerate(crops[s:s + per]):
            crop.thumbnail((cell, cell))
            x, y = (n % 8) * cell, (n // 8) * (cell + 14)
            sheet.paste(crop, (x, y))
            d.text((x + 2, y + cell), f"{s + n}", fill="black")
            index_rows.append([s + n, stem, k])
        sheet.save(review_dir / f"heads_{s // per:02d}.jpg", quality=90)
    with open(review_dir / "heads_index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["idx", "file_stem", "box"], *index_rows])

    # Sheet type 2: whole images with the off-head helmet boxes drawn in red, 4 x 3 grid.
    cw, ch, per = 320, 240, 12
    idx2 = []
    for s in range(0, len(off_head), per):
        sheet = Image.new("RGB", (cw * 4, (ch + 14) * 3), "white")
        d = ImageDraw.Draw(sheet)
        for n, (img, rows) in enumerate(off_head[s:s + per]):
            with Image.open(img) as im:
                im = im.convert("RGB")
                W, H = im.size
                dd = ImageDraw.Draw(im)
                for c, cx, cy, w, h in rows:
                    if c == PERSON:
                        dd.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
                                     outline=(255, 160, 0), width=2)
                for c, cx, cy, w, h in off_head_candidates(rows):
                    dd.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
                                 outline=(255, 0, 0), width=3)
                im.thumbnail((cw, ch))
                x, y = (n % 4) * cw, (n // 4) * (ch + 14)
                sheet.paste(im, (x, y))
                d.text((x + 2, y + ch), f"{s + n} {img.stem}", fill="black")
                idx2.append([s + n, img.stem])
        sheet.save(review_dir / f"offhead_{s // per:02d}.jpg", quality=90)
    with open(review_dir / "offhead_index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["idx", "file_stem"], *idx2])
    print(f"review sheets in {review_dir}: {len(crops)} bare-head crops, {len(off_head)} off-head helmet images")


def read_selection(csv_path: Path, test_dir: Path) -> tuple[dict[str, set[str]], set[str]]:
    """Read a committed hardcase.csv. Files missing from the test split are skipped with a warning."""
    chosen, manual = {}, set()
    for row in csv.DictReader(open(csv_path, encoding="utf-8")):
        if not (test_dir / "images" / row["file"]).exists():
            print(f"warning: {row['file']} is not in {test_dir} - skipped")
            continue
        chosen[row["file"]] = set(filter(None, row["tags"].split(";")))
        if row.get("origin") == "manual":
            manual.add(row["file"])
    return chosen, manual


def materialise(chosen: dict[str, set[str]], manual, test_dir: Path, out: Path, write_csv: bool = True) -> None:
    """Copy the chosen test images + labels, write the per-tag data yamls and (unless the selection
    was read from a CSV) hardcase.csv."""
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True)
    per_tag: dict[str, list[str]] = defaultdict(list)
    rows = []
    for name in sorted(chosen):
        shutil.copy2(test_dir / "images" / name, out / "images" / name)
        stem = Path(name).stem
        shutil.copy2(test_dir / "labels" / f"{stem}.txt", out / "labels" / f"{stem}.txt")
        rows.append([name, ";".join(sorted(chosen[name])), "manual" if name in manual else "auto"])
        for t in chosen[name]:
            per_tag[t].append(str((out / "images" / name).resolve()))
    if write_csv:
        with open(out / "hardcase.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["file", "tags", "origin"], *rows])
    names = dict(enumerate(CLASSES))
    yaml.safe_dump({"path": str(out.resolve()), "train": "images", "val": "images", "names": names},
                   open(out / "data.yaml", "w"), sort_keys=False)
    for t, files in per_tag.items():
        (out / f"tag_{t}.txt").write_text("\n".join(sorted(files)) + "\n", encoding="utf-8")
        yaml.safe_dump({"path": str(out.resolve()), "train": f"tag_{t}.txt", "val": f"tag_{t}.txt", "names": names},
                       open(out / f"data_{t}.yaml", "w"), sort_keys=False)

    counts = Counter(t for ts in chosen.values() for t in ts)
    print(f"hard-case set: {len(chosen)} images")
    for t in AUTO_TAGS + MANUAL_TAGS:
        print(f"  {t:20s} {counts.get(t, 0)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo"))
    ap.add_argument("--out", default=str(ROOT / "data" / "hardcase"))
    ap.add_argument("--review", action="store_true", help="only write review sheets for manual tagging")
    ap.add_argument("--per-tag", type=int, default=18, help="max auto-selected images per automatic tag")
    ap.add_argument("--max-total", type=int, default=100)
    ap.add_argument("--tiny", type=float, default=0.045, help="head height / image height for tiny_heads (smallest ~5%% of test images)")
    ap.add_argument("--crowd", type=int, default=10, help="min heads for crowd")
    ap.add_argument("--dark", type=float, default=70.0, help="mean brightness (0-255) below which low_light")
    ap.add_argument("--min-head-px", type=int, default=28, help="smallest bare head shown on review sheets")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from-csv", default=None,
                    help="materialise the files and tags listed in this hardcase.csv instead of selecting again")
    args = ap.parse_args()

    test_dir, out = Path(args.data) / "test", Path(args.out)
    if args.review:
        write_review_sheets(test_dir, out / "review", args.min_head_px)
        return 0

    if args.from_csv:
        chosen, manual = read_selection(Path(args.from_csv), test_dir)
        materialise(chosen, manual, test_dir, out, write_csv=False)
        return 0

    # 1. automatic tags for every test image
    tags: dict[str, set[str]] = {}
    for lbl in sorted((test_dir / "labels").glob("*.txt")):
        img = next((test_dir / "images").glob(lbl.stem + ".*"), None)
        if img is not None:
            tags[img.name] = auto_tags(img, read_yolo_labels(lbl), args.tiny, args.crowd, args.dark)

    # 2. manual tags (hand-checked), committed in the repo
    manual: dict[str, set[str]] = defaultdict(set)
    manual_csv = out / "manual_tags.csv"
    if manual_csv.exists():
        for row in csv.DictReader(open(manual_csv, encoding="utf-8")):
            if row["file"] not in tags:
                print(f"warning: {row['file']} from manual_tags.csv is not in the test split - skipped")
                continue
            if row["tag"] not in MANUAL_TAGS:
                raise SystemExit(f"unknown manual tag {row['tag']!r} (allowed: {MANUAL_TAGS})")
            manual[row["file"]].add(row["tag"])

    # 3. selection: all manual images, then up to --per-tag images per automatic tag,
    #    preferring images that carry several tags (seeded, so the result is reproducible)
    rng = random.Random(args.seed)
    chosen: dict[str, set[str]] = {f: set(t) | tags[f] for f, t in manual.items()}
    for tag in AUTO_TAGS:
        have = sum(1 for t in chosen.values() if tag in t)
        pool = [f for f, t in tags.items() if tag in t and f not in chosen]
        rng.shuffle(pool)
        pool.sort(key=lambda f: -len(tags[f]))
        for f in pool[: max(0, args.per_tag - have)]:
            if len(chosen) >= args.max_total:
                break
            chosen[f] = set(tags[f])

    materialise(chosen, manual, test_dir, out)
    available = Counter(t for ts in tags.values() for t in ts)
    print("available in test (auto tags):", dict(available))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
