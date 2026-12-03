"""Convert the downloaded datasets into one clean YOLO dataset with three classes.

Usage:
    python scripts/prepare_data.py                       # uses configs/data.yaml
    python scripts/prepare_data.py --limit 500           # quick trial on the first 500 images per source

Steps and checks (all counts end up in data/yolo/report.md):
  1. read every enabled source and map its labels to person / helmet / no_helmet
  2. open every image (drop corrupt ones, fix wrong stated sizes), md5 + perceptual hash
  3. clip boxes to the image, drop tiny / mostly-outside / duplicate boxes
  4. cap the share of images with no labels
  5. group near-duplicate images (pHash) and keep a scene only once across sources
  6. group-aware train/val/test split; test and val get at least N bare heads
  7. write YOLO files + data.yaml + manifest.csv, re-read and validate them,
     and assert that no near-duplicate pair crosses a split boundary
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch import data_prep as dp  # noqa: E402


def collect(cfg: dict, raw_dir: Path, interim_dir: Path, stats: dp.Stats, limit: int | None) -> list[dp.Record]:
    records: list[dp.Record] = []
    for name, src in cfg["sources"].items():
        if not src.get("enabled"):
            continue
        if src["type"] == "hf_parquet":
            paths = [raw_dir / name / f for f in src["files"]]
            missing = [p for p in paths if not p.exists()]
            if missing:
                raise SystemExit(f"{name}: missing {missing[0]} - run scripts/download_data.py first")
            it = dp.read_hf_parquet(paths, name, src["class_map"], interim_dir, stats)
        elif src["type"] == "voc":
            it = dp.read_voc(ROOT / src["path"], name, src["class_map"], stats)
        else:
            raise SystemExit(f"unknown source type {src['type']!r}")
        n = 0
        for rec in it:
            records.append(rec)
            n += 1
            if limit and n >= limit:
                break
        stats.add(f"{name}:images_read", n)
        print(f"  read {n} images from {name}")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=None, help="output folder (default: output_dir in config)")
    ap.add_argument("--limit", type=int, default=None, help="max images per source (for a quick trial)")
    args = ap.parse_args()

    t0 = time.time()
    cfg = dp.load_config(args.config)
    chk, ded, spl = cfg["checks"], cfg["dedup"], cfg["split"]
    out_dir = Path(args.out or ROOT / cfg["output_dir"])
    interim_dir = ROOT / cfg["interim_dir"]
    stats = dp.Stats()

    print("1/7 reading sources")
    records = collect(cfg, Path(args.raw_dir), interim_dir, stats, args.limit)
    if not records:
        raise SystemExit("no images read - are any sources enabled and downloaded?")

    print("2/7 verifying images + hashing")
    records = [r for r in records if dp.verify_image(r, stats, ded["center_crop"])]

    print("3/7 cleaning boxes")
    for r in records:
        dp.clean_boxes(r, chk["min_box_px"], chk["max_outside_frac"], stats)

    print("4/7 limiting label-free images")
    records = dp.limit_empty_images(records, chk["max_empty_frac"], spl["seed"], stats)

    print("5/7 grouping near-duplicates")
    def hash_sets(recs: list[dp.Record]) -> list[tuple[list[int], int]]:
        return [([r.phash for r in recs], ded["phash_max_hamming"]),
                ([r.chash for r in recs], ded["center_max_hamming"])]

    groups = dp.group_near_duplicates(hash_sets(records))
    keep = dp.pick_group_representatives(records, groups, list(cfg["sources"]), stats)
    records = [records[i] for i in keep]
    groups = dp.group_near_duplicates(hash_sets(records))
    sizes = Counter(groups)

    print("6/7 splitting")
    splits = dp.split_groups(records, groups, spl["val_frac"], spl["test_frac"],
                             spl["min_test_no_helmet"], spl["min_val_no_helmet"], spl["seed"])
    leaks = dp.cross_split_duplicates(hash_sets(records), splits)

    print("7/7 writing + validating")
    data_yaml = dp.write_yolo_dataset(records, splits, groups, out_dir)
    validation = dp.validate_yolo_dataset(out_dir)
    per_source: dict[str, Counter] = defaultdict(Counter)
    for r, s in zip(records, splits):
        per_source[r.source][s] += 1

    report = {
        "config": cfg,
        "stats": dict(sorted(stats.c.items())),
        "groups": {"n_groups": len(sizes), "images_in_multi_groups": sum(n for n in sizes.values() if n > 1),
                   "largest_group": max(sizes.values())},
        "cross_split_duplicates": leaks,
        "per_source": {k: dict(v) for k, v in per_source.items()},
        "validation": validation,
        "seconds": round(time.time() - t0, 1),
    }
    dp.write_report(out_dir, report)
    print((out_dir / "report.md").read_text(encoding="utf-8"))
    print(f"data.yaml: {data_yaml}")

    # Hard failures: anything that would make the evaluation untrustworthy.
    errors = []
    if leaks:
        errors.append(f"{leaks} near-duplicate pairs cross splits")
    if validation["problems"]:
        errors.append(f"label problems: {validation['problems']}")
    test_nh = validation["instances"]["test"].get("no_helmet", 0)
    if test_nh < spl["min_test_no_helmet"] and not args.limit:
        errors.append(f"test has only {test_nh} no_helmet instances (< {spl['min_test_no_helmet']})")
    for e in errors:
        print("ERROR:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
