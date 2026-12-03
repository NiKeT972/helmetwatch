"""Add `person` (whole-body) boxes to the prepared dataset with a COCO-pretrained YOLO model.

Why: public helmet datasets label heads carefully but people only rarely (Hard Hat Workers has
~600 person boxes for ~7k images). Training the `person` class on such sparse labels would teach
the model that most people are background. A COCO detector is already very good at people, so we
use it to fill the gaps. Human-made person boxes are always kept; a detected box is added only
where no labelled person overlaps it (IoU <= 0.5).

Run once after scripts/prepare_data.py. On a GPU (Kaggle) the whole dataset takes a few minutes;
on a laptop CPU use --splits test or --limit for a trial.

    python scripts/pseudo_label_persons.py --model yolo26m.pt --conf 0.40
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch.data_prep import (  # noqa: E402
    CLASSES, IMG_EXTS, SPLITS, format_yolo_rows, merge_person_boxes, read_yolo_labels)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo"), help="prepared YOLO dataset folder")
    ap.add_argument("--model", default="yolo26m.pt", help="COCO-pretrained detector (downloaded by Ultralytics)")
    ap.add_argument("--conf", type=float, default=0.40, help="min confidence for a detected person")
    ap.add_argument("--iou", type=float, default=0.5, help="skip a detection overlapping a labelled person above this")
    ap.add_argument("--imgsz", type=int, default=640, help="source images are ~500 px wide, so 640 keeps full detail")
    ap.add_argument("--min-height", type=float, default=0.03, help="ignore people shorter than this share of the image")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: auto)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="max images per split (trial runs)")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = Path(args.data)
    # The report doubles as a marker: a split listed there is never labelled twice.
    marker = data / "pseudo_persons.json"
    report = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {"splits": {}}
    report.update({"model": args.model, "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
                   "min_height": args.min_height})
    todo = [s for s in args.splits if s not in report["splits"]]
    for s in set(args.splits) - set(todo):
        print(f"  {s}: already pseudo-labelled - skipped (re-run prepare_data.py to start clean)")
    if not todo:
        return 0

    model = YOLO(args.model)
    person_id = CLASSES.index("person")
    t0 = time.time()
    for split in todo:
        imgs = sorted(p for p in (data / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
        if args.limit:
            imgs = imgs[: args.limit]
        before = added = 0
        for start in range(0, len(imgs), args.batch):
            chunk = imgs[start:start + args.batch]
            results = model.predict([str(p) for p in chunk], imgsz=args.imgsz, conf=args.conf, classes=[0],
                                    device=args.device, verbose=False)
            for img, res in zip(chunk, results):
                lbl = data / split / "labels" / f"{img.stem}.txt"
                rows = read_yolo_labels(lbl)
                before += sum(1 for r in rows if r[0] == person_id)
                dets = [tuple(b) for b in res.boxes.xyxyn.cpu().numpy().tolist()]
                dets = [d for d in dets if d[3] - d[1] >= args.min_height]
                rows, n = merge_person_boxes(rows, dets, args.iou)
                added += n
                lbl.write_text(format_yolo_rows(rows), encoding="utf-8")
            print(f"  {split}: {min(start + args.batch, len(imgs))}/{len(imgs)}", end="\r")
        report["splits"][split] = {"images": len(imgs), "persons_labelled": before, "persons_added": added,
                                   "complete": args.limit is None}
        marker.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  {split}: {len(imgs)} images, labelled persons {before}, added {added}        ")
    report["seconds_last_run"] = round(time.time() - t0, 1)
    marker.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
