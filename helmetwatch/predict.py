"""Check one or more images from the command line.

    python -m helmetwatch.predict path/to/image.jpg [more.jpg ...]
    python -m helmetwatch.predict image.jpg --weights path/to/best.pt --json

Prints, per image, the verdict and one line per worker (status, confidence, where it was found).
Exit code: 0 = all images SAFE / NO WORKERS FOUND, 1 = at least one UNSAFE or CHECK NEEDED,
2 = an error (so the command can be used in scripts).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from helmetwatch.core import CHECK, UNSAFE, Analysis
from helmetwatch.detector import Detector, ModelNotConfigured, Timing, load_image


def format_result(name: str, a: Analysis, timing: Timing) -> str:
    c = a.counts
    lines = [f"{name}: {a.verdict}   ({len(a.workers)} workers: {c['HELMET']} helmet, {c['NO HELMET']} no helmet, "
             f"{c['UNKNOWN']} unknown)   {timing.total_ms:.0f} ms"]
    for w in a.workers:
        conf = f"{w.head_conf:.2f}" if w.head_conf is not None else "  - "
        where = w.source + (f", {w.reason}" if w.reason else "")
        box = w.person_box or w.head_box
        lines.append(f"  #{w.id:<3d} {w.status:10s} conf {conf}  at x={box[0]:.0f},y={box[1]:.0f}  ({where})")
    if a.loose_helmets:
        lines.append(f"  ({len(a.loose_helmets)} helmet(s) not on anyone's head were ignored)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m helmetwatch.predict", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files")
    ap.add_argument("--weights", help="model file (default: LOCAL_MODEL_PATH or HF_MODEL_REPO from .env)")
    ap.add_argument("--config", help="thresholds YAML (default: configs/thresholds.yaml)")
    ap.add_argument("--device", help="cpu (default) or a GPU index")
    ap.add_argument("--no-second-look", action="store_true", help="skip the zoomed re-check of head-less bodies")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    a = ap.parse_args(argv)

    try:
        det = Detector(a.weights, device=a.device, config=a.config)
    except (ModelNotConfigured, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if det.missing:
        print(f"note: {det.weights.name} has no {', '.join(det.missing)} class - results will be partial",
              file=sys.stderr)

    out, flagged = [], False
    for path in a.images:
        try:
            img = load_image(path)
        except Exception as e:  # unreadable file: report and keep going
            print(f"error: cannot read {path}: {e}", file=sys.stderr)
            flagged = True
            continue
        result, timing = det.analyse(img, second_look=not a.no_second_look)
        flagged |= result.verdict in (UNSAFE, CHECK)
        if a.json:
            out.append({"image": str(path), **result.to_dict(), "timing_ms": vars(timing)})
        else:
            print(format_result(Path(path).name, result, timing))
    if a.json:
        print(json.dumps({"model": det.weights.name, "thresholds_from": det.thresholds.source,
                          "class_thresholds": det.thresholds.class_thresholds, "results": out}, indent=2))
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
