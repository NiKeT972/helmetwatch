"""Turn a folder of CCTV-style images (no labels) into a small labelled set for HelmetWatch.

    python scripts/prepare_cctv.py propose --src <folder of images> --work data/cctv
    #  -> review sheets in data/cctv/review/; fill in data/cctv/decisions.csv by eye
    python scripts/prepare_cctv.py build --work data/cctv
    #  -> data/cctv/helmetwatch_cctv.zip  (upload as a private Kaggle dataset)

Why: the public training photos are mostly close-ups, while the app looks at wide CCTV views with
small, distant workers. A few hand-checked CCTV scenes, kept apart from the public data, (1) give a
"CCTV domain" test score and (2) add CCTV-looking training images.

How the labels are made:
  1. near-duplicate images are grouped into scenes (same perceptual-hash rule as the main data);
     one image per scene is kept, so a scene can never be in both train and test;
  2. a COCO pose model finds every person (box) and its face / shoulder keypoints; a head box
     (including a helmet) is derived from those keypoints;
  3. every detection is shown on a review sheet and labelled BY EYE in decisions.csv:
     helmet / no_helmet; ignore = a real person too small or hidden to judge (the region is
     filled with grey in train AND test, so it is neither a positive nor "background");
     false = not a person (removed). An image where a visible worker was missed is set to
     drop (a worker without a label would teach the model that people are background);
  4. scenes are split train / test (seeded; test keeps several bare heads);
  5. every train image gets extra CCTV-style variants (blur, low resolution, JPEG artefacts,
     sensor noise, dusk/night, greyscale IR look, zoomed crops). Test images are never altered.

The images themselves are never committed to git (data/cctv/ is gitignored).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helmetwatch.data_prep import CLASSES, IMG_EXTS, group_near_duplicates  # noqa: E402
from helmetwatch.geometry import iou_matrix  # noqa: E402

PERSON, HELMET, NO_HELMET = (CLASSES.index(c) for c in ("person", "helmet", "no_helmet"))
DECISIONS = ("helmet", "no_helmet", "ignore", "false")
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH = range(7)


# --------------------------------------------------------------------------- geometry (unit-tested)

def head_box_from_keypoints(person: tuple[float, float, float, float], kpts: np.ndarray,
                            conf: float = 0.3) -> tuple[tuple[float, float, float, float], str]:
    """Head box (helmet included) for one person from COCO keypoints (17, 3: x, y, conf).

    Scale: median of the available estimates - ear-to-ear distance, 0.45 x shoulder width, and
    person height / 7 for a full-body box. Position: centred on the face points (or above the
    shoulder midpoint for a back view); the top snaps to the person box top when close, since a
    standing person's box starts at the top of the helmet."""
    x1, y1, x2, y2 = person
    pw, ph = x2 - x1, y2 - y1
    k = np.asarray(kpts, dtype=float).reshape(-1, 3)
    vis = k[:, 2] >= conf
    sizes = []
    if vis[L_EAR] and vis[R_EAR]:
        sizes.append(1.1 * abs(k[L_EAR, 0] - k[R_EAR, 0]))
    if vis[L_SH] and vis[R_SH]:
        sizes.append(0.45 * float(np.hypot(*(k[L_SH, :2] - k[R_SH, :2]))))
    if ph / max(pw, 1e-6) > 1.6:
        sizes.append(ph / 7.0)
    sizes = [s for s in sizes if s > 1]
    s = float(np.median(sizes)) if sizes else max(min(pw, ph) * 0.5, 2.0)
    s = min(s, pw * 0.9) if pw > 0 else s

    face = [i for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if vis[i]]
    shoulders = [i for i in (L_SH, R_SH) if vis[i]]
    if face:  # eye / ear level: the crown (helmet top) is ~0.95 s above, the chin ~0.55 s below
        cx, fy = k[face, 0].mean(), k[face, 1].mean()
        top, bottom, method = fy - 0.95 * s, fy + 0.55 * s, "face"
    elif shoulders:  # back view: chin just above the shoulder line
        cx, sy = k[shoulders, 0].mean(), k[shoulders, 1].mean()
        bottom = sy - 0.1 * s
        top, method = bottom - 1.5 * s, "shoulders"
    else:
        cx, top, method = (x1 + x2) / 2, y1, "box"
        bottom = top + 1.4 * s
    if abs(top - y1) < 0.8 * s:  # a standing person's box starts at the helmet / hair top
        top = y1
    bottom = max(bottom, top + 0.9 * s)
    w = 1.15 * s
    hx1, hx2 = max(cx - w / 2, x1 - 0.1 * pw), min(cx + w / 2, x2 + 0.1 * pw)
    return (float(hx1), float(top), float(hx2), float(bottom)), method


def mask_regions(im: Image.Image, regions: list, keep: list) -> Image.Image:
    """Fill each region (slightly enlarged) with the image's mean colour, then paste back the
    labelled boxes in ``keep`` so an overlapping labelled worker stays visible."""
    if not regions:
        return im
    out = im.copy()
    fill = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
    d = ImageDraw.Draw(out)
    for x1, y1, x2, y2 in regions:
        px, py = 0.08 * (x2 - x1), 0.05 * (y2 - y1)
        d.rectangle((x1 - px, y1 - py, x2 + px, y2 + py), fill=fill)
    for c, b in keep:
        if c == PERSON:
            box = tuple(int(round(v)) for v in b)
            out.paste(im.crop(box), box[:2])
    return out


def to_yolo(box, cls: int, w: int, h: int) -> str:
    x1, y1, x2, y2 = (max(0.0, min(float(v), lim)) for v, lim in zip(box, (w, h, w, h)))
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


# --------------------------------------------------------------------------- CCTV-style variants

def cctv_variants(im: Image.Image, boxes: list[tuple[int, tuple]], rng: random.Random, n: int):
    """Yield n (image, boxes) variants. Photometric changes keep the boxes; a zoomed crop moves
    them (boxes cut by the crop are kept only if >= 60 % stays inside, otherwise the crop is retried)."""
    kinds = ["blur", "lowres", "jpeg", "noise", "dusk", "ir", "zoom", "zoom"]
    for i in range(n):
        kind = kinds[i % len(kinds)] if i < len(kinds) else rng.choice(kinds)
        out, bx = im.copy(), list(boxes)
        if kind == "blur":
            out = out.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 2.2)))
        elif kind == "lowres":
            f = rng.uniform(0.3, 0.5)
            out = out.resize((int(im.width * f), int(im.height * f)), Image.BILINEAR).resize(im.size, Image.BILINEAR)
        elif kind == "noise":
            a = np.asarray(out, dtype=np.float32)
            a += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(8, 16), a.shape)
            out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        elif kind == "dusk":
            out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.35, 0.55))
            out = ImageEnhance.Color(out).enhance(0.6)
        elif kind == "ir":
            out = ImageOps.autocontrast(ImageOps.grayscale(out)).convert("RGB")
        elif kind == "zoom":
            crop = _zoom_crop(im, boxes, rng)
            if crop is None:
                out = out.filter(ImageFilter.GaussianBlur(1.2))
                kind = "blur"
            else:
                (cx1, cy1, cx2, cy2), bx = crop
                out = im.crop((cx1, cy1, cx2, cy2)).resize(im.size, Image.BICUBIC)
        yield out, bx, kind


def _zoom_crop(im: Image.Image, boxes, rng: random.Random, tries: int = 20):
    W, H = im.size
    for _ in range(tries):
        f = rng.uniform(0.55, 0.8)
        cw, ch = int(W * f), int(H * f)
        cx1, cy1 = rng.randint(0, W - cw), rng.randint(0, H - ch)
        cx2, cy2 = cx1 + cw, cy1 + ch
        out, ok = [], True
        for c, (x1, y1, x2, y2) in boxes:
            ix1, iy1, ix2, iy2 = max(x1, cx1), max(y1, cy1), min(x2, cx2), min(y2, cy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area = (x2 - x1) * (y2 - y1)
            if inter == 0:
                continue
            if inter < 0.6 * area:
                ok = False
                break
            sx, sy = W / cw, H / ch
            out.append((c, ((ix1 - cx1) * sx, (iy1 - cy1) * sy, (ix2 - cx1) * sx, (iy2 - cy1) * sy)))
        if ok and any(c != PERSON for c, _ in out):
            return (cx1, cy1, cx2, cy2), out
    return None


# --------------------------------------------------------------------------- propose

def scenes(paths: list[Path]) -> list[list[int]]:
    import imagehash
    ph, chs = [], []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        ph.append(int(str(imagehash.phash(im)), 16))
        chs.append(int(str(imagehash.phash(im.crop((int(.1 * w), int(.1 * h), int(.9 * w), int(.9 * h))))), 16))
    g = group_near_duplicates([(ph, 10), (chs, 8)])
    out: dict[int, list[int]] = {}
    for i, k in enumerate(g):
        out.setdefault(k, []).append(i)
    return list(out.values())


def propose(src: Path, work: Path, model: str, conf: float, imgsz: int,
            det_model: str = "yolo26m.pt", det_imgsz: int = 2560) -> None:
    from ultralytics import YOLO

    paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    groups = scenes(paths)
    img_dir = work / "images"
    shutil.rmtree(img_dir, ignore_errors=True)
    img_dir.mkdir(parents=True)
    reps = []
    for n, members in enumerate(sorted(groups, key=min)):
        best = max(members, key=lambda i: Image.open(paths[i]).size[0] * Image.open(paths[i]).size[1])
        name = f"cctv_{n:02d}.jpg"
        Image.open(paths[best]).convert("RGB").save(img_dir / name, quality=92)
        reps.append({"image": name, "source_files": [paths[i].name for i in members]})
    print(f"{len(paths)} images -> {len(reps)} scenes")

    pose, det = YOLO(model), YOLO(det_model)
    heads = []
    for rep in reps:
        r = pose.predict(str(img_dir / rep["image"]), conf=conf, imgsz=imgsz, verbose=False)[0]
        rep["persons"] = []
        for b, kp in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            hb, method = head_box_from_keypoints(tuple(b), kp)
            hid = len(heads)
            heads.append({"id": hid, "image": rep["image"], "head": [round(v, 1) for v in hb], "method": method})
            rep["persons"].append({"box": [round(float(v), 1) for v in b], "head_id": hid,
                                   "head": [round(v, 1) for v in hb], "method": method})
        # second pass: small people the pose model missed (plain person detector, upscaled)
        found = np.array([p["box"] for p in rep["persons"]]).reshape(-1, 4)
        d = det.predict(str(img_dir / rep["image"]), conf=conf, imgsz=det_imgsz, classes=[0], verbose=False)[0]
        for b in d.boxes.xyxy.cpu().numpy():
            if len(found) and iou_matrix([b], found).max() > 0.4:
                continue
            hb, method = head_box_from_keypoints(tuple(b), np.zeros((17, 3)))
            hid = len(heads)
            heads.append({"id": hid, "image": rep["image"], "head": [round(v, 1) for v in hb], "method": "detector"})
            rep["persons"].append({"box": [round(float(v), 1) for v in b], "head_id": hid,
                                   "head": [round(v, 1) for v in hb], "method": "detector"})
    (work / "proposals.json").write_text(json.dumps({"model": model, "conf": conf, "imgsz": imgsz, "scenes": reps}, indent=1))
    write_review_sheets(work, reps, heads)
    dec = work / "decisions.csv"
    if not dec.exists():
        with open(dec, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["kind", "key", "value", "note"])
            for h in heads:
                w.writerow(["head", h["id"], "?", ""])
            for rep in reps:
                w.writerow(["image", rep["image"], "keep", ""])
    print(f"{len(heads)} heads proposed; review {work / 'review'} and fill in {dec}")


def write_review_sheets(work: Path, reps: list[dict], heads: list[dict]) -> None:
    rv = work / "review"
    shutil.rmtree(rv, ignore_errors=True)
    rv.mkdir(parents=True)
    # 1) whole images with numbered person / head boxes (to spot missed workers)
    for rep in reps:
        im = Image.open(work / "images" / rep["image"]).convert("RGB")
        d = ImageDraw.Draw(im)
        lw = max(2, im.width // 600)
        for p in rep["persons"]:
            d.rectangle(p["box"], outline=(255, 140, 0), width=lw)
            hb = heads[p["head_id"]]["head"]
            d.rectangle(hb, outline=(0, 255, 255), width=lw)
            d.text((hb[0], hb[1] - 12), str(p["head_id"]), fill=(255, 0, 0))
        im.thumbnail((1600, 1600))
        im.save(rv / f"scene_{rep['image']}", quality=88)
    # 2) head crops, 8 x 6 per sheet, labelled with the head id
    cell, per = 128, 48
    for s in range(0, len(heads), per):
        sheet = Image.new("RGB", (cell * 8, (cell + 14) * 6), "white")
        d = ImageDraw.Draw(sheet)
        for n, h in enumerate(heads[s:s + per]):
            im = Image.open(work / "images" / h["image"]).convert("RGB")
            x1, y1, x2, y2 = h["head"]
            pw, ph = (x2 - x1), (y2 - y1)
            crop = im.crop((int(x1 - 0.8 * pw), int(y1 - 0.5 * ph), int(x2 + 0.8 * pw), int(y2 + 0.9 * ph)))
            cd = ImageDraw.Draw(crop)
            cd.rectangle((0.8 * pw, 0.5 * ph, 1.8 * pw, 1.5 * ph), outline=(0, 255, 255), width=1)
            crop = crop.resize((cell, int(cell * crop.height / max(crop.width, 1))), Image.BICUBIC) \
                if crop.width < cell else crop
            crop.thumbnail((cell, cell))
            x, y = (n % 8) * cell, (n // 8) * (cell + 14)
            sheet.paste(crop, (x, y))
            d.text((x + 2, y + cell), f"{h['id']} {h['image'][5:7]}", fill="black")
        sheet.save(rv / f"heads_{s // per:02d}.jpg", quality=92)


# --------------------------------------------------------------------------- build

def read_decisions(path: Path) -> tuple[dict[int, str], dict[str, str], dict[str, str]]:
    """head rows: id -> decision; image rows: keep / drop reason; group rows: image -> group name
    (the same camera view rendered twice must land in the same split)."""
    heads, images, groups = {}, {}, {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        k, v = row["kind"], row["value"].strip()
        if k == "head":
            heads[int(row["key"])] = v
        elif k == "image":
            images[row["key"]] = v
        elif k == "group":
            groups[row["key"]] = v
    return heads, images, groups


def split_scenes(labelled: dict[str, list], test_frac: float, min_test_bare: int, seed: int,
                 groups: dict[str, str] | None = None) -> set[str]:
    """Seeded split by scene group; test is topped up with bare-head groups until it holds
    min_test_bare bare heads, while train always keeps at least one bare-head group."""
    groups = groups or {}
    members: dict[str, list[str]] = {}
    for n in sorted(labelled):
        members.setdefault(groups.get(n, n), []).append(n)
    bare = {g: sum(1 for n in m for c, _ in labelled[n] if c == NO_HELMET) for g, m in members.items()}
    order = sorted(members)
    random.Random(seed).shuffle(order)
    n_images = sum(len(m) for m in members.values())
    test: list[str] = []
    for g in order:
        if sum(len(members[t]) for t in test) >= test_frac * n_images:
            break
        test.append(g)
    for g in sorted((g for g in order if g not in test), key=lambda g: -bare[g]):
        if sum(bare[t] for t in test) >= min_test_bare or bare[g] == 0:
            break
        if sum(bare[x] for x in order if x not in test and x != g) == 0:
            break  # keep bare heads in train too
        test.append(g)
    return {n for g in test for n in members[g]}


def build(work: Path, variants: int, test_frac: float, min_test_bare: int, seed: int) -> Path:
    prop = json.loads((work / "proposals.json").read_text())
    head_dec, img_dec, groups = read_decisions(work / "decisions.csv")
    unknown = [k for k, v in head_dec.items() if v not in DECISIONS]
    if unknown:
        raise SystemExit(f"{len(unknown)} heads still undecided in decisions.csv (e.g. {unknown[:5]})")

    labelled: dict[str, list] = {}
    masked: dict[str, list] = {}
    skipped = {}
    for rep in prop["scenes"]:
        name = rep["image"]
        if img_dec.get(name, "keep") != "keep":
            skipped[name] = img_dec[name]
            continue
        boxes, masks = [], []
        for p in rep["persons"]:
            d = head_dec[p["head_id"]]
            if d == "false":
                continue
            if d == "ignore":
                masks.append(tuple(p["box"]))
                continue
            boxes.append((PERSON, tuple(p["box"])))
            boxes.append((HELMET if d == "helmet" else NO_HELMET, tuple(p["head"])))
        if not any(c != PERSON for c, _ in boxes):
            skipped[name] = "no worker that could be labelled"
            continue
        labelled[name] = boxes
        masked[name] = masks
    test = split_scenes(labelled, test_frac, min_test_bare, seed, groups)

    out = work / "dataset"
    shutil.rmtree(out, ignore_errors=True)
    rng = random.Random(seed)
    counts = {"train": [0, 0, 0, 0], "test": [0, 0, 0, 0]}  # images, person, helmet, no_helmet
    for name, boxes in sorted(labelled.items()):
        split = "test" if name in test else "train"
        im = mask_regions(Image.open(work / "images" / name).convert("RGB"), masked[name], boxes)
        items = [(im, boxes, "orig")]
        if split == "train":
            items += list(cctv_variants(im, boxes, rng, variants))
        for k, (vim, vb, kind) in enumerate(items):
            stem = Path(name).stem + ("" if kind == "orig" else f"_aug{k:02d}_{kind}")
            (out / split / "images").mkdir(parents=True, exist_ok=True)
            (out / split / "labels").mkdir(parents=True, exist_ok=True)
            q = rng.randint(18, 35) if kind == "jpeg" else 92
            vim.save(out / split / "images" / f"{stem}.jpg", quality=q)
            (out / split / "labels" / f"{stem}.txt").write_text(
                "\n".join(to_yolo(b, c, vim.width, vim.height) for c, b in vb) + "\n")
            counts[split][0] += 1
            for c, _ in vb:
                counts[split][1 + c] += 1
    summary = {"scenes_labelled": len(labelled), "scenes_skipped": skipped,
               "masked_people": sum(len(v) for v in masked.values()),
               "test_scenes": sorted(test), "variants_per_train_image": variants,
               "counts": {s: dict(zip(["images", "person", "helmet", "no_helmet"], v)) for s, v in counts.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    zpath = work / "helmetwatch_cctv.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out))
    print(json.dumps(summary, indent=1))
    print("wrote", zpath, f"({zpath.stat().st_size / 1e6:.1f} MB)")
    return zpath


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--src", required=True)
    p.add_argument("--work", default=str(ROOT / "data" / "cctv"))
    p.add_argument("--model", default="yolo26m-pose.pt")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=1280)
    b = sub.add_parser("build")
    b.add_argument("--work", default=str(ROOT / "data" / "cctv"))
    b.add_argument("--variants", type=int, default=8, help="CCTV-style variants per train image")
    b.add_argument("--test-frac", type=float, default=0.35)
    b.add_argument("--min-test-bare", type=int, default=8)
    b.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.cmd == "propose":
        propose(Path(a.src), Path(a.work), a.model, a.conf, a.imgsz)
    else:
        build(Path(a.work), a.variants, a.test_frac, a.min_test_bare, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
