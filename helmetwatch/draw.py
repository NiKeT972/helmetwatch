"""Annotated evidence image: a box per worker coloured by status, and a verdict banner on top."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from helmetwatch.core import CHECK, NONE, SAFE, UNSAFE, Analysis

# status / verdict colours (RGB); chosen to stay distinguishable for red-green colour blindness
# by also differing in brightness, and every box carries a text label as well
STATUS_COLOURS = {"HELMET": (0, 170, 90), "NO HELMET": (220, 30, 45), "UNKNOWN": (245, 165, 0)}
VERDICT_COLOURS = {UNSAFE: (200, 25, 40), CHECK: (230, 140, 0), SAFE: (0, 140, 75), NONE: (90, 90, 90)}
LOOSE_COLOUR = (150, 150, 150)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow: fixed-size bitmap font
        return ImageFont.load_default()


def _label(d: ImageDraw.ImageDraw, xy, text: str, colour, font, img_w: int) -> None:
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    w, h = r - l + 6, b - t + 4
    x = min(max(0, x), max(0, img_w - w))
    y = y - h if y - h >= 0 else y
    d.rectangle((x, y, x + w, y + h), fill=colour)
    d.text((x + 3 - l, y + 2 - t), text, fill="white", font=font)


def annotate(image: np.ndarray, a: Analysis, show_conf: bool = True, labels: list[str] | None = None,
             banner: str | None = None) -> np.ndarray:
    """Return a new RGB image: worker boxes + labels and a verdict banner (the image is extended upwards,
    so nothing in the scene is covered). ``labels`` / ``banner`` replace the default texts (video)."""
    im = Image.fromarray(image).convert("RGB")
    W, H = im.size
    scale = max(W, H) / 1000
    lw = max(2, round(2.5 * scale))
    font = _font(max(12, round(16 * scale)))
    d = ImageDraw.Draw(im)

    for b in a.loose_helmets:  # helmets not on a head: thin grey, so a reviewer sees they were considered
        d.rectangle(tuple(b), outline=LOOSE_COLOUR, width=max(1, lw // 2))
    for i, w in enumerate(a.workers):
        c = STATUS_COLOURS[w.status]
        if w.person_box is not None:
            d.rectangle(tuple(w.person_box), outline=c, width=lw)
        if w.head_box is not None:
            d.rectangle(tuple(w.head_box), outline=c, width=max(1, lw - 1))
        text = f"#{w.id} {w.status}"
        if show_conf and w.head_conf is not None:
            text += f" {w.head_conf:.2f}"
        if labels is not None:
            text = labels[i]
        top = w.person_box if w.person_box is not None else w.head_box
        _label(d, (top[0], top[1]), text, c, font, W)

    banner_font = _font(max(16, round(26 * scale)))
    c = a.counts
    text = banner or (f"{a.verdict}   |   workers {len(a.workers)}:  {c['HELMET']} helmet,  {c['NO HELMET']} no helmet,  "
            f"{c['UNKNOWN']} unknown")
    l, t, r, b = ImageDraw.Draw(im).textbbox((0, 0), text, font=banner_font)
    bh = (b - t) + 2 * max(6, round(10 * scale))
    out = Image.new("RGB", (W, H + bh), VERDICT_COLOURS[a.verdict])
    out.paste(im, (0, bh))
    ImageDraw.Draw(out).text((max(6, round(10 * scale)) - l, (bh - (b - t)) // 2 - t), text, fill="white",
                             font=banner_font)
    return np.asarray(out)
