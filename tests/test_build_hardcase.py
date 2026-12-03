"""Tests for the automatic hard-case tags in scripts/build_hardcase.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_hardcase", ROOT / "scripts" / "build_hardcase.py")
bh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bh)

PERSON, HELMET, NO_HELMET = 0, 1, 2


def img(tmp_path: Path, value: int) -> Path:
    p = tmp_path / f"i{value}.png"
    Image.new("RGB", (100, 100), (value, value, value)).save(p)
    return p


def test_off_head_candidates_uses_top_band_of_person():
    person = (PERSON, 0.5, 0.5, 0.2, 0.8)            # y from 0.1 to 0.9
    worn = (HELMET, 0.5, 0.15, 0.05, 0.05)           # at the top of the body
    in_hand = (HELMET, 0.55, 0.7, 0.05, 0.05)        # at hip height
    assert bh.off_head_candidates([person, worn, in_hand]) == [in_hand]
    assert bh.off_head_candidates([worn, in_hand]) == []          # no persons -> undecidable
    bare_low = (NO_HELMET, 0.5, 0.8, 0.05, 0.05)
    assert bh.off_head_candidates([person, bare_low], classes=(HELMET, NO_HELMET)) == [bare_low]


def test_auto_tags(tmp_path):
    dark, bright = img(tmp_path, 30), img(tmp_path, 200)
    crowd = [(HELMET, 0.1 * i, 0.1, 0.05, 0.05) for i in range(1, 11)]
    assert bh.auto_tags(bright, crowd, tiny=0.045, crowd=10, dark=70) == {"crowd"}
    mixed_tiny = [(HELMET, 0.2, 0.2, 0.05, 0.03), (NO_HELMET, 0.5, 0.2, 0.05, 0.06)]
    assert bh.auto_tags(dark, mixed_tiny, 0.045, 10, 70) == {"mixed", "tiny_heads", "low_light"}
    assert bh.auto_tags(bright, [], 0.045, 10, 70) == set()
