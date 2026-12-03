"""Box geometry used by training evaluation and by the worker logic. Pure NumPy, no model code.

All boxes are pixel or normalised corner boxes ``(x1, y1, x2, y2)``; arrays have shape (N, 4).
"""

from __future__ import annotations

import numpy as np


def as_boxes(boxes) -> np.ndarray:
    """Return ``boxes`` as a float (N, 4) array (an empty input gives shape (0, 4))."""
    a = np.asarray(boxes, dtype=float)
    return a.reshape(-1, 4)


def area(boxes) -> np.ndarray:
    b = as_boxes(boxes)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def intersection(a, b) -> np.ndarray:
    """Pairwise intersection areas, shape (len(a), len(b))."""
    a, b = as_boxes(a), as_boxes(b)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(a, b) -> np.ndarray:
    """Pairwise intersection-over-union, shape (len(a), len(b))."""
    inter = intersection(a, b)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def containment(inner, outer) -> np.ndarray:
    """Share of each ``inner`` box that lies inside each ``outer`` box, shape (len(inner), len(outer))."""
    inter = intersection(inner, outer)
    a = area(inner)[:, None]
    return np.divide(inter, a, out=np.zeros_like(inter), where=a > 0)


def centers(boxes) -> np.ndarray:
    b = as_boxes(boxes)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)


def head_zone(person, above: float = 0.15, below: float = 0.45) -> np.ndarray:
    """The region where a person's head can be: the person's full width, from ``above`` x height
    above the box top down to ``below`` x height under it. Works on one box or an (N, 4) array."""
    p = as_boxes(person)
    h = p[:, 3] - p[:, 1]
    z = np.stack([p[:, 0], p[:, 1] - above * h, p[:, 2], p[:, 1] + below * h], axis=1)
    return z[0] if np.ndim(person) == 1 else z


def in_head_zone(heads, persons, above: float = 0.15, below: float = 0.45) -> np.ndarray:
    """Boolean (len(heads), len(persons)): is the head's centre inside the person's head zone?"""
    c = centers(heads)
    z = head_zone(as_boxes(persons), above, below).reshape(-1, 4)
    return ((c[:, None, 0] >= z[None, :, 0]) & (c[:, None, 0] <= z[None, :, 2])
            & (c[:, None, 1] >= z[None, :, 1]) & (c[:, None, 1] <= z[None, :, 3]))


def dedupe(boxes, scores, iou_thr: float = 0.6) -> list[int]:
    """Greedy suppression: keep the highest-scoring box of every overlapping cluster.
    Returns the kept indices in descending score order. Used across classes, e.g. when the
    detector puts both a `helmet` and a `no_helmet` box on the same head."""
    b = as_boxes(boxes)
    s = np.asarray(scores, dtype=float).reshape(-1)
    order = list(np.argsort(-s, kind="stable"))
    keep: list[int] = []
    if not len(b):
        return keep
    ious = iou_matrix(b, b)
    while order:
        i = order.pop(0)
        keep.append(int(i))
        order = [j for j in order if ious[i, j] < iou_thr]
    return keep
