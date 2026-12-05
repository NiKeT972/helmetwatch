"""Worker logic: turn raw detections into workers with a helmet status, and the image into a verdict.

Pure NumPy and plain Python: the detector is passed in as data (``Detections``) plus an optional
``second_look`` callback, so every rule here is unit-tested without a model.

Rules, in order:

1. Apply the per-class confidence thresholds.
2. De-duplicate heads (one box per head, the strongest relative to its class threshold wins) and
   person boxes (IoU, or a nested near-copy measured by containment).
3. Link heads to bodies one-to-one. A head belongs to a body when its centre is in the body's head
   zone, its top is within about one head-height of the body's top, and its width fits the body.
   The top-gap rule is what stops a helmet held at chest height from making a worker compliant.
   A *bare* head that fails only the strict rule but sits inside the upper body is still linked:
   when unsure, the logic leans towards reporting a violation, never towards hiding one.
4. Bodies still without a head get a zoomed second look (if a callback is given).
5. Status per worker: HELMET, NO HELMET, or UNKNOWN (body without a usable head). A bare head with
   no body is still a NO HELMET worker; a helmet with no body (on a shelf, in a hand) is ignored.
6. Verdict: any NO HELMET -> UNSAFE; else any UNKNOWN -> CHECK NEEDED; else any HELMET -> SAFE;
   else NO WORKERS FOUND.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from helmetwatch.config import Thresholds
from helmetwatch.evaluation import HELMET, NO_HELMET, PERSON, Detections, apply_thresholds
from helmetwatch.geometry import area, as_boxes, centers, containment, iou_matrix

HELMET_OK, NO_HELMET_S, UNKNOWN = "HELMET", "NO HELMET", "UNKNOWN"
STATUSES = (NO_HELMET_S, UNKNOWN, HELMET_OK)
UNSAFE, CHECK, SAFE, NONE = "UNSAFE", "CHECK NEEDED", "SAFE", "NO WORKERS FOUND"

SecondLook = Callable[[tuple[float, float, float, float], dict[int, float]], Detections]


@dataclass
class Worker:
    id: int
    status: str
    person_box: tuple | None = None
    head_box: tuple | None = None
    person_conf: float | None = None
    head_conf: float | None = None
    source: str = "detector"   # detector | second look | head only
    reason: str = ""

    def to_dict(self) -> dict:
        r = lambda b: None if b is None else [round(float(v), 1) for v in b]  # noqa: E731
        c = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
        return {"id": self.id, "status": self.status, "person_box": r(self.person_box),
                "head_box": r(self.head_box), "person_conf": c(self.person_conf),
                "head_conf": c(self.head_conf), "source": self.source, "reason": self.reason}


@dataclass
class Analysis:
    workers: list[Worker]
    verdict: str
    loose_helmets: list[tuple] = field(default_factory=list)  # helmets not on anyone's head
    second_looks: int = 0

    @property
    def counts(self) -> dict[str, int]:
        return {s: sum(w.status == s for w in self.workers) for s in STATUSES}

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "counts": self.counts, "workers": [w.to_dict() for w in self.workers],
                "loose_helmets": [[round(float(v), 1) for v in b] for b in self.loose_helmets],
                "second_looks": self.second_looks}


# --------------------------------------------------------------------------- helpers

def class_thresholds(t: Thresholds) -> dict[int, float]:
    ct = t.class_thresholds
    return {PERSON: ct["person"], HELMET: ct["helmet"], NO_HELMET: ct["no_helmet"]}


def verdict(statuses) -> str:
    s = set(statuses)
    if NO_HELMET_S in s:
        return UNSAFE
    if UNKNOWN in s:
        return CHECK
    if HELMET_OK in s:
        return SAFE
    return NONE


def _suppress(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, cont_thr: float,
              area_ratio: float = 0.0) -> np.ndarray:
    """Greedy suppression by IoU *or* containment (a small box nested in a bigger one, at least
    ``area_ratio`` of its size). Returns a boolean keep mask."""
    n = len(boxes)
    keep = np.zeros(n, dtype=bool)
    if not n:
        return keep
    iou, cont, a = iou_matrix(boxes, boxes), containment(boxes, boxes), area(boxes)
    for i in np.argsort(-scores, kind="stable"):
        dup = False
        for j in np.flatnonzero(keep):
            small, big = (i, j) if a[i] <= a[j] else (j, i)
            nested = cont[small, big] >= cont_thr and a[small] >= area_ratio * a[big]
            if iou[i, j] >= iou_thr or nested:
                dup = True
                break
        keep[i] = not dup
    return keep


def dedupe_heads(heads: Detections, thr: dict[int, float], t: Thresholds) -> Detections:
    rel = heads.conf / np.array([max(thr[int(c)], 1e-6) for c in heads.cls]).reshape(-1)
    return heads.subset(_suppress(heads.boxes, rel, t.dedupe.head_iou, t.dedupe.head_containment))


def dedupe_persons(persons: Detections, t: Thresholds) -> Detections:
    d = t.dedupe
    return persons.subset(_suppress(persons.boxes, persons.conf, d.person_iou, d.person_containment,
                                    d.person_area_ratio))


def link_matrix(heads, persons, t: Thresholds, relaxed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(valid, cost), each (len(heads), len(persons)). ``cost`` is the distance from the head centre to
    where the head should be (top-centre of the body), in body widths."""
    h, p, L = as_boxes(heads), as_boxes(persons), t.linking
    if not len(h) or not len(p):
        return np.zeros((len(h), len(p)), bool), np.zeros((len(h), len(p)))
    hc = centers(h)
    hw, hh = (h[:, 2] - h[:, 0])[:, None], (h[:, 3] - h[:, 1])[:, None]
    px1, py1, px2, py2 = (p[:, i][None, :] for i in range(4))
    pw, ph = px2 - px1, py2 - py1
    cx, cy = hc[:, 0:1], hc[:, 1:2]
    below = L.relaxed_zone_below if relaxed else L.zone_below
    in_zone = (cx >= px1) & (cx <= px2) & (cy >= py1 - L.zone_above * ph) & (cy <= py1 + below * ph)
    size_ok = (hw >= L.head_width_min * pw) & (hw <= L.head_width_max * pw)
    valid = in_zone & size_ok
    if not relaxed:
        valid &= (h[:, 1:2] - py1) <= L.max_top_gap_heads * hh
    expected_y = py1 + 0.5 * hh
    cost = np.hypot(cx - (px1 + px2) / 2, cy - expected_y) / np.maximum(pw, 1e-6)
    return valid, cost


def greedy_link(valid: np.ndarray, cost: np.ndarray, heads_free, persons_free) -> list[tuple[int, int]]:
    """One-to-one (head, person) pairs, cheapest first, among free heads and persons."""
    pairs = [(cost[i, j], i, j) for i in heads_free for j in persons_free if valid[i, j]]
    used_h, used_p, out = set(), set(), []
    for _, i, j in sorted(pairs):
        if i not in used_h and j not in used_p:
            used_h.add(i)
            used_p.add(j)
            out.append((i, j))
    return out


# --------------------------------------------------------------------------- main entry point

def analyse(det: Detections, t: Thresholds, second_look: SecondLook | None = None) -> Analysis:
    """Workers and verdict for one image. ``det`` holds raw detections in pixels (any confidence);
    ``second_look(person_box, thresholds)`` returns head detections in image pixels for a zoomed
    crop around that person's head zone."""
    thr = class_thresholds(t)
    kept = apply_thresholds(det, thr)
    persons = dedupe_persons(kept.subset(kept.cls == PERSON), t)
    heads = dedupe_heads(kept.subset(np.isin(kept.cls, (HELMET, NO_HELMET))), thr, t)

    # 1) strict linking, 2) relaxed linking for bare heads only
    valid, cost = link_matrix(heads.boxes, persons.boxes, t)
    links = greedy_link(valid, cost, range(len(heads.cls)), range(len(persons.cls)))
    if t.linking.bare_head_relaxed:
        used_h, used_p = {i for i, _ in links}, {j for _, j in links}
        rv, rc = link_matrix(heads.boxes, persons.boxes, t, relaxed=True)
        free_bare = [i for i in range(len(heads.cls)) if i not in used_h and heads.cls[i] == NO_HELMET]
        links += greedy_link(rv, rc, free_bare, [j for j in range(len(persons.cls)) if j not in used_p])

    head_of = {j: i for i, j in links}
    workers: list[Worker] = []
    for j, i in head_of.items():
        workers.append(Worker(0, NO_HELMET_S if heads.cls[i] == NO_HELMET else HELMET_OK,
                              tuple(persons.boxes[j]), tuple(heads.boxes[i]), float(persons.conf[j]),
                              float(heads.conf[i])))

    # bodies without a head: drop near-copies of a linked worker, re-check the rest
    linked_bodies = as_boxes([w.person_box for w in workers])
    linked_heads = [tuple(heads.boxes[i]) for i in head_of.values()]
    n_looks = 0
    for j in range(len(persons.cls)):
        if j in head_of:
            continue
        pb = persons.boxes[j]
        if len(linked_bodies) and containment([pb], linked_bodies).max() >= t.dedupe.duplicate_unlinked_person:
            continue
        w = Worker(0, UNKNOWN, tuple(pb), None, float(persons.conf[j]))
        ph = pb[3] - pb[1]
        sl = t.second_look
        if ph < sl.min_person_height:
            w.reason = "too small to check"
        elif second_look is not None and sl.enabled:
            n_looks += 1
            found = _second_look(pb, second_look, thr, t, linked_heads)
            if found is not None:
                box, cls, conf = found
                w.status, w.head_box, w.head_conf, w.source = (NO_HELMET_S if cls == NO_HELMET else HELMET_OK,
                                                               box, conf, "second look")
                linked_heads.append(box)
        if w.status == UNKNOWN and not w.reason:
            carried = [i for i in range(len(heads.cls)) if i not in head_of.values() and heads.cls[i] == HELMET
                       and containment([heads.boxes[i]], [pb])[0, 0] >= 0.8]
            w.reason = "helmet seen, but not on the head" if carried else "no head visible"
        workers.append(w)

    # heads without a body
    loose = []
    for i in range(len(heads.cls)):
        if i in head_of.values():
            continue
        if heads.cls[i] == NO_HELMET:
            workers.append(Worker(0, NO_HELMET_S, None, tuple(heads.boxes[i]), None, float(heads.conf[i]),
                                  "head only", "bare head, body not detected"))
        else:
            loose.append(tuple(heads.boxes[i]))

    def x_key(w: Worker):
        b = w.person_box or w.head_box
        return (b[0], b[1])

    workers.sort(key=x_key)
    for n, w in enumerate(workers, 1):
        w.id = n
    return Analysis(workers, verdict(w.status for w in workers), loose, n_looks)


def _second_look(person_box, callback: SecondLook, thr: dict[int, float], t: Thresholds, taken: list):
    """Best head found in the zoomed crop that links to this body and is not already someone's head."""
    relaxed = {k: v * t.second_look.conf_factor for k, v in thr.items()}
    det = callback(tuple(float(v) for v in person_box), relaxed)
    det = apply_thresholds(det, relaxed)
    heads = dedupe_heads(det.subset(np.isin(det.cls, (HELMET, NO_HELMET))), relaxed, t)
    if not len(heads.cls):
        return None
    if taken:
        free = iou_matrix(heads.boxes, taken).max(axis=1) < 0.3
        heads = heads.subset(free)
    best = None
    for relaxed_rule in (False, True):
        valid, cost = link_matrix(heads.boxes, [person_box], t, relaxed=relaxed_rule)
        for i in np.argsort(cost[:, 0]) if len(heads.cls) else []:
            if valid[i, 0] and (not relaxed_rule or heads.cls[i] == NO_HELMET):
                best = (tuple(heads.boxes[i]), int(heads.cls[i]), float(heads.conf[i]))
                break
        if best:
            break
    return best
