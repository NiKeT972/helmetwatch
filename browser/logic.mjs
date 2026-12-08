export const STATUS = { helmet: "HELMET", bare: "NO HELMET", unknown: "UNKNOWN" };
const area = ([x1, y1, x2, y2]) => Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
const overlap = (a, b) => area([Math.max(a[0], b[0]), Math.max(a[1], b[1]),
  Math.min(a[2], b[2]), Math.min(a[3], b[3])]);
const iou = (a, b) => overlap(a, b) / Math.max(1e-6, area(a) + area(b) - overlap(a, b));
const contained = (a, b) => overlap(a, b) / Math.max(1e-6, area(a));

function suppress(items, score, duplicate) {
  const kept = [];
  for (const item of [...items].sort((a, b) => score(b) - score(a))) {
    if (!kept.some(other => duplicate(item, other))) kept.push(item);
  }
  return kept;
}

export function decode(output, width, height, gain, left, top) {
  const [batch, channels, size] = output.dims;
  if (batch !== 1 || channels !== 7 || !size) throw new Error("Unsupported ONNX detection output.");
  const data = output.data;
  const boxes = [];
  for (let i = 0; i < size; i++) {
    let label = 0;
    let score = data[size * 4 + i];
    for (let c = 1; c < 3; c++) {
      const confidence = data[size * (4 + c) + i];
      if (confidence > score) {
        score = confidence;
        label = c;
      }
    }
    if (score <= 0.05) continue;
    const x = data[i], y = data[size + i], w = data[2 * size + i], h = data[3 * size + i];
    boxes.push({ box: [x - w / 2, y - h / 2, x + w / 2, y + h / 2], label, score });
  }
  return suppress(boxes, d => d.score, (a, b) => a.label === b.label && iou(a.box, b.box) > 0.5)
    .slice(0, 300).map(d => ({
      ...d,
      box: d.box.map((value, i) => {
        const horizontal = i % 2 === 0;
        return Math.max(0, Math.min(horizontal ? width : height, (value - (horizontal ? left : top)) / gain));
      })
    }));
}

function linkCost(h, p, relaxed) {
  const [x1, y1, x2, y2] = p, width = x2 - x1, height = y2 - y1;
  const hw = h[2] - h[0], hh = h[3] - h[1];
  const x = h[0] + hw / 2, y = h[1] + hh / 2;
  if (x < x1 || x > x2 || y < y1 - 0.15 * height || y > y1 + (relaxed ? 0.6 : 0.4) * height ||
      hw < 0.12 * width || hw > 1.3 * width || (!relaxed && h[1] - y1 > hh)) return Infinity;
  return Math.hypot(x - (x1 + x2) / 2, y - y1 - hh / 2) / Math.max(width, 1e-6);
}

export function analyse(detections, thresholds) {
  const kept = detections.filter(d => d.score >= thresholds[d.label] && area(d.box));
  const persons = suppress(kept.filter(d => d.label === 0), d => d.score, (a, b) => {
    const [small, big] = area(a.box) < area(b.box) ? [a.box, b.box] : [b.box, a.box];
    return iou(small, big) >= 0.7 || (area(small) >= 0.5 * area(big) && contained(small, big) >= 0.9);
  });
  const heads = suppress(kept.filter(d => d.label !== 0), d => d.score / thresholds[d.label],
    (a, b) => iou(a.box, b.box) >= 0.5 || Math.max(contained(a.box, b.box), contained(b.box, a.box)) >= 0.8);
  const linked = new Map();
  const usedHeads = new Set();
  for (const relaxed of [false, true]) {
    const candidates = [];
    for (const person of persons) {
      if (linked.has(person)) continue;
      for (const head of heads) {
        if (usedHeads.has(head) || (relaxed && head.label !== 2)) continue;
        const cost = linkCost(head.box, person.box, relaxed);
        if (Number.isFinite(cost)) candidates.push({ person, head, cost });
      }
    }
    for (const { person, head } of candidates.sort((a, b) => a.cost - b.cost)) {
      if (linked.has(person) || usedHeads.has(head)) continue;
      linked.set(person, head);
      usedHeads.add(head);
    }
  }
  const workers = [];
  for (const person of persons) {
    const head = linked.get(person);
    if (!head && [...linked.keys()].some(other => contained(person.box, other.box) >= 0.8)) continue;
    workers.push({ box: person.box, head: head?.box, score: head?.score,
      status: head ? head.label === 2 ? STATUS.bare : STATUS.helmet : STATUS.unknown });
  }
  for (const head of heads) {
    if (head.label !== 2 || usedHeads.has(head)) continue;
    const [x, y, right, bottom] = head.box, w = right - x, h = bottom - y;
    workers.push({ head: head.box, score: head.score, status: STATUS.bare,
      trackBox: [x - w, y - 0.1 * h, right + w, y + 6 * h] });
  }
  return workers.sort((a, b) => (a.box ?? a.head)[0] - (b.box ?? b.head)[0])
    .map((worker, i) => ({ ...worker, id: i + 1 }));
}

export function summarize(workers) {
  const helmet = workers.filter(w => w.status === STATUS.helmet).length;
  const bare = workers.filter(w => w.status === STATUS.bare).length;
  return { helmet, bare, unknown: workers.length - helmet - bare };
}

export class ClipTracker {
  constructor(seconds, sampleInterval) {
    this.seconds = seconds;
    this.sampleInterval = sampleInterval;
    this.tracks = [];
    this.events = [];
  }

  update(workers, time) {
    const active = this.tracks.filter(track => time - track.last <= 3);
    const candidates = [];
    for (const track of active) {
      workers.forEach((worker, i) => {
        const similarity = iou(track.box, worker.box ?? worker.trackBox);
        if (similarity >= 0.2) candidates.push({ track, i, similarity });
      });
    }
    const matches = new Map();
    const used = new Set();
    for (const { track, i } of candidates.sort((a, b) => b.similarity - a.similarity)) {
      if (matches.has(i) || used.has(track)) continue;
      matches.set(i, track);
      used.add(track);
    }
    for (const track of active) if (!used.has(track)) track.bareSince = null;
    return workers.map((worker, i) => {
      let track = matches.get(i);
      if (!track) {
        track = { id: this.tracks.length + 1, first: time, last: time, frames: 0,
          helmet: 0, bare: 0, bareSince: null, violation: null };
        this.tracks.push(track);
      }
      if (time - track.last > Math.min(1, this.sampleInterval * 1.1)) track.bareSince = null;
      track.last = time;
      track.box = worker.box ?? worker.trackBox;
      track.frames++;
      if (worker.status === STATUS.bare) {
        track.bare++;
        track.bareSince ??= time;
        if (track.frames >= 2 && track.violation === null && time - track.bareSince + 1e-8 >= this.seconds) {
          track.violation = time;
          this.events.push({ worker: track.id, time, duration: time - track.bareSince });
        }
      } else {
        if (worker.status === STATUS.helmet) track.helmet++;
        track.bareSince = null;
      }
      return { ...worker, id: track.id, confirmed: track.violation !== null };
    });
  }

  results() {
    return this.tracks.filter(track => track.frames >= 2).map(track => ({
      id: track.id, frames: track.frames, first: track.first, last: track.last, violation: track.violation,
      status: track.violation !== null ? STATUS.bare :
        track.helmet && track.helmet >= track.bare ? STATUS.helmet : STATUS.unknown
    }));
  }
}
