import assert from "node:assert/strict";
import test from "node:test";
import { analyse, ClipTracker, meanLuma, recheckUnclear, STATUS } from "../browser/logic.mjs";

const box = [0, 10, 50, 110];
const bare = { box, status: STATUS.bare };
const helmet = { box, status: STATUS.helmet };
const unknown = { box, status: STATUS.unknown };

test("light quality measures the footage without including the letterbox", () => {
  const canvas = Uint8ClampedArray.from([114, 40, 20, 114].flatMap(level => [level, level, level, 255]));
  assert.equal(meanLuma(canvas, 4, 1, 0, 2, 1), 30);
});

test("links a helmet at the head and marks a body with an unclear head", () => {
  const found = analyse([
    { box, label: 0, score: 0.9 },
    { box: [15, 10, 35, 30], label: 1, score: 0.8 },
    { box: [100, 10, 150, 110], label: 0, score: 0.9 },
    { box: [115, 53, 135, 73], label: 1, score: 0.8 }
  ], [0.379, 0.357, 0.563]);
  assert.deepEqual(found.map(worker => worker.status), [STATUS.helmet, STATUS.unknown]);
});

test("one worker generates one violation at the configured duration", () => {
  const tracker = new ClipTracker(2, 0.5);
  for (let t = 0; t < 2; t += 0.5) {
    assert.equal(tracker.update([bare], t)[0].id, 1);
    assert.equal(tracker.events.length, 0);
  }
  for (let t = 2; t <= 4; t += 0.5) tracker.update([bare], t);
  assert.deepEqual(tracker.events, [{ worker: 1, time: 2, duration: 2 }]);
  assert.equal(tracker.results().length, 1);
});

test("missing, unclear and helmet observations break persistence without duplicating the track", () => {
  for (const interruption of [[], [unknown], [helmet]]) {
    const tracker = new ClipTracker(2, 0.5);
    tracker.update([bare], 0);
    tracker.update([bare], 0.5);
    tracker.update(interruption, 1);
    for (let t = 1.5; t < 3.5; t += 0.5) tracker.update([bare], t);
    assert.equal(tracker.events.length, 0);
    tracker.update([bare], 3.5);
    assert.deepEqual(tracker.events, [{ worker: 1, time: 3.5, duration: 2 }]);
    assert.equal(tracker.results().length, 1);
  }
});

test("the crop recheck can classify an unclear worker without changing their ID", async () => {
  const workers = [{ id: 7, box, status: STATUS.unknown }];
  await recheckUnclear(workers, [0.379, 0.357, 0.563], 120, 120, async (x, y, w, h) => {
    assert.deepEqual([x, y, w, h], [0, 0, 75, 70]);
    return [{ box: [15, 13, 35, 35], label: 2, score: 0.50 }];
  });
  assert.deepEqual(workers[0], {
    id: 7, box, head: [15, 13, 35, 35], score: 0.50, status: STATUS.bare, rechecked: true
  });
});

test("rechecking never assigns a previously linked head to an unclear worker", async () => {
  const head = [15, 13, 35, 35];
  const workers = [{ id: 1, box, status: STATUS.unknown },
    { id: 2, box: [5, 10, 55, 110], head, status: STATUS.helmet }];
  await recheckUnclear(workers, [0.379, 0.357, 0.563], 120, 120,
    async () => [{ box: head, label: 2, score: 0.9 }]);
  assert.equal(workers[0].status, STATUS.unknown);
  assert.equal(workers[1].status, STATUS.helmet);
});

test("an unclear worker stays unclear when the crop suggests a helmet", async () => {
  const workers = [{ id: 1, box, status: STATUS.unknown }];
  await recheckUnclear(workers, [0.379, 0.357, 0.563], 120, 120,
    async () => [{ box: [15, 13, 35, 35], label: 1, score: 0.8 }]);
  assert.equal(workers[0].status, STATUS.unknown);
});
