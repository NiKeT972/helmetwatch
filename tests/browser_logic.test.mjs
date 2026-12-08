import assert from "node:assert/strict";
import test from "node:test";
import { analyse, ClipTracker, STATUS } from "../browser/logic.mjs";

const box = [0, 10, 50, 110];
const bare = { box, status: STATUS.bare };
const helmet = { box, status: STATUS.helmet };
const unknown = { box, status: STATUS.unknown };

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
