import { ClipTracker, STATUS, summarize } from "./logic.mjs";

const byId = id => document.getElementById(id);
const input = byId("media"), canvas = byId("frame"), progress = byId("progress");
const message = byId("status"), form = byId("review-form");
const unannotated = document.createElement("canvas");
const exposure = byId("brighten-preview");
const storageKey = "helmetwatch.browser.sessions.v1";
const interval = 0.5;
let runtime;
let controller;
let preview;
let sessions = readSessions();

function readSessions() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) ?? "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function saveSession(session) {
  sessions = [session, ...sessions].slice(0, 100);
  try {
    localStorage.setItem(storageKey, JSON.stringify(sessions));
  } catch {
    byId("storage-status").hidden = false;
    byId("storage-status").textContent = "Browser storage is unavailable. This tab will keep results until it closes.";
  }
  renderDashboard();
}

function tableRows(target, rows, columns, emptyText) {
  const body = byId(target);
  if (!rows.length) {
    const cell = document.createElement("td");
    cell.colSpan = columns;
    cell.textContent = emptyText;
    const row = document.createElement("tr");
    row.append(cell);
    body.replaceChildren(row);
    return;
  }
  body.replaceChildren(...rows.map(values => {
    const row = document.createElement("tr");
    for (const value of values) row.insertCell().textContent = value;
    return row;
  }));
}

function renderDashboard() {
  let workers = 0, helmet = 0, bare = 0;
  let darkClips = 0;
  const history = [];
  for (const session of sessions) {
    if (session.lowLight) darkClips++;
    helmet += session.counts.helmet;
    bare += session.counts.bare;
    workers += session.counts.helmet + session.counts.bare + session.counts.unknown;
    for (const event of session.events) {
      history.push([new Date(session.date).toLocaleDateString(), session.clip,
        event.worker, `${event.time.toFixed(1)} s`, `${event.duration.toFixed(1)} s`]);
    }
  }
  byId("sessions").textContent = sessions.length;
  byId("total-workers").textContent = workers;
  byId("total-alerts").textContent = history.length;
  byId("compliance").textContent = helmet + bare ? `${Math.round(100 * helmet / (helmet + bare))}%` : "—";
  const quality = byId("dashboard-quality");
  quality.hidden = !darkClips;
  quality.textContent = darkClips === 1 ? "1 clip had low light and needs manual review." :
    `${darkClips} clips had low light and need manual review.`;
  tableRows("history", history.slice(0, 50), 5, "No sustained violations recorded.");
}

function isVideo(file) {
  return file?.type.startsWith("video/") || /\.(mp4|webm|mov)$/i.test(file?.name ?? "");
}

function mode() {
  const options = byId("video-options");
  const video = isVideo(input.files[0]);
  options.hidden = !video;
  options.disabled = !video || Boolean(controller);
  byId("photo-options").hidden = video || !input.files.length;
  byId("second-look").disabled = Boolean(controller);
}

function mediaEvent(element, event, start, signal) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const cleanup = () => {
      clearTimeout(timer);
      element.removeEventListener(event, done);
      element.removeEventListener("error", invalid);
      signal.removeEventListener("abort", abort);
    };
    const done = () => { cleanup(); resolve(); };
    const fail = error => { cleanup(); reject(error); };
    const invalid = () => fail(new Error("This browser could not decode the selected file."));
    const abort = () => fail(signal.reason);
    const timer = setTimeout(() => fail(new Error("The browser timed out decoding the footage.")), 15000);
    element.addEventListener(event, done);
    element.addEventListener("error", invalid);
    signal.addEventListener("abort", abort, { once: true });
    try {
      start();
    } catch (error) {
      fail(error);
    }
  });
}

async function infer(source, signal, secondLook = false) {
  signal.throwIfAborted();
  const bitmap = await createImageBitmap(source);
  if (signal.aborted) {
    bitmap.close();
    signal.throwIfAborted();
  }
  runtime ??= new Worker(new URL("./inference.mjs", import.meta.url), { type: "module" });
  const worker = runtime;
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      worker.removeEventListener("message", receive);
      worker.removeEventListener("error", crash);
      signal.removeEventListener("abort", abort);
    };
    const stop = error => {
      cleanup();
      worker.terminate();
      runtime = undefined;
      reject(error);
    };
    const receive = ({ data }) => {
      cleanup();
      if (data.error) reject(new Error(data.error));
      else resolve(data);
    };
    const crash = () => stop(new Error("Unable to start browser inference. Try an up-to-date desktop browser."));
    const abort = () => stop(signal.reason);
    worker.addEventListener("message", receive);
    worker.addEventListener("error", crash);
    signal.addEventListener("abort", abort, { once: true });
    try {
      worker.postMessage({ bitmap, secondLook }, [bitmap]);
    } catch (error) {
      bitmap.close();
      stop(error);
    }
  });
}

function draw(source, workers, clip = false) {
  const width = source.videoWidth || source.naturalWidth;
  const height = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, 1280 / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  unannotated.width = canvas.width;
  unannotated.height = canvas.height;
  unannotated.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  preview = { workers, clip, scale };
  paintPreview();
  byId("placeholder").hidden = true;
  canvas.hidden = false;
}

function paintPreview() {
  if (!preview) return;
  const { workers, clip, scale } = preview;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.filter = exposure.checked ? "brightness(1.65)" : "none";
  ctx.drawImage(unannotated, 0, 0);
  ctx.filter = "none";
  ctx.font = "bold 14px system-ui";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 2;
  for (const worker of workers) {
    const color = worker.status === STATUS.helmet ? "#64efaa" :
      worker.status === STATUS.bare ? "#ff817c" : "#ffdc75";
    const annotation = clip && worker.status === STATUS.bare && !worker.confirmed ? "BARE HEAD" : worker.status;
    const label = `#${worker.id} ${annotation}`;
    const [x, y, right, bottom] = (worker.box ?? worker.head).map(v => v * scale);
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, right - x, bottom - y);
    if (worker.box && worker.head) {
      const [hx, hy, hr, hb] = worker.head.map(v => v * scale);
      ctx.strokeRect(hx, hy, hr - hx, hb - hy);
    }
    const labelWidth = ctx.measureText(label).width + 12;
    const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
    const labelY = Math.max(0, y - 22);
    ctx.fillStyle = color;
    ctx.fillRect(labelX, labelY, labelWidth, 22);
    ctx.fillStyle = "#102320";
    ctx.fillText(label, labelX + 6, labelY + 11);
  }
}

function showResults(workers, clip, lowLight) {
  const counts = summarize(workers);
  byId("verdict").textContent = counts.bare ? (clip ? "Violations detected" : "Unsafe") :
    counts.unknown || lowLight ? "Check needed" :
    !workers.length ? "No workers found" : (clip ? "No sustained violations" : "Safe");
  const warning = byId("quality-warning");
  warning.hidden = !lowLight;
  byId("exposure-control").hidden = !lowLight;
  warning.textContent = clip ?
    "At least half the checked frames had low light. Review the clip manually for workers the model may have missed." :
    "This photo is dark. Review it manually for workers the model may have missed.";
  byId("counts").textContent = `${counts.helmet} helmet · ${counts.bare} no helmet · ${counts.unknown} unclear`;
  byId("detail-heading").textContent = clip ? "Violation confirmed at" : "Head confidence";
  tableRows("workers", workers.map(worker => [worker.id, worker.status, clip ?
    (worker.violation === null ? "—" : `${worker.violation.toFixed(1)} s`) :
    (worker.score === undefined ? "—" :
      `${Math.round(worker.score * 100)}%${worker.rechecked ? " (rechecked)" : ""}`)]), 3, "No workers detected.");
  byId("results").hidden = false;
  return counts;
}

async function checkPhoto(url, signal) {
  const image = new Image();
  await mediaEvent(image, "load", () => { image.src = url; }, signal);
  const { workers, lowLight } = await infer(image, signal, byId("second-look").checked);
  draw(image, workers);
  showResults(workers, false, lowLight);
}

async function checkClip(file, url, seconds, limit, signal) {
  const video = document.createElement("video");
  video.preload = "auto";
  video.muted = true;
  const tracker = new ClipTracker(seconds, interval);
  let dimFrames = 0, analysedFrames = 0;
  try {
    await mediaEvent(video, "loadeddata", () => { video.src = url; }, signal);
    if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error("The clip duration is unavailable.");
    const duration = Math.min(video.duration, limit);
    progress.max = duration;
    progress.value = 0;
    progress.hidden = false;
    for (let frame = 0; frame * interval < duration; frame++) {
      const time = frame * interval;
      if (frame) await mediaEvent(video, "seeked", () => { video.currentTime = time; }, signal);
      const { workers, lowLight } = await infer(video, signal);
      dimFrames += Number(lowLight);
      analysedFrames++;
      draw(video, tracker.update(workers, time), true);
      progress.value = Math.min(duration, time + interval);
      message.textContent = `Checking clip · ${time.toFixed(1)} / ${duration.toFixed(1)} seconds`;
    }
    const lowLight = dimFrames * 2 >= analysedFrames;
    const counts = showResults(tracker.results(), true, lowLight);
    saveSession({ date: Date.now(), clip: file.name, counts, lowLight, events: tracker.events });
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const file = input.files[0];
  if (!file || controller) return;
  const violationSeconds = byId("window").valueAsNumber;
  const clipLimit = byId("clip-limit").valueAsNumber;
  const video = isVideo(file);
  if (video && (!Number.isFinite(violationSeconds) || !Number.isFinite(clipLimit))) {
    message.textContent = "Enter a violation duration and a clip limit.";
    return;
  }
  controller = new AbortController();
  input.disabled = byId("run").disabled = true;
  mode();
  byId("stop").hidden = false;
  byId("results").hidden = true;
  byId("placeholder").hidden = false;
  byId("exposure-control").hidden = true;
  exposure.checked = false;
  preview = undefined;
  unannotated.width = 0;
  canvas.hidden = true;
  message.textContent = "Preparing the model and checking the first frame…";
  const url = URL.createObjectURL(file);
  try {
    if (video) await checkClip(file, url, violationSeconds, clipLimit, controller.signal);
    else await checkPhoto(url, controller.signal);
    message.textContent = "Check complete";
  } catch (error) {
    message.textContent = controller.signal.aborted ? "Check cancelled" : `Check failed. ${error?.message || error}`;
  } finally {
    URL.revokeObjectURL(url);
    controller = undefined;
    input.disabled = byId("run").disabled = false;
    byId("stop").hidden = true;
    progress.hidden = true;
    mode();
  }
});

input.addEventListener("change", mode);
exposure.addEventListener("change", paintPreview);
byId("stop").addEventListener("click", () => controller?.abort());
window.addEventListener("storage", event => {
  if (event.key === storageKey) {
    sessions = readSessions();
    renderDashboard();
  }
});
mode();
renderDashboard();
