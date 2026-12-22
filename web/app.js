import { MouthTracker, drawLips, paintCrop, CROP } from "./mouth.js";
import { Segmenter, FPS } from "./segmenter.js";

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), banner: $("banner"),
  tabLive: $("tab-live"), tabFile: $("tab-file"),
  stage: $("stage"), video: $("video"), overlay: $("overlay"), caption: $("caption"),
  placeholder: $("placeholder"), phLive: $("ph-live"), phFile: $("ph-file"),
  camStart: $("cam-start"), camStop: $("cam-stop"), camFlip: $("cam-flip"),
  fileInput: $("file-input"), fileInput2: $("file-input-2"),
  fileBar: $("file-bar"), fileRun: $("file-run"), filePlay: $("file-play"),
  progressFill: $("progress-fill"), progressText: $("progress-text"),
  crop: $("crop"), state: $("state"), meterFill: $("meter-fill"), meterMark: $("meter-mark"),
  liveControls: $("live-controls"), modeAuto: $("mode-auto"), modeManual: $("mode-manual"),
  sensitivity: $("sensitivity"), record: $("record"),
  transcript: $("transcript"), empty: $("empty"),
  copy: $("copy"), srt: $("srt"), clear: $("clear"),
  cleanupToggle: $("cleanup-toggle"), cleanupSwitch: $("cleanup-switch"),
};
const overlayCtx = els.overlay.getContext("2d");
// Phones/tablets: no Space key, so push-to-talk is a tap-to-start/tap-to-stop button.
const touchUI = matchMedia("(pointer: coarse)").matches;
if (touchUI) els.record.textContent = "Tap to talk · tap again to stop";

const tracker = new MouthTracker();
let trackerReady = null;            // Promise
let mode = "live";                  // "live" | "file"
let stream = null;
let liveLoop = 0;                   // incremented to cancel loops
let fileRunning = false;
let serverOk = false;
let lines = [];                     // {start, end, text, state, el}
let inFlight = 0;

// ---------------------------------------------------------------- server

async function checkServer() {
  try {
    const s = await (await fetch("/api/status")).json();
    serverOk = s.ready;
    cleanupAvailable = !!s.cleanup?.available;
    els.cleanupToggle.hidden = !cleanupAvailable;
    els.cleanupToggle.title = cleanupAvailable
      ? `Fix likely lip-reading mistakes with ${s.cleanup.model}. Transcript text (not video) is sent to Anthropic.`
      : "";
    if (s.ready) {
      els.status.textContent = `Model ready · ${s.device.toUpperCase()}`;
      els.status.className = "pill ok";
      els.status.title = `${s.weights} · beam ${s.beam_size}`;
      els.banner.hidden = true;
    } else {
      els.status.textContent = "Model not loaded";
      els.status.className = "pill bad";
      showBanner(`<b>The lip-reading model isn't loaded</b> (${escapeHtml(s.error || "unknown error")}).
        Face tracking still works, but to get transcripts run <code>./scripts/setup.sh</code> and restart the server.`);
    }
  } catch {
    els.status.textContent = "Server offline";
    els.status.className = "pill bad";
    showBanner("Can't reach the server. Start it with <code>./scripts/run.sh</code> and reload.");
  }
}

function showBanner(html) {
  els.banner.innerHTML = html;
  els.banner.hidden = false;
}

// Requests run one at a time, in order, so lines fill in sequence.
let queue = Promise.resolve();
// Send a clip as one JPEG (16 frames per row, quality 0.95): about 4x
// smaller than raw bytes, with the same accuracy on our tests. That matters
// on phone uploads to the cloud. Falls back to raw bytes if encoding fails.
const GRID_COLS = 16;
let gridCanvas = null;
const uploads = []; // sizes of recent uploads, for tests and debugging
async function encodeClip(seg) {
  try {
    const cols = Math.min(seg.count, GRID_COLS), rows = Math.ceil(seg.count / GRID_COLS);
    gridCanvas ??= document.createElement("canvas");
    gridCanvas.width = cols * CROP;
    gridCanvas.height = rows * CROP;
    const ctx = gridCanvas.getContext("2d");
    const img = ctx.createImageData(CROP, CROP);
    const px = img.data;
    for (let i = 0; i < seg.count; i++) {
      const src = seg.data.subarray(i * CROP * CROP, (i + 1) * CROP * CROP);
      for (let j = 0, k = 0; j < src.length; j++, k += 4) {
        px[k] = px[k + 1] = px[k + 2] = src[j];
        px[k + 3] = 255;
      }
      ctx.putImageData(img, (i % GRID_COLS) * CROP, Math.floor(i / GRID_COLS) * CROP);
    }
    const blob = await new Promise((ok) => gridCanvas.toBlob(ok, "image/jpeg", 0.95));
    if (blob && blob.type === "image/jpeg" && blob.size < seg.data.length) return blob;
  } catch { /* fall through to raw */ }
  return null;
}

async function postClip(seg) {
  const jpeg = await encodeClip(seg);
  uploads.push({ frames: seg.count, raw: seg.data.length, sent: jpeg ? jpeg.size : seg.data.length });
  return fetch(`/api/transcribe?frames=${seg.count}`, {
    method: "POST",
    headers: { "Content-Type": jpeg ? "image/jpeg" : "application/octet-stream" },
    body: jpeg || seg.data,
  });
}

function transcribe(segment) {
  const line = addLine(segment.start, segment.end);
  inFlight++;
  updateState();
  queue = queue.then(async () => {
    try {
      if (!serverOk) throw new Error("model not loaded");
      const res = await postClip(segment);
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
      const out = await res.json();
      setLine(line, out.text ? "done" : "blank", out.text || "(nothing recognised)");
      if (out.text && cleanupOn()) cleanUp(line);
    } catch (err) {
      setLine(line, "err", `Error: ${err.message}`);
    } finally {
      inFlight--;
      updateState();
    }
  });
}

// ------------------------------------------------------------ AI clean-up

let cleanupAvailable = false;
let cleanupQueue = Promise.resolve();
const cleanupOn = () => cleanupAvailable && els.cleanupSwitch.checked;
els.cleanupSwitch.checked = localStorage.getItem("lipread.cleanup") !== "0";
els.cleanupSwitch.onchange = () => localStorage.setItem("lipread.cleanup", els.cleanupSwitch.checked ? "1" : "0");

// Ask Claude for the most likely intended sentence. The raw text stays on
// screen until the correction arrives; lines are corrected in order so each
// one can use the corrected lines before it as context.
function cleanUp(line) {
  const raw = line.text;
  line.el.classList.add("fixing");
  cleanupQueue = cleanupQueue.then(async () => {
    try {
      const context = lines.slice(0, lines.indexOf(line)).filter((l) => l.text).slice(-5).map((l) => l.text);
      const res = await fetch("/api/cleanup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: raw, context }),
      });
      if (!res.ok) return; // keep the raw text
      const out = await res.json();
      if (out.changed && line.text === raw && lines.includes(line)) {
        line.text = out.text;
        line.raw = raw;
        line.el.querySelector(".txt").textContent = out.text;
        line.el.querySelector(".heard").textContent = `lip reader saw: ${raw}`;
        if (mode === "live") flashCaption(out.text);
      }
    } catch { /* network hiccup: keep the raw text */ }
    finally {
      line.el.classList.remove("fixing");
    }
  });
}

// ------------------------------------------------------------ transcript

function fmtTime(t, srt = false) {
  const ms = Math.max(0, Math.round(t * 1000));
  const h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60, s = Math.floor(ms / 1000) % 60;
  const pad = (n, w = 2) => String(n).padStart(w, "0");
  if (srt) return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms % 1000, 3)}`;
  return `${h ? h + ":" : ""}${pad(m)}:${pad(s)}`;
}

function addLine(start, end) {
  const line = { start, end, text: "", state: "pending" };
  const li = document.createElement("li");
  li.innerHTML = `<span class="ts"></span><div class="body"><span class="txt pending">reading lips…</span><span class="heard"></span></div>`;
  li.querySelector(".ts").textContent = fmtTime(mode === "file" ? start : start - sessionStart);
  if (mode === "file") {
    li.classList.add("seekable");
    li.addEventListener("click", () => { els.video.currentTime = start; showCaptionAt(start); });
  }
  line.el = li;
  lines.push(line);
  els.transcript.append(li);
  els.empty.hidden = true;
  els.transcript.scrollTop = els.transcript.scrollHeight; // scroll the list, not the page
  return line;
}

function setLine(line, state, text) {
  line.state = state;
  line.text = state === "done" ? text : "";
  const span = line.el.querySelector(".txt");
  span.className = state === "done" ? "txt" : `txt ${state}`;
  span.textContent = text;
  if (mode === "live" && state === "done") flashCaption(text);
}

function clearTranscript() {
  lines = [];
  els.transcript.innerHTML = "";
  els.empty.hidden = false;
  els.caption.hidden = true;
}

let captionTimer = 0;
function flashCaption(text, preview = false) {
  els.caption.textContent = text;
  els.caption.classList.toggle("preview", preview);
  els.caption.hidden = false;
  clearTimeout(captionTimer);
  captionTimer = setTimeout(() => (els.caption.hidden = true), 4000);
}

function showCaptionAt(t) {
  const line = lines.find((l) => l.text && t >= l.start && t <= l.end + 0.6);
  for (const l of lines) l.el.classList.toggle("active", l === line);
  els.caption.hidden = !line;
  els.caption.classList.remove("preview");
  if (line) els.caption.textContent = line.text;
}

els.copy.onclick = () => navigator.clipboard.writeText(lines.filter((l) => l.text).map((l) => l.text).join("\n"));
els.clear.onclick = clearTranscript;
els.srt.onclick = () => {
  const cues = lines.filter((l) => l.text).map((l, i) =>
    `${i + 1}\n${fmtTime(l.start, true)} --> ${fmtTime(l.end + 0.3, true)}\n${l.text}\n`);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([cues.join("\n")], { type: "text/plain" }));
  a.download = (currentFileName || "lipread").replace(/\.[^.]+$/, "") + ".srt";
  a.click();
  URL.revokeObjectURL(a.href);
};

// --------------------------------------------------------------- per-frame

const segmenter = new Segmenter({ onSegment: transcribe });
segmenter.setSensitivity(+els.sensitivity.value);

// ------------------------------------------------------- live preview

// While someone is speaking, read the utterance so far about once a second
// and show it as a faded caption; the final line replaces it. Previews never
// queue behind each other or behind finished lines, so on a slow computer
// they simply happen less often.
const PREVIEW_EVERY = 1.0; // s of new speech between previews
let previewBusy = false, previewFrames = 0, previewUtterance = -1;
async function maybePreview() {
  if (mode !== "live" || !serverOk || previewBusy || inFlight > 0) return;
  const snap = segmenter.snapshot();
  if (!snap) return;
  if (snap.utterance !== previewUtterance) { previewUtterance = snap.utterance; previewFrames = 0; }
  if (snap.count - previewFrames < PREVIEW_EVERY * FPS) return;
  previewBusy = true;
  previewFrames = snap.count;
  try {
    const res = await postClip(snap);
    if (!res.ok) return;
    const out = await res.json();
    // Show it only if the same utterance is still going and no final line has started.
    if (out.text && segmenter.utterance === snap.utterance && inFlight === 0) flashCaption(`${out.text} …`, true);
  } catch { /* previews are best-effort */ }
  finally { previewBusy = false; }
}

function sizeOverlay(w, h) {
  if (els.overlay.width !== w || els.overlay.height !== h) {
    els.overlay.width = w;
    els.overlay.height = h;
  }
}

function handleFrame(t, timestampMs) {
  const w = els.video.videoWidth, h = els.video.videoHeight;
  if (!w || !h) return;
  sizeOverlay(w, h);
  const sample = tracker.process(els.video, timestampMs, w, h);
  overlayCtx.clearRect(0, 0, w, h);
  if (sample) {
    drawLips(overlayCtx, sample.points);
    paintCrop(els.crop, sample.crop);
  }
  segmenter.push(t, sample);
  maybePreview();
  updateMeter(sample);
  updateState(sample);
}

function updateMeter(sample) {
  const scale = 0.04; // full-scale activity
  els.meterFill.style.width = `${Math.min(100, (segmenter.activity / scale) * 100)}%`;
  els.meterMark.style.left = `${Math.min(100, (segmenter.threshold / scale) * 100)}%`;
  els.meterFill.style.opacity = sample ? 1 : 0.3;
}

let lastFace = true;
function updateState(sample) {
  if (sample !== undefined) lastFace = !!sample;
  let cls = "idle", text = "Waiting";
  const active = (mode === "live" && stream) || fileRunning;
  if (active && !lastFace) { cls = "idle"; text = "No face found"; }
  else if (segmenter.state === "speaking") { cls = "speaking"; text = "Watching you speak"; }
  else if (segmenter.state === "recording") { cls = "recording"; text = "Recording"; }
  else if (inFlight) { cls = "reading"; text = "Reading lips…"; }
  else if (active) { cls = "listening"; text = mode === "live" && segmenter.mode === "manual" ? (touchUI ? "Ready — tap Talk" : "Ready — hold Space") : "Listening"; }
  else if (inFlight === 0 && mode === "file" && lines.length) { text = "Done"; }
  els.state.className = `state ${cls}`;
  els.state.textContent = text;
}

// -------------------------------------------------------------- live mode

let sessionStart = 0;
let facing = "user";               // "user" (selfie) | "environment" (rear camera)
let wakeLock = null;

async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(window.isSecureContext
      ? "this browser has no camera access"
      : "the camera needs a secure (https) page. On a phone, start the server with ./scripts/run.sh --lan");
  }
  return navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, facingMode: { ideal: facing } },
    audio: false,
  });
}

async function startCamera() {
  els.camStart.disabled = true;
  try {
    await trackerReady;
    stream = await openCamera();
  } catch (err) {
    els.camStart.disabled = false;
    showBanner(`Camera unavailable: ${escapeHtml(err.message)}`);
    return;
  }
  await attachStream();
  els.placeholder.hidden = true;
  els.camStop.hidden = false;
  els.camFlip.hidden = !(await hasMultipleCameras());
  sessionStart = performance.now() / 1000;
  keepAwake();
  runLiveLoop();
}

async function attachStream() {
  els.video.srcObject = stream;
  els.video.muted = true;
  await els.video.play();
  // Mirror the selfie view only; the rear camera should look like the world.
  const settings = stream.getVideoTracks()[0]?.getSettings?.() || {};
  els.stage.classList.toggle("mirror", (settings.facingMode || facing) !== "environment");
  fitStage(els.video.videoWidth, els.video.videoHeight);
  tracker.reset();
  segmenter.reset();
}

async function flipCamera() {
  if (!stream) return;
  segmenter.flush();
  facing = facing === "user" ? "environment" : "user";
  stream.getTracks().forEach((t) => t.stop());
  try {
    stream = await openCamera();
    await attachStream();
  } catch (err) {
    showBanner(`Couldn't switch camera: ${escapeHtml(err.message)}`);
    stopCamera();
  }
}

async function hasMultipleCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === "videoinput").length > 1;
  } catch {
    return false;
  }
}

// Keep a phone screen from dimming while the camera is running.
async function keepAwake() {
  try { wakeLock = await navigator.wakeLock?.request("screen"); } catch { /* not supported */ }
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && stream && !wakeLock) keepAwake();
});

function stopCamera() {
  liveLoop++;
  segmenter.flush();
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  els.video.srcObject = null;
  els.stage.classList.remove("mirror");
  overlayCtx.clearRect(0, 0, els.overlay.width, els.overlay.height);
  els.placeholder.hidden = false;
  els.camStart.disabled = false;
  els.camStop.hidden = true;
  els.camFlip.hidden = true;
  wakeLock?.release().catch(() => {});
  wakeLock = null;
  fitStage();
  setRecording(false);
  updateState();
}

// Match the stage to the video's shape (portrait on phones), within limits.
function fitStage(w, h) {
  els.stage.style.aspectRatio = w && h ? `${w} / ${h}` : "";
}

function runLiveLoop() {
  const id = ++liveLoop;
  const v = els.video;
  const useRVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
  const step = () => {
    if (id !== liveLoop) return;
    const now = performance.now();
    handleFrame(now / 1000, now);
    useRVFC ? v.requestVideoFrameCallback(step) : requestAnimationFrame(step);
  };
  useRVFC ? v.requestVideoFrameCallback(step) : requestAnimationFrame(step);
}

function setMode(m) {
  segmenter.flush();
  segmenter.mode = m;
  segmenter.reset();
  els.modeAuto.classList.toggle("on", m === "auto");
  els.modeManual.classList.toggle("on", m === "manual");
  els.record.hidden = m !== "manual";
  updateState();
}

function setRecording(on) {
  if (segmenter.mode !== "manual" || !stream) on = false;
  if (on === segmenter.recording) return;
  on ? segmenter.startManual() : segmenter.stopManual();
  els.record.classList.toggle("on", on);
  updateState();
}

els.camStart.onclick = startCamera;
els.camStop.onclick = stopCamera;
els.camFlip.onclick = flipCamera;
els.modeAuto.onclick = () => setMode("auto");
els.modeManual.onclick = () => setMode("manual");
els.sensitivity.oninput = () => segmenter.setSensitivity(+els.sensitivity.value);
els.record.onpointerdown = () => setRecording(!segmenter.recording);
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !e.repeat && mode === "live" && segmenter.mode === "manual" && e.target.tagName !== "INPUT") {
    e.preventDefault();
    setRecording(true);
  }
});
window.addEventListener("keyup", (e) => {
  if (e.code === "Space" && mode === "live") setRecording(false);
});

// -------------------------------------------------------------- file mode

let currentFileName = "";
let fileUrl = null;

function loadFile(file) {
  if (!file || !file.type.startsWith("video/")) return;
  cancelFile();
  currentFileName = file.name;
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = URL.createObjectURL(file);
  els.video.srcObject = null;
  els.video.src = fileUrl;
  els.video.addEventListener("loadedmetadata", () => fitStage(els.video.videoWidth, els.video.videoHeight), { once: true });
  els.video.controls = false;
  els.placeholder.hidden = true;
  els.fileBar.hidden = false;
  els.filePlay.disabled = true;
  els.progressFill.style.width = "0";
  els.progressText.textContent = file.name;
  clearTranscript();
}

function seek(video, t) {
  return new Promise((resolve) => {
    const done = () => {
      // Wait until the frame at the new position is presented, but don't hang
      // if the browser never fires the callback for a paused video.
      const timer = setTimeout(resolve, 60);
      if ("requestVideoFrameCallback" in video) {
        video.requestVideoFrameCallback(() => { clearTimeout(timer); resolve(); });
      }
    };
    video.addEventListener("seeked", done, { once: true });
    video.currentTime = t;
  });
}

function cancelFile() {
  fileRunning = false;
}

async function runFile() {
  if (fileRunning) { cancelFile(); return; }
  await trackerReady;
  const v = els.video;
  if (!v.duration) await new Promise((r) => v.addEventListener("loadedmetadata", r, { once: true }));
  v.pause();
  v.controls = false;
  clearTranscript();
  tracker.reset();
  segmenter.mode = "auto";
  segmenter.reset();
  fileRunning = true;
  els.fileRun.textContent = "Stop";
  els.filePlay.disabled = true;
  els.srt.hidden = true;

  const total = Math.floor(v.duration * FPS);
  const base = tracker.lastTimestamp + 1000;
  const startedAt = performance.now();
  for (let i = 0; i < total && fileRunning; i++) {
    const t = i / FPS;
    await seek(v, t);
    handleFrame(t, base + t * 1000);
    if (i % 5 === 0) {
      els.progressFill.style.width = `${(100 * i) / total}%`;
      const speed = t / ((performance.now() - startedAt) / 1000 || 1);
      els.progressText.textContent = `${fmtTime(t)} / ${fmtTime(v.duration)} · ${speed.toFixed(1)}× realtime`;
    }
  }
  const finished = fileRunning;
  segmenter.flush();
  fileRunning = false;
  els.fileRun.textContent = "Read lips again";
  els.progressFill.style.width = finished ? "100%" : els.progressFill.style.width;
  els.progressText.textContent = finished ? "Tracking done — transcribing…" : "Stopped";
  await queue;
  await cleanupQueue;
  els.progressText.textContent = finished ? `Done · ${plural(lines.filter((l) => l.text).length, "line")}` : "Stopped";
  els.filePlay.disabled = false;
  els.srt.hidden = !lines.some((l) => l.text);
  overlayCtx.clearRect(0, 0, els.overlay.width, els.overlay.height);
  updateState();
  if (!lines.length && finished) showBanner("No speech detected. Make sure the speaker's face is visible, or raise the sensitivity.");
}

function playWithCaptions() {
  const v = els.video;
  v.controls = true;
  v.currentTime = 0;
  v.muted = false;
  v.play();
}

els.video.addEventListener("timeupdate", () => { if (mode === "file" && !fileRunning) showCaptionAt(els.video.currentTime); });
els.fileInput.onchange = (e) => loadFile(e.target.files[0]);
els.fileInput2.onchange = (e) => loadFile(e.target.files[0]);
els.fileRun.onclick = runFile;
els.filePlay.onclick = playWithCaptions;

els.stage.addEventListener("dragover", (e) => { if (mode === "file") { e.preventDefault(); els.stage.classList.add("drag"); } });
els.stage.addEventListener("dragleave", () => els.stage.classList.remove("drag"));
els.stage.addEventListener("drop", (e) => {
  els.stage.classList.remove("drag");
  if (mode !== "file") return;
  e.preventDefault();
  loadFile(e.dataTransfer.files[0]);
});

// ------------------------------------------------------------------- tabs

function setTab(next) {
  if (next === mode) return;
  if (mode === "live") stopCamera();
  if (mode === "file") { cancelFile(); els.video.pause(); }
  mode = next;
  els.tabLive.setAttribute("aria-selected", mode === "live");
  els.tabFile.setAttribute("aria-selected", mode === "file");
  els.phLive.hidden = mode !== "live";
  els.phFile.hidden = mode !== "file";
  els.liveControls.hidden = mode !== "live";
  currentFileName = "";
  fitStage();
  els.fileBar.hidden = true;
  els.video.removeAttribute("src");
  els.video.controls = false;
  els.video.load();
  els.placeholder.hidden = false;
  els.srt.hidden = true;
  clearTranscript();
  segmenter.mode = mode === "live" && els.modeManual.classList.contains("on") ? "manual" : "auto";
  segmenter.reset();
  updateState();
}
els.tabLive.onclick = () => setTab("live");
els.tabFile.onclick = () => setTab("file");

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ------------------------------------------------------------------- boot

checkServer();
trackerReady = tracker.init().catch((err) => {
  showBanner(`Face tracking failed to load: ${escapeHtml(err.message)}. Did <code>./scripts/setup.sh</code> finish?`);
  throw err;
});
updateState();

// Exposed for automated tests.
window.__lipreader = { uploads, tracker, segmenter, loadFile, runFile, get lines() { return lines; } };
