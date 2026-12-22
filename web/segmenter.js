// Splits a stream of mouth crops into utterances using lip motion alone, and
// resamples each utterance to the 25 fps the model was trained on.

import { CROP } from "./mouth.js";

export const FPS = 25;

const PRE_ROLL = 0.5;    // s of video kept before speech onset
const POST_ROLL = 0.3;   // s kept after the lips go still
const END_SILENCE = 0.7; // s of stillness that ends an utterance
const MIN_LENGTH = 0.6;  // s; shorter bursts are ignored
const MAX_FACE_GAP = 0.5;// s without a face before an utterance is closed

// Resample timestamped crops to a fixed frame rate (nearest frame).
export function resample(frames, fps = FPS) {
  const t0 = frames[0].t, t1 = frames[frames.length - 1].t;
  const n = Math.max(1, Math.round((t1 - t0) * fps) + 1);
  const out = new Uint8Array(n * CROP * CROP);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i / fps;
    while (j + 1 < frames.length && Math.abs(frames[j + 1].t - t) <= Math.abs(frames[j].t - t)) j++;
    out.set(frames[j].crop, i * CROP * CROP);
  }
  return { start: t0, end: t1, count: n, data: out };
}

export class Segmenter {
  // onSegment({start, end, count, data}) is called for each finished utterance.
  constructor({ onSegment, maxLength = 12 }) {
    this.onSegment = onSegment;
    this.maxLength = maxLength;
    this.threshold = 0.012;
    this.mode = "auto";            // "auto" | "manual"
    this.reset();
  }

  reset() {
    this.buffer = [];              // pre-roll (idle) or current utterance
    this.speaking = false;
    this.recording = false;        // manual mode
    this.prevOpen = null;
    this.prevT = null;
    this.activity = 0;
    this.hot = 0;                  // consecutive active frames
    this.lastActiveT = 0;
    this.lastFaceT = 0;
    this.utterance = (this.utterance || 0) + 1;
  }

  // Sensitivity 0..1 -> motion threshold (higher sensitivity = lower threshold).
  setSensitivity(s) {
    this.threshold = 0.03 * Math.pow(0.12, s);
  }

  startManual() { this.buffer = []; this.recording = true; }
  stopManual() {
    this.recording = false;
    this._emit(this.buffer);
    this.buffer = [];
  }

  // Feed one frame. `sample` is the MouthTracker result or null (no face).
  push(t, sample) {
    if (!sample) return this._noFace(t);
    this.lastFaceT = t;

    const dt = this.prevT === null ? 1 / FPS : Math.max(1e-3, t - this.prevT);
    const motion = this.prevOpen === null ? 0 : Math.abs(sample.openness - this.prevOpen) * (1 / FPS) / dt;
    this.prevOpen = sample.openness;
    this.prevT = t;
    this.activity = 0.6 * this.activity + 0.4 * motion;

    const frame = { t, crop: sample.crop };
    if (this.mode === "manual") {
      if (this.recording) {
        this.buffer.push(frame);
        if (t - this.buffer[0].t >= this.maxLength) this._cut();
      }
      return;
    }

    const active = this.activity > this.threshold;
    this.hot = active ? this.hot + 1 : 0;
    if (active) this.lastActiveT = t;
    this.buffer.push(frame);

    if (!this.speaking) {
      while (this.buffer.length && t - this.buffer[0].t > PRE_ROLL) this.buffer.shift();
      if (this.hot >= 3) this.speaking = true;
      return;
    }
    if (t - this.lastActiveT > END_SILENCE) {
      const end = this.lastActiveT + POST_ROLL;
      this._emit(this.buffer.filter((f) => f.t <= end));
      this.buffer = this.buffer.filter((f) => f.t > end && t - f.t <= PRE_ROLL);
      this.speaking = false;
    } else if (t - this.buffer[0].t >= this.maxLength) {
      this._cut();
    }
  }

  // Close the utterance (if any), e.g. when the video ends.
  flush() {
    if (this.speaking || this.recording) this._emit(this.buffer);
    this.buffer = [];
    this.speaking = false;
  }

  // The utterance so far (for live preview captions), or null when idle.
  snapshot() {
    if (!(this.speaking || this.recording) || !this.buffer.length) return null;
    if (this.buffer[this.buffer.length - 1].t - this.buffer[0].t < MIN_LENGTH) return null;
    return { ...resample(this.buffer), utterance: this.utterance };
  }

  get state() {
    if (this.mode === "manual") return this.recording ? "recording" : "idle";
    return this.speaking ? "speaking" : "idle";
  }

  _cut() {
    // Hit the length limit mid-speech: send what we have and keep going.
    this._emit(this.buffer);
    this.buffer = this.buffer.slice(-3);
  }

  _noFace(t) {
    if ((this.speaking || this.recording) && this.buffer.length) {
      if (t - this.lastFaceT <= MAX_FACE_GAP) {
        // Brief tracking dropout: repeat the last crop.
        this.buffer.push({ t, crop: this.buffer[this.buffer.length - 1].crop });
        return;
      }
      if (this.speaking) this.flush();
    }
    if (!this.speaking && !this.recording) this.buffer = [];
    this.prevOpen = null;
    this.hot = 0;
  }

  _emit(frames) {
    this.utterance++;              // stale previews of this utterance are dropped
    if (!frames.length) return;
    if (frames[frames.length - 1].t - frames[0].t < MIN_LENGTH) return;
    this.onSegment(resample(frames));
  }
}
