// Face tracking + mouth cropping, done in the browser.
//
// Reproduces Auto-AVSR's preprocessing (preparation/detectors/*/video_process.py):
// 4 stable points (both eye centres, nose tip, mouth centre) are aligned by a
// similarity transform to a mean reference face in a 256x256 frame, and a 96x96
// patch around the aligned mouth centre is cut out and converted to grayscale.

import { FaceLandmarker, FilesetResolver } from "./vendor/vision_bundle.mjs";

export const CROP = 96;

// Stable points of Auto-AVSR's 20words_mean_face.npy, in the 256x256 frame:
// eye on image-left, eye on image-right, nose tip, mouth centre.
const REFERENCE = [
  [102.074, 94.272],
  [156.361, 93.578],
  [129.004, 135.903],
  [129.313, 157.823],
];

// Face-mesh landmark indices (MediaPipe 478-point topology).
const EYE_A = [33, 133, 159, 145, 160, 144, 158, 153];
const EYE_B = [263, 362, 386, 374, 387, 373, 385, 380];
const NOSE_TIP = 1;
const MOUTH = [13, 14, 61, 291, 0, 17];
const LIP_TOP = 13, LIP_BOTTOM = 14;
export const LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];
export const LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];

const SMOOTH_WINDOW = 7; // frames; Auto-AVSR uses +/-6 centred, we smooth causally

function mean(points) {
  let x = 0, y = 0;
  for (const p of points) { x += p[0]; y += p[1]; }
  return [x / points.length, y / points.length];
}

// Least-squares similarity transform (rotation + uniform scale + translation)
// mapping src -> dst. Returns [a, b, tx, ty]: x' = a x - b y + tx, y' = b x + a y + ty.
function similarity(src, dst) {
  const [sx, sy] = mean(src), [dx, dy] = mean(dst);
  let sxx = 0, sxy = 0, norm = 0;
  for (let i = 0; i < src.length; i++) {
    const ax = src[i][0] - sx, ay = src[i][1] - sy;
    const bx = dst[i][0] - dx, by = dst[i][1] - dy;
    sxx += ax * bx + ay * by;
    sxy += ax * by - ay * bx;
    norm += ax * ax + ay * ay;
  }
  const a = sxx / norm, b = sxy / norm;
  return [a, b, dx - (a * sx - b * sy), dy - (b * sx + a * sy)];
}

export class MouthTracker {
  constructor() {
    this.landmarker = null;
    this.history = [];
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = CROP;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    this.lastTimestamp = -1;
  }

  async init() {
    const fileset = await FilesetResolver.forVisionTasks("./vendor/wasm");
    const make = (delegate) => FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "./vendor/face_landmarker.task", delegate },
      runningMode: "VIDEO",
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try {
      this.landmarker = await make("GPU");
    } catch (err) {
      console.warn("GPU delegate unavailable, using CPU", err);
      this.landmarker = await make("CPU");
    }
  }

  reset() {
    this.history = [];
  }

  // Process one frame. `source` is a <video>, <canvas> or ImageBitmap.
  // Returns null when no face is found, else
  // { points: [[x,y]...] (pixels), crop: Uint8Array(96*96), openness }.
  process(source, timestampMs, width, height) {
    // MediaPipe requires strictly increasing timestamps in VIDEO mode.
    const ts = Math.max(Math.round(timestampMs), this.lastTimestamp + 1);
    this.lastTimestamp = ts;
    const result = this.landmarker.detectForVideo(source, ts);
    const face = result.faceLandmarks?.[0];
    if (!face) return null;

    const points = face.map((p) => [p.x * width, p.y * height]);
    let eyeA = mean(EYE_A.map((i) => points[i]));
    let eyeB = mean(EYE_B.map((i) => points[i]));
    if (eyeA[0] > eyeB[0]) [eyeA, eyeB] = [eyeB, eyeA];
    const stable = [eyeA, eyeB, points[NOSE_TIP], mean(MOUTH.map((i) => points[i]))];

    // Temporal smoothing (as in Auto-AVSR): average recent frames, then
    // re-centre on the current frame so translation stays exact.
    this.history.push(stable);
    if (this.history.length > SMOOTH_WINDOW) this.history.shift();
    const smoothed = stable.map((_, k) => mean(this.history.map((h) => h[k])));
    const [cx, cy] = mean(stable), [mx, my] = mean(smoothed);
    for (const p of smoothed) { p[0] += cx - mx; p[1] += cy - my; }

    const [a, b, tx, ty] = similarity(smoothed, REFERENCE);
    // Aligned mouth centre -> top-left of the 96x96 patch.
    const m = smoothed[3];
    const mouthX = a * m[0] - b * m[1] + tx, mouthY = b * m[0] + a * m[1] + ty;
    const ox = mouthX - CROP / 2, oy = mouthY - CROP / 2;

    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, CROP, CROP);
    ctx.setTransform(a, b, -b, a, tx - ox, ty - oy);
    ctx.drawImage(source, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, CROP, CROP).data;
    const crop = new Uint8Array(CROP * CROP);
    for (let i = 0, j = 0; i < crop.length; i++, j += 4) {
      crop[i] = Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]);
    }

    const eyeDist = Math.hypot(eyeB[0] - eyeA[0], eyeB[1] - eyeA[1]) || 1;
    const lt = points[LIP_TOP], lb = points[LIP_BOTTOM];
    const openness = Math.hypot(lt[0] - lb[0], lt[1] - lb[1]) / eyeDist;
    return { points, crop, openness };
  }
}

// Draw lip outline over a frame drawn in `ctx` (same pixel space as `points`).
export function drawLips(ctx, points, color = "#3ee6b4") {
  ctx.lineWidth = Math.max(1.5, ctx.canvas.width / 400);
  ctx.strokeStyle = color;
  for (const ring of [LIPS_OUTER, LIPS_INNER]) {
    ctx.beginPath();
    ring.forEach((idx, k) => {
      const [x, y] = points[idx];
      k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
  }
}

// Paint a grayscale crop into a canvas (for the "what the model sees" view).
export function paintCrop(canvas, crop) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(CROP, CROP);
  for (let i = 0, j = 0; i < crop.length; i++, j += 4) {
    img.data[j] = img.data[j + 1] = img.data[j + 2] = crop[i];
    img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
