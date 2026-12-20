# Lip Reader

Reads lips from your **webcam in real time** or from **any video file**, with no audio.
It turns mouth movements into English text.

- **Live camera.** Talk silently (or out loud, since audio is never used) and each sentence appears
  in the transcript and as a caption. Speech is detected from lip motion. A push-to-talk mode
  (hold <kbd>Space</kbd>) is also available.
- **Video file.** Drop in a clip with a visible speaker. You get a timestamped transcript, playback
  with burned-in captions, and an `.srt` subtitle export.
- **What the model sees.** A live view of the aligned mouth crop that is fed to the network.

## How it works

```
 browser (web/)                                        server (server/)
 ┌───────────────────────────────────────────┐        ┌────────────────────────────────┐
 │ MediaPipe Face Landmarker (478 points)    │        │ Auto-AVSR visual speech model  │
 │  → align face to a reference (similarity) │  POST  │  3D-CNN/ResNet-18 front end    │
 │  → 96×96 grayscale mouth crop             │ ─────► │  → Conformer encoder           │
 │  → lip-motion speech detector             │ 25 fps │  → Transformer decoder + CTC   │
 │  → utterance resampled to 25 fps          │ ◄───── │  → beam search → text          │
 └───────────────────────────────────────────┘  text  └────────────────────────────────┘
```

The recognizer is **[Auto-AVSR](https://github.com/mpc001/auto_avsr)** (Ma et al., ICASSP 2023,
Apache-2.0). The default checkpoint, `vsr_trlrs2lrs3vox2avsp_base`, scores **20.3% word error rate**
on the LRS3 benchmark, close to the state of the art for lip reading. The browser reproduces
Auto-AVSR's own mouth-cropping preprocessing (`web/mouth.js`), so the model gets the input it was
trained on. Only small grayscale mouth crops are sent to the server. Video and audio never leave
the browser.

## Setup

You need Python 3.10+, Node/npm (used only to fetch the MediaPipe web bundle), git and curl.

```bash
./scripts/setup.sh     # venv + deps, Auto-AVSR code, ~1 GB model weights, MediaPipe assets
./scripts/run.sh       # http://127.0.0.1:8000
```

Open http://127.0.0.1:8000 in Chrome, Edge or Firefox. The camera needs `localhost` or HTTPS.

If the Google Drive download in `setup.sh` fails (Drive sometimes rate-limits), download the
checkpoint by hand from the [Auto-AVSR model zoo](https://github.com/mpc001/auto_avsr#model-zoo)
and put it in `models/`.

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LIPREAD_DEVICE` | `cuda` → `mps` → `cpu` | Torch device |
| `LIPREAD_BEAM` | 40 on GPU, 10 on CPU | Beam size: larger is slightly more accurate but slower |
| `LIPREAD_WEIGHTS` | best model found in `models/` | Path to a `.pth` checkpoint |
| `LIPREAD_MODEL` | `vsr_trlrs2lrs3vox2avsp_base` | Which checkpoint `setup.sh` downloads |
| `LIPREAD_MAX_SECONDS` | 30 | Longest clip accepted per request |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server address (`run.sh`) |

A GPU makes transcription close to instant. On a CPU, expect a few seconds per sentence.

## Getting good results

Lip reading is much harder than speech recognition, even for people: many sounds look the same
on the lips (/p/, /b/, /m/). Expect some errors and help the model by:

- facing the camera with the mouth fully visible and evenly lit from the front;
- speaking naturally in English, in full sentences (the model uses context);
- in Auto mode, pausing briefly between sentences. If speech isn't picked up, raise
  **Sensitivity** (the marker on the lip-motion meter is the trigger level).

## Project layout

```
server/app.py        FastAPI: /api/status, /api/transcribe, serves web/
server/vsr.py        Model loading, preprocessing, beam-search decoding
web/mouth.js         Face tracking + Auto-AVSR-compatible mouth crop
web/segmenter.js     Lip-motion speech detection, 25 fps resampling
web/app.js           UI: live camera, video files, transcript, captions, .srt
scripts/setup.sh     Fetches deps, model code (pinned commit), weights, MediaPipe
```

## API

`POST /api/transcribe?frames=N` takes a raw body of `N × 96 × 96` uint8 grayscale mouth crops at
25 fps and returns `{"text": "...", "frames": N, "seconds": 0.42}`.

## Credits and licences

- Auto-AVSR model and code by Pingchuan Ma et al. (Imperial College London), Apache-2.0. It is
  fetched by `setup.sh` and is not vendored here.
- MediaPipe Face Landmarker by Google, Apache-2.0.
