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

In live mode, while you are still speaking, the browser sends the utterance so far about once a
second and shows the result as a faded caption (*live preview*). The final line replaces it once
you stop. A preview is skipped while the server is busy, so on a slow computer previews just come
less often and never delay the final transcript.

## Setup

You need Python 3.10+, Node/npm (used only to fetch the MediaPipe web bundle), git and curl.

```bash
./scripts/setup.sh     # venv + deps, Auto-AVSR code, ~1 GB model weights, MediaPipe assets
./scripts/run.sh       # http://127.0.0.1:8000
```

Open http://127.0.0.1:8000 in Chrome, Edge or Firefox. The camera needs `localhost` or HTTPS.

### On your phone

The model is too large to run on a phone (about 1 GB), so the phone works as the camera and screen
while your computer does the lip reading over Wi-Fi:

```bash
./scripts/run.sh --lan
```

This prints an `https://192.168.x.x:8000` address and a QR code. Scan it with the phone (on the same
Wi-Fi). Phones only allow the camera on secure pages, so the server uses a self-signed certificate,
and the phone warns about it once:

- **iPhone (Safari):** *Show Details → visit this website*
- **Android (Chrome):** *Advanced → Proceed*

On the phone:

- Tap the **⟲ camera button** on the video to switch to the back camera and read someone else's lips.
- **Push to talk** becomes tap to start and tap to stop.
- The screen stays awake while the camera runs.
- **Video file** lets you pick a clip from your camera roll or record a new one.
- Use *Share → Add to Home Screen* (iPhone) or *Install app* (Android) to get an app icon.

**Windows (WSL) shortcut:** run `./scripts/windows-shortcut.sh` once. It puts a **Lip Reader** icon
on your Windows desktop that starts the server with `--lan`; close its window to stop. If you use an
API key for the AI clean-up, put `export ANTHROPIC_API_KEY=...` in `~/.lipreader-env`, and the
shortcut will load it.

If the phone can't connect, check that both devices are on the same network and that your computer's
firewall allows incoming connections on port 8000.

If the Google Drive download in `setup.sh` fails (Drive sometimes rate-limits), download the
checkpoint by hand from the [Auto-AVSR model zoo](https://github.com/mpc001/auto_avsr#model-zoo)
and put it in `models/`.

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LIPREAD_DEVICE` | `cuda` → `mps` → `cpu` | Torch device |
| `LIPREAD_BEAM` | 40 on GPU, 5 on CPU | Beam size: larger is slightly more accurate but slower |
| `LIPREAD_INT8` | `1` | On CPU, use int8 weights (about 2× faster, same accuracy). `0` to turn off |
| `LIPREAD_WEIGHTS` | best model found in `models/` | Path to a `.pth` checkpoint |
| `LIPREAD_MODEL` | `vsr_trlrs2lrs3vox2avsp_base` | Which checkpoint `setup.sh` downloads |
| `LIPREAD_MAX_SECONDS` | 30 | Longest clip accepted per request |
| `HOST` / `PORT` | `127.0.0.1` / `8000` (`0.0.0.0` with `--lan`) | Server address (`run.sh`) |

A GPU makes transcription close to instant. On a CPU, expect a few seconds per sentence.

## AI clean-up (optional)

Lip reading confuses sounds that look the same on the lips (p/b/m, f/v, t/d/n…), so raw
transcripts often contain look-alike words ("Bimbo f2 now"). With AI clean-up on, each line is
sent to Claude, which replaces the look-alike words with the sentence the speaker most likely
said, using the previous lines as context. The raw line appears first. The corrected line replaces
it a moment later, with what the lip reader originally saw shown underneath in grey.

To turn it on, give the server Claude credentials, then restart it:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

An **AI clean-up** switch then appears next to the transcript. Things to know:

- Only the transcript text is sent to Anthropic, never video. The default model, Claude Opus 5.6,
  requires 30-day data retention on your Claude account.
- It's billed to your Claude account, roughly a cent per sentence (an estimate).
- `LIPREAD_CLEANUP=0` turns it off. `LIPREAD_CLEANUP_MODEL` picks a different Claude model.
  `LIPREAD_CLEANUP_EFFORT` (default `low`) sets how hard it thinks.



Lip reading is much harder than speech recognition, even for people: many sounds look the same
on the lips (/p/, /b/, /m/). Expect some errors and help the model by:

- facing the camera with the mouth fully visible and evenly lit from the front;
- speaking naturally in English, in full sentences (the model uses context);
- in Auto mode, pausing briefly between sentences. If speech isn't picked up, raise
  **Sensitivity** (the marker on the lip-motion meter is the trigger level).

## Project layout

```
server/app.py        FastAPI: /api/status, /api/transcribe, /api/cleanup, serves web/
server/vsr.py        Model loading, preprocessing, beam-search decoding
server/lan.py        --lan mode: self-signed HTTPS certificate, URL + QR code
server/cleanup.py    Optional AI clean-up of transcript lines with Claude
web/mouth.js         Face tracking + Auto-AVSR-compatible mouth crop
web/segmenter.js     Lip-motion speech detection, 25 fps resampling
web/app.js           UI: live camera, video files, transcript, captions, .srt
scripts/setup.sh     Fetches deps, model code (pinned commit), weights, MediaPipe
scripts/run.sh       Starts the server (--lan for phones on your Wi-Fi)
scripts/windows-shortcut.sh  WSL: desktop icon that runs run.sh --lan
```

## API

`POST /api/transcribe?frames=N` takes a raw body of `N × 96 × 96` uint8 grayscale mouth crops at
25 fps and returns `{"text": "...", "frames": N, "seconds": 0.42}`.

## Credits and licences

- Auto-AVSR model and code by Pingchuan Ma et al. (Imperial College London), Apache-2.0. It is
  fetched by `setup.sh` and is not vendored here.
- MediaPipe Face Landmarker by Google, Apache-2.0.
