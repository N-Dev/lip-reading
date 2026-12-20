---
title: Lip Reader
emoji: 👄
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Read lips from your camera or a video, no audio needed
---

# Lip Reader

Reads lips from your camera in real time, or from a video, and turns them into English text, with no
audio. Works on phones: open the app link directly and allow camera access.

Face tracking and mouth cropping run in your browser, so your video never leaves your device. Only
small grayscale mouth crops are sent to this Space, where the
[Auto-AVSR](https://github.com/mpc001/auto_avsr) visual speech recognition model (Apache-2.0)
transcribes them.

Lip reading is hard even for the best models. For good results, face the camera in good light,
keep your mouth visible and speak naturally in English.
