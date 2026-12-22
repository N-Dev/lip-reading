#!/usr/bin/env bash
# WSL only: put a "Lip Reader" icon on the Windows desktop that starts the
# app for phones on your Wi-Fi (./scripts/run.sh --lan). Run once:
#   ./scripts/windows-shortcut.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! grep -qi microsoft /proc/version 2>/dev/null; then
  echo "This is for Windows (WSL) only." >&2; exit 1
fi
command -v powershell.exe >/dev/null || { echo "Can't reach Windows (powershell.exe not found)." >&2; exit 1; }

# The real Desktop folder (it may live in OneDrive).
WIN_DESKTOP="$(powershell.exe -NoProfile -Command '[Environment]::GetFolderPath("Desktop")' | tr -d '\r')"
DESKTOP="$(wslpath -u "$WIN_DESKTOP")"
DISTRO="${WSL_DISTRO_NAME:-Ubuntu}"
BAT="$DESKTOP/Lip Reader.bat"

# Pass an API key or other settings through? Put `export NAME=value` lines in
# ~/.lipreader-env; the launcher reads that file if it exists.
printf '%s\r\n' \
  '@echo off' \
  'title Lip Reader - close this window to stop' \
  'echo Starting Lip Reader... on your phone, open the link or scan the QR code below.' \
  "wsl.exe -d \"$DISTRO\" --cd \"$ROOT\" -e bash -lc \"[ -f ~/.lipreader-env ] && . ~/.lipreader-env; ./scripts/run.sh --lan\"" \
  'echo.' \
  'echo Lip Reader stopped.' \
  'pause' > "$BAT"

echo "Created: $WIN_DESKTOP\\Lip Reader.bat"
echo "Double-click it to start the app; close its window to stop."
