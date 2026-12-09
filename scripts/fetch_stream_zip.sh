#!/usr/bin/env bash
# Stream a zip from the pixelSplat dataset server and extract it while it downloads.
# The server ignores HTTP Range requests, so a broken transfer cannot resume; the
# whole stream is retried instead, overwriting files that were already extracted.
#
# Usage: fetch_stream_zip.sh URL DEST_DIR LOG_FILE
set -uo pipefail

url=$1
dest=$2
log=$3
# bsdtar (libarchive) can extract a zip from a pipe; unzip cannot. Set BSDTAR if it is not on PATH
# (conda's base environment ships one next to the conda binary).
bsdtar=${BSDTAR:-$(command -v bsdtar || echo "${CONDA_EXE%/*}/bsdtar")}

mkdir -p "$dest"
for attempt in 1 2 3; do
  echo "[$(date -Is)] attempt $attempt: $url -> $dest" >> "$log"
  # No --retry: a mid-stream retry would resend bytes from the start into the pipe.
  # Abort if the transfer stays below 10 kB/s for 5 minutes.
  curl -sS --fail --speed-limit 10000 --speed-time 300 "$url" 2>>"$log" \
    | "$bsdtar" -xf - -C "$dest" 2>>"$log"
  status=("${PIPESTATUS[@]}")
  if [[ ${status[0]} -eq 0 && ${status[1]} -eq 0 ]]; then
    echo "[$(date -Is)] done" >> "$log"
    exit 0
  fi
  echo "[$(date -Is)] failed: curl=${status[0]} bsdtar=${status[1]}" >> "$log"
  sleep 60
done
exit 1
