#!/bin/bash
# Waits for Redivis's weekly download limit (2 TB, set by AIMI) to reset, then starts scripts/wd_download.sh.
# Every 2 h it asks for a whole remaining zip without following the redirect: 402 = still over the limit,
# 302 = allowed again. Nothing is downloaded by the check.
# Usage: nohup scripts/wd_resume_when_allowed.sh >> /Volumes/sumitjha/download.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
URL=https://redivis.com/api/v1/rawFiles/wsd7-dfmfh1htc.rydOGoqVW3UPS_vKHY8wcA  # chunk 3, 156 GB: the biggest left
log() { echo "$(date '+%m-%d %H:%M:%S') watcher: $*"; }
log "waiting for the Redivis weekly limit to reset; asking every 2 h"
while :; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 -H "Range: bytes=0-" \
    -H "Authorization: Bearer $(cat ~/.secrets/redivis_token)" "$URL")
  if [ "$code" = 302 ]; then
    if [ ! -d /Volumes/sumitjha ]; then
      log "Redivis allows downloads again, but the WD drive is not mounted; asking again in 2 h"
    elif pgrep -f "scripts/wd_download.sh" > /dev/null; then
      log "download already running; done"; exit 0
    else
      log "Redivis allows downloads again: starting scripts/wd_download.sh"
      nohup caffeinate -is scripts/wd_download.sh >> /Volumes/sumitjha/download.log 2>&1 &
      exit 0
    fi
  else
    log "Redivis answers $code (402 = weekly limit still reached)"
  fi
  sleep 7200
done
