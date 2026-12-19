#!/usr/bin/env bash
# QA5 N-05: encrypt-then-MAC the private cache for actions/cache. Runs from the repo root.
# Round 2: the loop also calls this after every bot run (a mid-run snapshot). The new blob is built beside the old one
# and moved over it only once it is complete and sealed, so a failed encrypt leaves the last good snapshot in place.
set -euo pipefail
blob=.forecast_cache.tar.enc
tmp="${blob}.tmp"
if [ -z "${FORECAST_CACHE_KEY:-}" ]; then
  echo "::error::secrets.FORECAST_CACHE_KEY is unset: the private cache is NOT saved"
  echo "ready=false" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 1
fi
if [ ! -d "${CACHE_DIR:-.forecast_cache}" ]; then
  echo "ready=$([ -s "$blob" ] && echo true || echo false)" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 0
fi
rm -rf "$tmp"
if ! { tar -czf - "${CACHE_DIR:-.forecast_cache}" | openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt \
    -pass env:FORECAST_CACHE_KEY -out "$tmp" && python3 .github/scripts/cache_seal.py seal "$tmp"; }; then
  rm -rf "$tmp" 2>/dev/null || true
  echo "::error::encrypting the private cache failed; the last good snapshot (if any) is kept"
  echo "ready=$([ -s "$blob" ] && echo true || echo false)" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 1
fi
mv -f "$tmp" "$blob"
echo "ready=true" >> "${GITHUB_OUTPUT:-/dev/null}"
