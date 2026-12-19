#!/usr/bin/env bash
# QA5 N-05: restore the private cache, failing SHUT (see the workflow step). Runs from the repo root.
set -euo pipefail
blob=.forecast_cache.tar.enc
if [ -z "${FORECAST_CACHE_KEY:-}" ]; then
  echo "::error::secrets.FORECAST_CACHE_KEY is unset: the comment queue and publication state cannot be kept; not forecasting"
  exit 1
fi
[ -f "$blob" ] || { echo "no private cache yet; starting empty"; exit 0; }
ct="${RUNNER_TEMP:-/tmp}/forecast_cache.ct"
ok=true
if ! python3 .github/scripts/cache_seal.py open "$blob" > "$ct"; then
  ok=false
elif ! openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:FORECAST_CACHE_KEY -in "$ct" | tar -xzf -; then
  ok=false
fi
rm -f "$blob" "$ct"
if [ "$ok" != true ]; then
  if [ "${FORECAST_CACHE_RESET:-false}" = "true" ]; then
    echo "::warning::the private cache failed authentication or decryption; vars.FORECAST_CACHE_RESET=true, starting empty"
    rm -rf .forecast_cache
    exit 0
  fi
  echo "::error::the private cache failed authentication or decryption; not forecasting (set vars.FORECAST_CACHE_RESET=true for one run to start empty)"
  exit 1
fi
