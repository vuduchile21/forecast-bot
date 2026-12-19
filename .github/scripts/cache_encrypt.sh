#!/usr/bin/env bash
# QA5 N-05: encrypt-then-MAC the private cache for actions/cache. Runs from the repo root.
set -euo pipefail
blob=.forecast_cache.tar.enc
rm -f "$blob"
if [ -z "${FORECAST_CACHE_KEY:-}" ]; then
  echo "::error::secrets.FORECAST_CACHE_KEY is unset: the private cache is NOT saved"
  echo "ready=false" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 1
fi
if [ ! -d "${CACHE_DIR:-.forecast_cache}" ]; then
  echo "ready=false" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 0
fi
tar -czf - "${CACHE_DIR:-.forecast_cache}" | openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt \
  -pass env:FORECAST_CACHE_KEY -out "$blob"
python3 .github/scripts/cache_seal.py seal "$blob"
echo "ready=true" >> "${GITHUB_OUTPUT:-/dev/null}"
