#!/usr/bin/env python3
"""Authenticate the forecast loop's encrypted cache blob (QA5 N-05). Stdlib only: runs before ``uv sync``.

``openssl enc -aes-256-cbc`` is not authenticated: a flipped or truncated blob decrypts to garbage (or, with a
lucky padding byte, to a wrong archive) without an error. This adds encrypt-then-MAC: ``seal`` appends an
HMAC-SHA256 tag over the ciphertext, ``open`` checks it in constant time and writes the ciphertext to stdout
only when it verifies. The MAC key is derived from ``FORECAST_CACHE_KEY`` with a fixed label, so it never
equals the encryption passphrase. Exit 2 when the key is unset, 3 when the tag does not verify.

Usage:  cache_seal.py seal BLOB        (in place)
        cache_seal.py open BLOB > ct   (verified ciphertext on stdout)
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sys
from pathlib import Path

KEY_ENV = "FORECAST_CACHE_KEY"
LABEL = b"forecast-cache-mac-v1"
TAG_LEN = 32


def _mac_key(secret: str) -> bytes:
    return hmac.new(secret.encode(), LABEL, hashlib.sha256).digest()


def seal(data: bytes, secret: str) -> bytes:
    return data + hmac.new(_mac_key(secret), data, hashlib.sha256).digest()


def open_sealed(blob: bytes, secret: str) -> bytes | None:
    """The ciphertext, or None when the blob is too short or its tag does not verify."""
    if len(blob) < TAG_LEN:
        return None
    data, tag = blob[:-TAG_LEN], blob[-TAG_LEN:]
    expected = hmac.new(_mac_key(secret), data, hashlib.sha256).digest()
    return data if hmac.compare_digest(tag, expected) else None


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("seal", "open"):
        print(__doc__, file=sys.stderr)
        return 64
    secret = os.environ.get(KEY_ENV, "")
    if not secret:
        print(f"{KEY_ENV} is unset", file=sys.stderr)
        return 2
    path = Path(argv[2])
    if argv[1] == "seal":
        path.write_bytes(seal(path.read_bytes(), secret))
        return 0
    data = open_sealed(path.read_bytes(), secret)
    if data is None:
        print("cache blob failed authentication (tampered, truncated, wrong key or a pre-MAC blob)", file=sys.stderr)
        return 3
    sys.stdout.buffer.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
