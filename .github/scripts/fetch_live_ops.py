#!/usr/bin/env python3
"""Copy the operator libraries of the live docs site into a directory.

Every Pages deployment replaces the whole site, so a build that only changes the
documentation must carry the published ``ops/`` tree over. This mirrors it from
the live site, checking every checksum. A missing tree (a 404) means nothing was
published yet and is skipped.

Usage:
    fetch_live_ops.py <assets_dir> <site_url>
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import urllib.error
import urllib.request

_MAX_BYTES = 1 << 30


def _get(url: str) -> bytes | None:
    """Return the body of ``url``, or ``None`` when the site answers 404."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            return response.read(_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _safe(name: str) -> str:
    """Reject names that would leave the target directory."""
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        msg = f"unsafe file name in the live index: {name!r}"
        raise ValueError(msg)
    return name


def _fetch_ops(public: pathlib.Path, base: str) -> int:
    body = _get(f"{base}/ops/manifest.json")
    if body is None:
        return 0
    count = 0
    for version, variants in json.loads(body).items():
        for cuda, manifest in variants.items():
            target = public / "ops" / _safe(version) / _safe(cuda)
            target.mkdir(parents=True, exist_ok=True)
            for entry in manifest.values():
                name = _safe(entry["file"])
                blob = _get(f"{base}/ops/{version}/{cuda}/{name}")
                if blob is None:
                    msg = f"{version}/{cuda}/{name} is in the live manifest but missing"
                    raise SystemExit(msg)
                if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
                    msg = f"checksum mismatch for the live {version}/{cuda}/{name}"
                    raise SystemExit(msg)
                (target / name).write_bytes(blob)
                count += 1
            (target / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    return count


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write(f"usage: {argv[0]} <assets_dir> <site_url>\n")
        return 2
    public = pathlib.Path(argv[1])
    base = argv[2].rstrip("/")
    public.mkdir(parents=True, exist_ok=True)
    libraries = _fetch_ops(public, base)
    sys.stdout.write(f"carried over {libraries} operator libraries\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
