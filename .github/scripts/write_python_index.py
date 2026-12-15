#!/usr/bin/env python3
"""Append the wheel index of the docs site to ``docyard.toml``.

The per-CUDA wheels live as GitHub release assets, which hold their checksums.
Docyard writes a PEP 503 index that links to them, one tree per CUDA version,
served at ``<site>/whl/<cuXXX>/``. This script lists the releases and appends one
``[[python.packages]]`` table per CUDA version to the config, so the index always
matches what the releases hold.

Usage:
    write_python_index.py <docyard.toml> <owner/repo>

``GITHUB_TOKEN`` is used when set, which raises the rate limit.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.request

_WHEEL_RE = re.compile(r"^deformops-[^-]+\+(cu\d{3})-.+\.whl$")


def _get(url: str) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(  # noqa: S310
        url, headers={"Accept": "application/vnd.github+json"}
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        # HTTP header names are case-insensitive; look them up in lower case.
        headers = {name.lower(): value for name, value in response.headers.items()}
        return response.read(), headers


def _releases(repo: str) -> list[dict]:
    url: str | None = f"https://api.github.com/repos/{repo}/releases?per_page=100"
    releases: list[dict] = []
    while url:
        body, headers = _get(url)
        releases.extend(json.loads(body))
        match = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("link", ""))
        url = match.group(1) if match else None
    return releases


def _sha256(asset: dict) -> str:
    digest = asset.get("digest") or ""
    if digest.startswith("sha256:"):
        return digest.removeprefix("sha256:")
    body, _ = _get(asset["browser_download_url"])
    return hashlib.sha256(body).hexdigest()


def _toml_string(value: str) -> str:
    return json.dumps(value)


def collect(repo: str) -> dict[str, list[dict[str, str]]]:
    """Return ``{cuXXX: [{filename, url, sha256}]}`` over every published release."""
    by_cuda: dict[str, list[dict[str, str]]] = {}
    for release in _releases(repo):
        if release.get("draft") or release.get("prerelease"):
            continue
        for asset in release.get("assets", []):
            match = _WHEEL_RE.match(asset["name"])
            if not match:
                continue
            by_cuda.setdefault(match.group(1), []).append(
                {
                    "filename": asset["name"],
                    "url": asset["browser_download_url"],
                    "sha256": _sha256(asset),
                }
            )
    return by_cuda


def render(by_cuda: dict[str, list[dict[str, str]]]) -> str:
    blocks: list[str] = []
    for cuda, wheels in sorted(by_cuda.items()):
        lines = [
            "[[python.packages]]",
            'name = "deformops"',
            f"index_path = {_toml_string(cuda)}",
            "prebuilt = [",
        ]
        lines.extend(
            f"  {{ filename = {_toml_string(w['filename'])}, "
            f"url = {_toml_string(w['url'])}, "
            f"sha256 = {_toml_string(w['sha256'])} }},"
            for w in sorted(wheels, key=lambda w: w["filename"])
        )
        lines.append("]")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write(f"usage: {argv[0]} <docyard.toml> <owner/repo>\n")
        return 2
    config = pathlib.Path(argv[1])
    by_cuda = collect(argv[2])
    text = render(by_cuda)
    if text:
        with config.open("a", encoding="utf-8") as handle:
            handle.write("\n" + text)
    sys.stdout.write(f"wheel index trees: {sorted(by_cuda)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
