#!/usr/bin/env python3
"""Write the aggregate manifest of the operator libraries the docs site hosts.

The site serves ``ops/<pkgver>/<cuXXX>/`` (stable-ABI ``.so`` files and a
per-directory ``manifest.json``), which ``core/build.py::_try_download_prebuilt``
fetches at runtime for the generic (PyPI) install. This script merges those
per-directory manifests into ``ops/manifest.json``, the file the carry-over of
the next deployment reads.

Usage:
    build_ops_index.py <assets_dir>

The wheels are not handled here: Docyard writes their PEP 503 index from the
GitHub release assets (see ``write_python_index.py``).
"""

from __future__ import annotations

import json
import pathlib
import sys


def aggregate_ops(assets: pathlib.Path) -> dict[str, dict]:
    """Write ``ops/manifest.json`` aggregating every per-directory manifest."""
    ops = assets / "ops"
    agg: dict[str, dict] = {}
    if ops.is_dir():
        for manifest in sorted(ops.rglob("manifest.json")):
            rel = manifest.parent.relative_to(ops).parts
            if len(rel) != 2:
                continue
            version, cuda = rel
            agg.setdefault(version, {})[cuda] = json.loads(
                manifest.read_text(encoding="utf-8")
            )
        (ops / "manifest.json").write_text(
            json.dumps(agg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return agg


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write(f"usage: {argv[0]} <assets_dir>\n")
        return 2
    assets = pathlib.Path(argv[1])
    assets.mkdir(parents=True, exist_ok=True)
    agg = aggregate_ops(assets)
    sys.stdout.write(f"operator library versions: {sorted(agg)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
