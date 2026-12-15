"""Run the docs site's Python examples on CPU, so the pages cannot drift from the API.

Blocks of one page run in document order against one namespace, as a reader would
paste them. The CPU rewrites and the skips for downloads and missing extras are the
ones the README test applies.
"""

from __future__ import annotations

import pathlib

import pytest

from tests.deformops.test_readme import (
    _BLOCK,
    _NEEDS_NETWORK,
    _missing_extras,
    _runnable,
)

_DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs"


def _pages() -> list[pathlib.Path]:
    if not _DOCS.is_dir():
        return []
    return sorted(_DOCS.rglob("*.md"))


def _blocks(page: pathlib.Path) -> list[str]:
    return [m.group(1) for m in _BLOCK.finditer(page.read_text(encoding="utf-8"))]


_PAGES_WITH_EXAMPLES = [page for page in _pages() if _blocks(page)]


def test_the_docs_have_examples_to_check() -> None:
    """The extraction matches the pages that carry examples."""
    if not _DOCS.is_dir():
        pytest.skip("running outside a source checkout; docs/ is not shipped")
    assert len(_PAGES_WITH_EXAMPLES) >= 8, (
        f"only {len(_PAGES_WITH_EXAMPLES)} docs pages have python blocks; the "
        f"extraction or the page layout changed"
    )


@pytest.mark.parametrize(
    "page",
    [
        pytest.param(page, id=str(page.relative_to(_DOCS)))
        for page in _PAGES_WITH_EXAMPLES
    ],
)
def test_docs_examples_run(page: pathlib.Path) -> None:
    """Every example of a page runs, skipping downloads and missing extras."""
    namespace: dict[str, object] = {"__name__": "docs_example"}
    exec(compile("import torch", "<docs>", "exec"), namespace)  # noqa: S102
    ran = 0
    for index, source in enumerate(_blocks(page)):
        code = compile(_runnable(source), f"<{page.name} block {index}>", "exec")
        if _NEEDS_NETWORK in source or _missing_extras(source):
            continue
        try:
            exec(code, namespace)  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            pytest.fail(
                f"{page.relative_to(_DOCS)} python block {index} failed: "
                f"{type(exc).__name__}: {exc}\n--- block ---\n{source}"
            )
        ran += 1
    if not ran:
        pytest.skip(
            "every example of this page downloads weights or needs a missing extra"
        )
