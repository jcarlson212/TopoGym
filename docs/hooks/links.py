"""MkDocs hook: links that leave docs/ point at GitHub instead.

The docs are written to be read on GitHub too, so they link to repository
files outside ``docs/`` (``../README.md``, ``../topogym/spec.py``, ...).
On the website those files do not exist; this rewrites such relative
links to their ``github.com/.../blob/main/...`` (or ``tree``) URLs before
the page is rendered. Links inside ``docs/`` are left to MkDocs.
"""

from __future__ import annotations

import posixpath
import re

REPO = "https://github.com/jcarlson212/TopoGym"
_LINK = re.compile(r"(\]\()([^)\s]+)(\))")


def _rewrite(page_dir: str, target: str) -> str | None:
    if re.match(r"^[a-z]+:|^#|^/", target):
        return None
    path, _, frag = target.partition("#")
    joined = posixpath.normpath(posixpath.join("docs", page_dir, path))
    if joined.startswith("docs/") or joined == "docs":
        return None
    kind = "tree" if path.endswith("/") or "." not in posixpath.basename(joined) else "blob"
    return f"{REPO}/{kind}/main/{joined}" + (f"#{frag}" if frag else "")


def on_page_markdown(markdown, page, config, files):  # noqa: ARG001 (MkDocs hook signature)
    page_dir = posixpath.dirname(page.file.src_uri)

    def sub(m: re.Match) -> str:
        new = _rewrite(page_dir, m.group(2))
        return m.group(0) if new is None else f"{m.group(1)}{new}{m.group(3)}"

    return _LINK.sub(sub, markdown)
