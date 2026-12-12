#!/usr/bin/env python3
"""Shim: the tool lives in :mod:`topogym.tools.browse` (installed as
``topogym-browse``); this path keeps old instructions working."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from topogym.tools.browse import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
