"""Raw benchmark output lives in release assets; these keep that true.

See scripts/benchmarks/artifacts.py and benchmarks/README.md.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from topogym.benchmarks import STUDIES

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "artifacts", ROOT / "scripts" / "benchmarks" / "artifacts.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


@pytest.mark.parametrize("path, raw", [
    ("benchmarks/ecc/GridWorld2D/EnlargedChamberCount/10-180/results/go.json", True),
    ("benchmarks/ecc/GridWorld2D/EnlargedChamberCount/10-180/telemetry/x/part.parquet", True),
    ("benchmarks/ecc/GridWorld2D/EnlargedChamberCount/10-180/gifs/go.gif", True),
    ("benchmarks/ecc/GridWorld2D/EnlargedChamberCount/10-180/plots/coverage.png", True),
    ("benchmarks/ecc/GridWorld2D/EnlargedChamberCount/10-180/SUMMARY.md", False),
    ("benchmarks/ecc/plots/coverage.png", False),
    ("benchmarks/ecc/figures/grids/chamber_grid_250k.png", False),
    ("benchmarks/single_layout/GridWorld2D/plots/plots/exploration_grid.png", False),
    ("benchmarks/ecc/tuning/search/go.json", False),
    ("benchmarks/ecc/run-shard0.json", False),
    ("benchmarks/README.md", False),
    ("topogym/results/x.json", False),
])
def test_raw_rule(path, raw):
    assert A.is_raw(path) is raw


def test_gitignore_carries_the_raw_rules():
    lines = (ROOT / ".gitignore").read_text().splitlines()
    for rule in A.RAW_GITIGNORE:
        assert rule in lines, f".gitignore is missing {rule!r} (artifacts.RAW_GITIGNORE)"


def test_every_study_has_a_published_artifact():
    manifest = json.loads((ROOT / "benchmarks" / "ARTIFACTS.json").read_text())
    assert manifest["release_tag"] == A.TAG
    assert set(manifest["studies"]) >= set(STUDIES)
    for study, e in manifest["studies"].items():
        assert e["asset"] == f"{study}-{e['tree_sha256'][:12]}.tar.gz"
        assert e["url"].endswith(f"/releases/download/{A.TAG}/{e['asset']}")
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"])
        assert e["files"] > 0 and e["bytes"] > 0


def test_no_raw_output_is_tracked():
    assert A.check(staged=False) == 0
