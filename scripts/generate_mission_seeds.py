"""Generate the 2DContinuousMissions seed table and splits.

For every variant and every seed in the split bands, find the first
accepted procedural draw (see ``topogym.missions.procedural``) and
record it in ``topogym/missions/seeds.json``, so a published seed loads
without searching. Then write one CSV per split under
``docs/missions/splits/``: a row per (env id, seed) with the seed's
certificate for that body.

Bands are disjoint, as in TopoGym-v1: tune 1000+, train 2000+, val
3000+, test 4000+. The canonical world (seed 0) is in no split.

    python scripts/generate_mission_seeds.py [--workers N] [--check]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
TABLE = ROOT / "topogym" / "missions" / "seeds.json"
SPLITS = ROOT / "docs" / "missions" / "splits"
#: split -> (first seed, seeds per variant)
BANDS = {"tune": (1000, 3), "train": (2000, 6), "val": (3000, 3), "test": (4000, 3)}
FIELDS = ["env_id", "variant", "mission", "body", "seed", "goals_reached", "goals", "beta1",
          "sealed_pockets"]


def _seeds():
    return [(split, first + k) for split, (first, n) in BANDS.items() for k in range(n)]


def _variant_rows(name):
    """``(name, {seed: attempt}, {split: [rows]})`` for one variant."""
    from topogym.missions import certify, env_id
    from topogym.missions import procedural as P

    attempts, rows = {}, {split: [] for split in BANDS}
    for split, seed in _seeds():
        a = P.attempt_of(name, seed)
        attempts[str(seed)] = a
        v = P.draw(name, seed, a)
        for b in v.bodies:
            g, n, b1, p = certify.reach(v, b)
            rows[split].append([env_id(name, b.name), name, v.mission, b.name, seed, g, n, b1, p])
    return name, attempts, rows


def _csv(rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(FIELDS)
    w.writerows(rows)
    return out.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--check", action="store_true", help="fail if the outputs are stale")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from topogym.missions import variants as V

    names = [v.name for v in V.all_variants()]
    table, splits = {}, {split: [] for split in BANDS}
    with ProcessPoolExecutor(args.workers) as ex:
        for name, attempts, rows in ex.map(_variant_rows, names):
            table[name] = attempts
            for split in BANDS:
                splits[split] += rows[split]
            print(name, flush=True)
    outputs = {TABLE: json.dumps(table, indent=1, sort_keys=True) + "\n"}
    for split, rows in splits.items():
        outputs[SPLITS / f"{split}.csv"] = _csv(rows)
    if args.check:
        stale = [str(p.relative_to(ROOT)) for p, text in outputs.items()
                 if not p.exists() or p.read_text() != text]
        if stale:
            print("stale:", *stale)
            return 1
        return 0
    SPLITS.mkdir(parents=True, exist_ok=True)
    for p, text in outputs.items():
        p.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
