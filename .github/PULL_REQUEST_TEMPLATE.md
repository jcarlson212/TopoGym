# Description

Please describe your changes. If this PR adds a new environment or base map,
see the "Contributing environments" guide in `docs/contributing_environments.md`.

## Checklist

- [ ] `make check` passes locally (lint, mypy, full tests)
- [ ] New environments/base maps come with tests that verify their certified
      topology metadata (Betti numbers over Z/2 computed by `topogym.core.homology`)
- [ ] New benchmark entries include a regenerated SVG (`python scripts/generate_assets.py`)
- [ ] Documentation updated where relevant (and `docs/status.md` if this changes what is stable, preview or planned)
- [ ] No raw benchmark output committed (see `benchmarks/README.md`); `benchmarks/ARTIFACTS.json` updated if a study was re-run
