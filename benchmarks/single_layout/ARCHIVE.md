# Hold-out benchmark: where the full evidence lives

Superseded (2026-12-12): every study's raw output, this one included, is
now a release asset described by [`../ARTIFACTS.json`](../ARTIFACTS.json);
see [Raw output lives in release assets](../README.md#raw-output-lives-in-release-assets).

    python scripts/benchmarks/artifacts.py fetch single_layout

restores this study's per-world trees (189 worlds, `<unit>@<seed>/` with
seeds 4000-4002 = the `test` split): result JSON, per-episode and
per-step telemetry, plots and GIFs, about 1.9 GB unpacked. What git keeps
is enough to audit every published number:

- `run-shard*.json` -- each shard's exact argv and the commit it ran at
- `tuning/` -- the hyperparameter cache every run consumed
- `<unit>@<seed>/SUMMARY.md` -- one page per world
- `figures/holdout_goal_found_by_world.csv` -- training-side goal
  discovery, every archive arm, every world
- `figures/holdout_paired_sign_tests.csv` -- each TopoExplore arm
  against Go-Explore, paired by world
- `figures/holdout_frozen_eval.csv` -- frozen-evaluation success by arm

The earlier out-of-git archive, kept for reference:

    single_layout-holdout-189worlds-26ec1f75.tar.gz
    size    957M
    sha256  8db06e14139132551d17476e799f378c513264ef3b5c2e96e5d9b449b9eb1213
    taken at commit 26ec1f75
