# Repository history

On 2026-12-12 the git history was rewritten to drop raw benchmark output
(per-world results, telemetry, plots and GIFs: 92% of the repository's
size), which now lives in the
[`benchmark-data`](https://github.com/jcarlson212/TopoGym/releases/tag/benchmark-data)
release. A clone went from over 1 GB to under 100 MB. Every commit hash
changed, and the release tags `v0.2.0`-`v0.10.0` point at the rewritten
commits; the published packages on PyPI are unchanged.

- [`commit-map-2026-12-12.txt`](commit-map-2026-12-12.txt) maps each old
  commit hash to its new one. Older artefacts that record "the commit it
  ran at" (shard manifests, `benchmarks/ARTIFACTS.json`'s
  `packed_at_commit`) use the old hashes; look them up here.
- The full old history is a git bundle on the
  [`history-2026-12-12`](https://github.com/jcarlson212/TopoGym/releases/tag/history-2026-12-12)
  release: `git clone topogym-history-pre-rewrite-2026-12-12.bundle old-topogym`.

If you cloned before 2026-12-12, clone again (or `git fetch` and
`git reset --hard origin/main`; local branches need rebasing onto the new
history).
