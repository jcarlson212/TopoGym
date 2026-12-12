#!/usr/bin/env python3
"""Benchmark raw outputs live in GitHub release assets, not in git.

A study's per-world raw output -- ``results/``, ``telemetry/``, ``gifs/``
and the per-world ``plots/`` -- is gigabytes, and every clone would pay
for it. Git keeps what a reader needs to check a claim (each world's
``SUMMARY.md``, the study's ``figures/``, ``plots/``, ``tuning/`` and
shard manifests); the raw tree is packed into one tarball per study and
attached to the ``benchmark-data`` release. ``benchmarks/ARTIFACTS.json``
records, per study, the asset's name, size and sha256 and a hash of the
tree it was packed from, so a checkout always names the exact bytes
behind its numbers.

    python scripts/benchmarks/artifacts.py status            # what is local, what is stale
    python scripts/benchmarks/artifacts.py fetch ecc         # download + verify + unpack
    python scripts/benchmarks/artifacts.py fetch --all
    python scripts/benchmarks/artifacts.py pack ecc          # after a (re)run: tarball + manifest
    python scripts/benchmarks/artifacts.py publish ecc       # upload the packed tarball (needs gh)
    python scripts/benchmarks/artifacts.py check             # fast gate: hooks and CI

Asset names carry the tree hash, so republishing never overwrites an
older asset: an old commit's manifest still resolves to the bytes it
described.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
MANIFEST = BENCH / "ARTIFACTS.json"
OUT = ROOT / "dist" / "benchmark-artifacts"
REPO = "jcarlson212/TopoGym"
TAG = "benchmark-data"

#: Directory names whose contents are raw output wherever they appear
#: inside a study.
RAW_DIRS = ("results", "telemetry", "gifs")
#: The .gitignore lines that keep raw output out of git (kept in step
#: with :func:`is_raw` by tests/test_benchmark_artifacts.py). A file
#: ignored by any *other* rule -- e.g. an unpublished method's
#: ``private/`` tree -- is never packed, so packing cannot publish it.
RAW_GITIGNORE = (
    "benchmarks/*/**/results/",
    "benchmarks/*/**/telemetry/",
    "benchmarks/*/**/gifs/",
    "benchmarks/*/*/*/*/**/plots/",
)
#: ``plots/`` is raw only below a world directory
#: (benchmarks/<study>/<slice>/<family>/<world>/plots/); a study's own
#: cross-world ``plots/`` stays in git.
WORLD_PLOTS_DEPTH = 5


def is_raw(path: str) -> bool:
    """Whether a repo-relative path is raw benchmark output (kept out of git)."""
    parts = pathlib.PurePosixPath(path).parts
    if len(parts) < 3 or parts[0] != "benchmarks":
        return False
    dirs = parts[2:-1]
    if any(d in RAW_DIRS for d in dirs):
        return True
    return "plots" in parts[WORLD_PLOTS_DEPTH:-1]


def studies() -> list:
    sys.path.insert(0, str(ROOT))
    from topogym.benchmarks import STUDIES

    return sorted(STUDIES)


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"repository": REPO, "release_tag": TAG, "studies": {}}


def save_manifest(manifest: dict) -> None:
    manifest["studies"] = dict(sorted(manifest["studies"].items()))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


def _ignored_otherwise(paths: list) -> set:
    """Paths git ignores for a reason other than being raw output."""
    if not paths:
        return set()
    res = subprocess.run(["git", "check-ignore", "-v", "--stdin"], cwd=ROOT,
                         input="\n".join(paths), capture_output=True, text=True)
    out = set()
    for line in res.stdout.splitlines():
        rule, _, path = line.partition("\t")
        pattern = rule.split(":", 2)[2]
        if not pattern.startswith("!") and pattern not in RAW_GITIGNORE:
            out.add(path)
    return out


def raw_files(study: str) -> list:
    """Repo-relative raw files of one study present on disk, sorted;
    never a file git ignores for another reason."""
    base = BENCH / study
    out = []
    for dirpath, _dirs, files in os.walk(base):
        for name in files:
            rel = (pathlib.Path(dirpath) / name).relative_to(ROOT).as_posix()
            if is_raw(rel):
                out.append(rel)
    skip = _ignored_otherwise(out)
    return sorted(p for p in out if p not in skip)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(files: list) -> str:
    """One hash over (path, content hash) of every file, in order."""
    h = hashlib.sha256()
    for rel in files:
        h.update(rel.encode() + b"\0" + _sha256(ROOT / rel).encode() + b"\n")
    return h.hexdigest()


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def pack(study: str) -> dict:
    files = raw_files(study)
    if not files:
        raise SystemExit(f"{study}: no raw output on disk to pack "
                         f"(fetch it or run the study first)")
    tree = tree_hash(files)
    OUT.mkdir(parents=True, exist_ok=True)
    asset = f"{study}-{tree[:12]}.tar.gz"
    path = OUT / asset
    # Reproducible: sorted members, zeroed owners and times, no gzip mtime.
    with open(path, "wb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=6) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for rel in files:
            info = tar.gettarinfo(str(ROOT / rel), arcname=rel)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            info.mode = 0o644
            with open(ROOT / rel, "rb") as f:
                tar.addfile(info, f)
    entry = {
        "asset": asset,
        "url": f"https://github.com/{REPO}/releases/download/{TAG}/{asset}",
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "files": len(files),
        "tree_sha256": tree,
        "packed_at_commit": _commit(),
    }
    manifest = load_manifest()
    manifest["studies"][study] = entry
    save_manifest(manifest)
    print(f"{study}: {len(files)} files -> {path.relative_to(ROOT)} "
          f"({entry['bytes'] / 1e6:.0f} MB); manifest updated")
    return entry


def publish(study: str) -> None:
    entry = load_manifest()["studies"].get(study)
    if entry is None:
        raise SystemExit(f"{study}: not in {MANIFEST.name}; pack it first")
    path = OUT / entry["asset"]
    if not path.exists() or _sha256(path) != entry["sha256"]:
        raise SystemExit(f"{study}: {path} missing or not the packed bytes; pack it again")
    have = subprocess.run(["gh", "release", "view", TAG, "--repo", REPO],
                          capture_output=True, text=True)
    if have.returncode != 0:
        subprocess.run(
            ["gh", "release", "create", TAG, "--repo", REPO, "--latest=false",
             "--title", "Benchmark data",
             "--notes", "Raw per-world benchmark output (results, telemetry, plots, GIFs), "
                        "one tarball per study. benchmarks/ARTIFACTS.json in each commit "
                        "names the asset and sha256 behind that commit's numbers; fetch "
                        "with `python scripts/benchmarks/artifacts.py fetch --all`."],
            check=True)
    assets = subprocess.run(["gh", "release", "view", TAG, "--repo", REPO, "--json", "assets",
                             "-q", ".assets[].name"], capture_output=True, text=True,
                            check=True).stdout.split()
    if entry["asset"] in assets:
        print(f"{study}: {entry['asset']} already published")
        return
    subprocess.run(["gh", "release", "upload", TAG, str(path), "--repo", REPO], check=True)
    print(f"{study}: published {entry['url']}")


def _safe_members(tar: tarfile.TarFile, study: str):
    prefix = f"benchmarks/{study}/"
    for m in tar.getmembers():
        name = pathlib.PurePosixPath(m.name)
        if (not m.isfile() or name.is_absolute() or ".." in name.parts
                or not m.name.startswith(prefix) or not is_raw(m.name)):
            raise SystemExit(f"{study}: refusing archive member {m.name!r}")
        yield m


def fetch(study: str) -> None:
    entry = load_manifest()["studies"].get(study)
    if entry is None:
        raise SystemExit(f"{study}: no published artifact in {MANIFEST.name}")
    if raw_files(study) and tree_hash(raw_files(study)) == entry["tree_sha256"]:
        print(f"{study}: already present and current")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / entry["asset"]
    if not path.exists() or _sha256(path) != entry["sha256"]:
        print(f"{study}: downloading {entry['url']} ({entry['bytes'] / 1e6:.0f} MB)")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(entry["url"], tmp)
        if _sha256(tmp) != entry["sha256"]:
            tmp.unlink()
            raise SystemExit(f"{study}: sha256 mismatch; download discarded")
        tmp.replace(path)
    with tarfile.open(path, "r:gz") as tar:
        members = list(_safe_members(tar, study))
        if hasattr(tarfile, "data_filter"):
            tar.extractall(ROOT, members=members, filter="data")
        else:
            tar.extractall(ROOT, members=members)
    print(f"{study}: unpacked {entry['files']} files")


def status() -> int:
    manifest = load_manifest()["studies"]
    for study in studies():
        entry = manifest.get(study)
        files = raw_files(study)
        if entry is None:
            state = "UNPUBLISHED: run pack + publish" if files else "no artifact, no local output"
        elif not files:
            state = f"not fetched ({entry['bytes'] / 1e6:.0f} MB available)"
        elif tree_hash(files) == entry["tree_sha256"]:
            state = "local tree matches the published artifact"
        else:
            state = "STALE: local output differs from the published artifact; pack + publish"
        print(f"{study:16s} {state}")
    return 0


def check(staged: bool) -> int:
    """Fast gate: no raw output tracked or staged, every study published."""
    errors = []
    cmd = (["git", "diff", "--cached", "--name-only", "--diff-filter=AM"] if staged
           else ["git", "ls-files", "benchmarks"])
    listed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.split("\n")
    raw = [p for p in listed if p and is_raw(p)]
    if raw:
        errors.append(f"{len(raw)} raw benchmark file(s) {'staged' if staged else 'tracked'} "
                      f"(e.g. {raw[0]}); they belong in a release asset: "
                      f"`python scripts/benchmarks/artifacts.py pack <study>` then `publish`")
    manifest = load_manifest()["studies"]
    missing = [s for s in studies() if s not in manifest]
    if missing:
        errors.append(f"studies without a published artifact in {MANIFEST.name}: {missing}")
    for e in errors:
        print("benchmark artifacts:", e)
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "publish", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("studies", nargs="*")
        p.add_argument("--all", action="store_true")
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("--staged", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        return status()
    if args.cmd == "check":
        return check(args.staged)
    names = studies() if args.all else args.studies
    if not names:
        ap.error("name one or more studies, or --all")
    unknown = set(names) - set(studies())
    if unknown:
        ap.error(f"unknown studies {sorted(unknown)}; declared: {studies()}")
    for s in names:
        {"pack": pack, "publish": publish, "fetch": fetch}[args.cmd](s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
