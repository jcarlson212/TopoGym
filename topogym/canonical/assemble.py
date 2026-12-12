"""Merge one-episode LeRobot datasets into one, without re-encoding.

Split out of :mod:`topogym.canonical.export` (which writes the
one-episode datasets this merges); ``assemble`` stays importable from
there.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import warnings

import numpy as np

from topogym.canonical.export import (
    CHUNKS_SIZE,
    DATA_PATH,
    EPISODES_PATH,
    QUANTILES,
    SIDE_PATH,
    TASKS_PATH,
    VIDEO_PATH,
    _jsonable,
    _pa,
    _quiet,
    _splits,
    write_episodes,
    write_tasks,
)

__all__ = ["assemble"]


# -- assembling --------------------------------------------------------------------


def _split_of(src: pathlib.Path):
    topo = json.loads((src / "meta" / "topo.json").read_text())
    split = topo.get("split")
    return split.get("split") if isinstance(split, dict) else split


def _feature_signature(f: dict) -> dict:
    """What must agree for two episodes' feature to share a column."""
    info = f.get("info") or {}
    keep = {k: v for k, v in info.items()
            if not k.startswith("video.") and k != "has_audio"}
    return {"dtype": f["dtype"], "shape": list(f["shape"]),
            "names": f.get("names"), "info": keep}


def _check_compatible(first: dict, other: dict, src) -> None:
    a, b = first["features"], other["features"]
    if a.keys() != b.keys():
        missing = sorted(set(a) - set(b))
        extra = sorted(set(b) - set(a))
        raise ValueError(f"{src}: features differ from the first episode "
                         f"(missing {missing}, extra {extra})")
    for key in a:
        sa, sb = _feature_signature(a[key]), _feature_signature(b[key])
        if sa != sb:
            diff = {k: (sa[k], sb[k]) for k in sa if sa[k] != sb[k]}
            raise ValueError(f"{src}: feature {key!r} differs from the first "
                             f"episode: {diff}")
    if first["fps"] != other["fps"]:
        raise ValueError(f"{src}: fps {other['fps']} != {first['fps']}")


def assemble(episode_dirs: list, out, *,
             group_by_split: bool = True) -> pathlib.Path:
    """Merge one-episode datasets into one LeRobot v3.0 dataset.

    Episodes keep their files: episode ``i`` becomes data file ``i``
    (and video and side-stream file ``i``) in chunk ``i // 1000``, so
    nothing is re-encoded. Episode, frame and task indices are
    renumbered. Every episode must declare the same features -- names,
    dtypes, shapes and storage -- at the same fps; a mismatch is
    refused, naming the feature.

    ``meta/topo.json`` keeps every episode's own record: its split,
    licence, ``ext`` entries and (if it differs from the first) its
    manifest, alongside the per-episode record it was written with.

    ``meta/info.json`` records each split's episode range, which needs
    each split's episodes to be contiguous. By default
    (``group_by_split=True``) episodes are grouped by split -- stably,
    splits in order of first appearance, episodes in no split last --
    with a warning when that changes their order; each episode's record
    keeps its original position (``source_position``). With
    ``group_by_split=False`` the given order is kept, and a split whose
    episodes are not contiguous is left out of ``splits`` with a
    warning (each episode's record still names its split).
    """
    pa, pq = _pa()
    episode_dirs = [pathlib.Path(d) for d in episode_dirs]
    if not episode_dirs:
        raise ValueError("no episodes to assemble")
    names = [_split_of(d) for d in episode_dirs]
    positions = list(range(len(episode_dirs)))
    if group_by_split:
        order = list(dict.fromkeys(n for n in names if n is not None))
        rank = {n: k for k, n in enumerate(order)}
        ranked = sorted(zip(names, episode_dirs, positions),
                        key=lambda p: rank.get(p[0], len(order)))
        if [p for _, _, p in ranked] != positions:
            warnings.warn(
                "assemble: episodes were reordered to group them by split "
                "(each record keeps its source_position); pass "
                "group_by_split=False to keep the given order",
                stacklevel=2)
        names = [n for n, _, _ in ranked]
        episode_dirs = [d for _, d, _ in ranked]
        positions = [p for _, _, p in ranked]
    splits, broken = _splits(names)
    if broken:
        warnings.warn(
            f"assemble: splits {broken} are not contiguous in the given "
            "order, so meta/info.json cannot express them as ranges and "
            "leaves them out; each episode's record still names its split "
            "(group_by_split=True groups them)", stacklevel=2)
    out = pathlib.Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)
    tasks: dict = {}
    episodes, all_stats, topo_eps = [], [], {}
    manifests: list = []
    licences: list = []
    side_schema: dict | None = None
    info = None
    total = 0
    for i, src in enumerate(episode_dirs):
        src_info = json.loads((src / "meta" / "info.json").read_text())
        if info is None:
            info = src_info
        else:
            _check_compatible(info, src_info, src)
        topo = json.loads((src / "meta" / "topo.json").read_text())
        streams = topo.get("side_streams") or {}
        if side_schema is None:
            side_schema = streams
        elif streams != side_schema:
            raise ValueError(f"{src}: side streams differ from the first "
                             f"episode ({sorted(streams)} vs "
                             f"{sorted(side_schema)})")
        chunk, file = divmod(i, CHUNKS_SIZE)
        table = pq.read_table(src / DATA_PATH.format(chunk_index=0,
                                                     file_index=0))
        n = table.num_rows
        ep_src = pq.read_table(src / EPISODES_PATH.format(
            chunk_index=0, file_index=0)).to_pylist()[0]
        src_tasks = _read_task_list(src)
        remap = {k: tasks.setdefault(t, len(tasks))
                 for k, t in enumerate(src_tasks)}

        def replace(tbl, name, values, typ):
            return tbl.set_column(tbl.schema.get_field_index(name), name,
                                  pa.array(values, typ))

        old_tasks = table.column("task_index").to_pylist()
        table = replace(table, "episode_index", [i] * n, pa.int64())
        table = replace(table, "index", range(total, total + n), pa.int64())
        table = replace(table, "task_index", [remap[t] for t in old_tasks],
                        pa.int64())
        dst = out / DATA_PATH.format(chunk_index=chunk, file_index=file)
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dst, compression="snappy")
        ep = {k: v for k, v in ep_src.items() if not k.startswith("stats/")}
        ep.update({"episode_index": i, "data/chunk_index": chunk,
                   "data/file_index": file, "dataset_from_index": total,
                   "dataset_to_index": total + n,
                   "meta/episodes/chunk_index": 0,
                   "meta/episodes/file_index": 0})
        for key, f in src_info["features"].items():
            if f["dtype"] != "video":
                continue
            vsrc = src / VIDEO_PATH.format(video_key=key, chunk_index=0,
                                           file_index=0)
            vdst = out / VIDEO_PATH.format(video_key=key, chunk_index=chunk,
                                           file_index=file)
            vdst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(vsrc, vdst)
            ep[f"videos/{key}/chunk_index"] = chunk
            ep[f"videos/{key}/file_index"] = file
        for stream in streams:
            ssrc = src / SIDE_PATH.format(stream=stream, chunk_index=0,
                                          file_index=0)
            side = pq.read_table(ssrc)
            side = replace(side, "episode_index", [i] * side.num_rows,
                           pa.int64())
            sdst = out / SIDE_PATH.format(stream=stream, chunk_index=chunk,
                                          file_index=file)
            sdst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(side, sdst)
        episodes.append(ep)
        all_stats.append(json.loads((src / "meta" / "stats.json").read_text()))
        manifest = topo.get("manifest")
        if manifest not in manifests:
            manifests.append(manifest)
        licence = topo.get("licence")
        if licence not in licences:
            licences.append(licence)
        for record in topo.get("episodes", {}).values():
            topo_eps[str(i)] = {
                **record, "source": src.name,
                "source_position": positions[i], "split": topo.get("split"),
                "licence": licence,
                "ext": _merge_ext(topo.get("ext"), record.get("ext")),
                "manifest_index": manifests.index(manifest),
            }
        total += n
    write_episodes(out, episodes, stats=all_stats)
    write_tasks(out, list(tasks))
    (out / "meta" / "stats.json").write_text(
        json.dumps(_jsonable(_merge_stats(all_stats))))
    info.update({"total_episodes": len(episodes), "total_frames": total,
                 "total_tasks": len(tasks), "splits": splits})
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    topo = json.loads((episode_dirs[0] / "meta" / "topo.json").read_text())
    topo.pop("split", None)
    topo.pop("ext", None)
    topo["licence"] = licences[0] if len(licences) == 1 else {
        "mixed": True, "note": "see each episode's licence"}
    if len(manifests) > 1:
        topo["manifests"] = manifests
    topo["side_streams"] = side_schema or {}
    topo["episodes"] = topo_eps
    (out / "meta" / "topo.json").write_text(
        json.dumps(_jsonable(topo), indent=2))
    return out


def _merge_ext(dataset: dict | None, episode: dict | None) -> dict:
    """One episode's ``ext`` records: the dataset-level entries it was
    written with, overlaid per producer by its own."""
    out = {k: dict(v) for k, v in (dataset or {}).items()}
    for producer, fields in (episode or {}).items():
        out.setdefault(producer, {}).update(fields)
    return out


def _read_task_list(src: pathlib.Path) -> list:
    """Tasks of a dataset in task_index order."""
    _, pq = _pa()
    rows = pq.read_table(src / TASKS_PATH).to_pylist()
    return [r["task"] for r in sorted(rows, key=lambda r: r["task_index"])]


def _merge_stats(all_stats: list) -> dict:
    """Count-weighted mean/std, global min/max; quantiles are averaged
    (an approximation, as LeRobot's own aggregation does). Nulls (all
    NaN) are skipped."""
    out = {}
    for key in all_stats[0]:
        per = [s[key] for s in all_stats if key in s]
        counts = np.array([p["count"][0] for p in per], np.float64)
        w = counts / counts.sum()

        def arr(p, name):
            return np.asarray(p[name], dtype=np.float64)

        with np.errstate(invalid="ignore"), _quiet():
            mean = sum(wi * arr(p, "mean") for wi, p in zip(w, per))
            var = sum(wi * (arr(p, "std") ** 2 + (arr(p, "mean") - mean) ** 2)
                      for wi, p in zip(w, per))
            merged = {
                "min": np.nanmin([arr(p, "min") for p in per], axis=0),
                "max": np.nanmax([arr(p, "max") for p in per], axis=0),
                "mean": np.asarray(mean), "std": np.sqrt(var),
            }
            for q in QUANTILES:
                name = f"q{int(q * 100):02d}"
                merged[name] = sum(wi * arr(p, name)
                                   for wi, p in zip(w, per))
        merged = {k: np.asarray(v).tolist() for k, v in merged.items()}
        merged["count"] = [int(counts.sum())]
        out[key] = merged
    return out
