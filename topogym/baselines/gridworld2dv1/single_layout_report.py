"""Single-layout studies: figures, GIFs and the per-world SUMMARY.md.

Split out of :mod:`~topogym.baselines.gridworld2dv1.single_layout`, which
runs the studies; this module only reads what a run wrote (results JSON
and telemetry Parquet) and draws or summarises it. Every public name here
is still importable from ``single_layout``.
"""

from __future__ import annotations

import json
import logging
import pathlib

from topogym.baselines.gridworld2dv1.single_layout import (
    layout_row,
    resolve_unit_dir,
    single_episode_ceiling,
)

logger = logging.getLogger("topogym")

__all__ = ["coverage_gif", "coverage_gifs", "plot_first_goal_by_family",
           "plot_first_goal_histogram", "plot_single_layout",
           "write_single_layout_md"]

#: Per-episode columns worth a figure, and how to label them. Read from
#: the telemetry ``episodes`` table rather than a summary, so a
#: single-layout plot shows what actually happened episode by episode
#: instead of a downsampled reconstruction.
SINGLE_FIGURES = (
    ("lifetime_coverage", "world uncovered (fraction)",
     "Cumulative coverage"),
    ("unique_states", "distinct cells stood on", "States discovered"),
    ("chambers_entered", "chambers found (cumulative)", "Chambers"),
    ("goals_found", "episodes reaching the goal (cumulative)",
     "Goal reached"),
    ("episode_return", "return per episode", "Return"),
    ("observed_h1", "H1 of the observed region", "Discovered topology"),
)

#: Which phase the curves describe.
#:
#: Training, not evaluation. On a single-layout study almost all the
#: exploring happens while the budget is being spent -- the frozen
#: evaluation is a short coda, and on the spiral it moved coverage by
#: 0.77 of a percentage point. Plotting both on one axis would also lie
#: about the x axis: evaluation runs in a fresh world, so its
#: interaction count restarts and the line would double back.
CURVE_SPLIT = "single-train"


def plot_single_layout(root, layout: str, width: float = 3.25) -> list:
    """One figure per metric for one layout, all algorithms overlaid.

    The x axis is cumulative interactions, not episodes: methods share
    a step budget, not an episode count, so episodes would put them on
    different scales. Reads the ``episodes`` Parquet table under
    ``<root>/telemetry/<layout>``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    # Writing a PDF makes matplotlib subset its fonts, and fontTools
    # narrates every table it touches at INFO on stderr -- hundreds of
    # lines per figure. Cloud Logging tags anything on stderr as ERROR,
    # so a healthy run reads as a wall of errors and the real messages
    # are lost in it.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    from topogym.baselines.gridworld2dv1.report import (
        FIGURE_STYLE,
        PALETTE,
    )

    source = resolve_unit_dir(root, layout) / "telemetry" / "episodes"
    if not source.exists():
        logger.warning("no episode telemetry for %s; nothing to plot",
                       layout)
        return []
    full = pd.read_parquet(source)
    frame = full
    if "split" in frame.columns and CURVE_SPLIT in set(frame["split"]):
        frame = frame[frame["split"] == CURVE_SPLIT]
    # "Has it reached the goal yet" is a per-episode flag; the useful
    # form is how many times, so far.
    if "reached_goal" in frame.columns:
        frame = frame.sort_values(["algorithm", "interactions"]).copy()
        frame["goals_found"] = (
            frame.groupby("algorithm")["reached_goal"]
            .cumsum().astype(float)
        )
    directory = resolve_unit_dir(root, layout) / "plots"
    directory.mkdir(parents=True, exist_ok=True)

    written = []
    with plt.rc_context(FIGURE_STYLE):
        for key, label, title in SINGLE_FIGURES:
            if key not in frame.columns or frame[key].isna().all():
                continue
            figure, axis = plt.subplots(figsize=(width, width * 0.72))
            drew = False
            for index, name in enumerate(sorted(frame["algorithm"].unique())):
                rows = (frame[frame["algorithm"] == name]
                        .sort_values("interactions"))
                if rows.empty:
                    continue
                axis.plot(rows["interactions"], rows[key], label=name,
                          color=PALETTE[index % len(PALETTE)])
                drew = True
            if not drew:
                plt.close(figure)
                continue
            axis.set_xlabel("cumulative interactions")
            axis.set_ylabel(label)
            axis.set_title(f"{title} -- {layout}")
            if key == "goals_found" and frame[key].max() == 0:
                # A flat zero line is worth saying out loud rather than
                # leaving a reader to wonder whether it plotted.
                axis.text(0.5, 0.5, "no episode reached the goal",
                          transform=axis.transAxes, ha="center",
                          va="center", fontsize=7, alpha=0.6)
            axis.margins(x=0)
            axis.legend(loc="best")
            for extension in ("pdf", "png"):
                path = directory / f"{key}.{extension}"
                figure.savefig(path)
                written.append(path)
            plt.close(figure)

        # Steps to goal, one figure per phase. The same quantity means
        # two different things across the study -- during the million
        # learning steps it tracks whether the method is getting
        # *faster* at reaching the goal as it learns, and in the frozen
        # evaluation it grades the policy the learning produced -- so
        # they get separate axes rather than one line that changes
        # meaning partway.
        optimal = _optimal_from_results(resolve_unit_dir(root, layout))
        for split, x_key, x_label, stem in (
            ("single-train", "interactions", "cumulative interactions",
             "steps_to_goal_train"),
            ("single-eval", "episode", "evaluation episode",
             "steps_to_goal_eval"),
        ):
            if "split" not in full.columns or "steps_to_goal" not in \
                    full.columns:
                break
            part = full[full["split"] == split]
            if part.empty:
                continue
            figure, axis = plt.subplots(figsize=(width, width * 0.72))
            drew_any = False
            for index, name in enumerate(sorted(part["algorithm"]
                                                .unique())):
                rows = (part[part["algorithm"] == name]
                        .sort_values(x_key))
                solved = rows[rows["steps_to_goal"].notna()]
                if solved.empty:
                    continue
                axis.scatter(solved[x_key], solved["steps_to_goal"],
                             label=name, s=4,
                             color=PALETTE[index % len(PALETTE)])
                drew_any = True
            if optimal:
                axis.axhline(optimal, linestyle="--", linewidth=0.8,
                             alpha=0.6, label="optimal")
            axis.set_xlabel(x_label)
            axis.set_ylabel("steps to reach the goal")
            axis.set_title(f"Steps to goal ({split.split('-')[1]}) -- "
                           f"{layout}")
            if not drew_any:
                axis.text(0.5, 0.5, "no episode reached the goal",
                          transform=axis.transAxes, ha="center",
                          va="center", fontsize=7, alpha=0.6)
            axis.margins(x=0)
            if drew_any or optimal:
                axis.legend(loc="best")
            for extension in ("pdf", "png"):
                path = directory / f"{stem}.{extension}"
                figure.savefig(path)
                written.append(path)
            plt.close(figure)
    logger.info("wrote %d plot files to %s", len(written), directory)
    return written


#: Bin width for the cross-environment first-goal histogram.
FIRST_GOAL_BIN_STEPS = 50_000


def _first_goal_steps(root, units: list, budget: int) -> dict:
    """``{algorithm: {unit: step or None}}`` -- the cumulative training
    step at which each world's goal was first reached, or None for a
    world never solved inside the budget. One entry per world however
    many times its goal was reached afterwards."""
    import pandas as pd

    per_unit: dict = {}
    for unit in units:
        source = resolve_unit_dir(root, unit) / "telemetry" / "episodes"
        if not source.exists():
            continue
        frame = pd.read_parquet(source)
        if "split" in frame.columns:
            frame = frame[frame["split"] == CURVE_SPLIT]
        for name, sub in frame.groupby("algorithm", observed=True):
            sub = sub.sort_values("interactions")
            hit = sub[sub["reached_goal"].fillna(False)]
            if hit.empty:
                per_unit.setdefault(name, {})[unit] = None
                continue
            first = hit.iloc[0]
            # ``interactions`` is cumulative at episode end; walk back
            # to the step inside the episode where the goal was met.
            step = float(first["interactions"]) - float(first["length"]) \
                + float(first["steps_to_goal"] or first["length"])
            per_unit.setdefault(name, {})[unit] = min(max(step, 0),
                                                      budget)
    return per_unit


def _family_of_unit(unit: str) -> str:
    """``ShapeSq-100@4002`` -> ``ShapeSq``: the published family, from
    the test split's own column rather than re-derived name parsing."""
    if not hasattr(_family_of_unit, "_table"):
        from topogym.baselines.gridworld2dv1.instances import load_split

        table = {}
        for row in load_split("test"):
            tagged = (row["unit"] if int(row["seed"]) == 0
                      else f"{row['unit']}@{row['seed']}")
            table[tagged] = row["family"]
        _family_of_unit._table = table
    return _family_of_unit._table.get(unit, unit.split("-")[0])


#: Slice hue families for the stacked-by-family figures: hue names the
#: slice, shade separates families within it. Twenty-six arbitrary
#: hues cannot stay tellable-apart; three hue ramps with ordered
#: shades keep the slice proportions legible at a glance and leave
#: exact family identity to the legend and the fixed stacking order.
_SLICE_CMAPS = {"GridWorld2D": "Blues", "Texture": "Oranges",
                "Top": "Greens"}


def _family_palette(families: list) -> dict:
    """family -> color, hue by slice, shade by position in the slice."""
    import matplotlib.pyplot as plt

    from topogym import registry

    def slice_of(family: str) -> str:
        if family.startswith("Top"):
            return "Top"
        if family in registry.TEXTURE_SCENARIOS or family in (
                "IceShip", "EnvironmentalIceShip"):
            return "Texture"
        return "GridWorld2D"

    colors = {}
    by_slice: dict = {}
    for family in families:
        by_slice.setdefault(slice_of(family), []).append(family)
    for slice_name, members in by_slice.items():
        cmap = plt.get_cmap(_SLICE_CMAPS.get(slice_name, "Purples"))
        for position, family in enumerate(sorted(members)):
            shade = 0.35 + 0.55 * (position / max(1, len(members) - 1))
            colors[family] = cmap(shade)
    return colors


def plot_first_goal_by_family(root, units: list, algorithm: str,
                              budget: int = 1_000_000,
                              width: float = 6.5):
    """One algorithm's steps-to-first-goal, stacked by world family.

    The same bins as :func:`plot_first_goal_histogram`, but each bar
    is a stack: a bar of height five at 500k whose segments are one
    ShapeSq and four ShapeSt says *which kinds* of world took that
    long, not merely how many. Seeds and sizes fold into their family
    -- ``ShapeSq-100@4002`` counts as ``ShapeSq``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    from topogym.baselines.gridworld2dv1.report import FIGURE_STYLE

    per_unit = _first_goal_steps(root, units, budget).get(algorithm)
    if not per_unit:
        logger.warning("no training episodes for %s; no histogram",
                       algorithm)
        return None
    by_family: dict = {}
    for unit, step in per_unit.items():
        by_family.setdefault(_family_of_unit(unit), []).append(step)
    families = sorted(by_family)
    colors = _family_palette(families)

    edges = np.arange(0, budget + 1, FIRST_GOAL_BIN_STEPS)
    n_bins = len(edges) - 1
    never_slot = n_bins + 1
    directory = pathlib.Path(root) / "plots"
    directory.mkdir(parents=True, exist_ok=True)

    written = []
    with plt.rc_context(FIGURE_STYLE):
        figure, axis = plt.subplots(figsize=(width, width * 0.5))
        bottoms = np.zeros(n_bins)
        never_bottom = 0.0
        for family in families:
            steps = by_family[family]
            counts, _ = np.histogram(
                [s for s in steps if s is not None], bins=edges)
            never = sum(1 for s in steps if s is None)
            axis.bar(np.arange(n_bins), counts, 0.9, bottom=bottoms,
                     label=family, color=colors[family])
            bottoms += counts
            if never:
                axis.bar([never_slot], [never], 0.9,
                         bottom=[never_bottom], color=colors[family])
                never_bottom += never
        axis.axvline(n_bins + 0.25, linewidth=0.6, linestyle=":",
                     color="0.5", alpha=0.7)
        tick_positions = list(np.arange(0, n_bins + 1, 5) - 0.5)
        tick_labels = []
        for tick_index in range(len(tick_positions)):
            steps = tick_index * 5 * FIRST_GOAL_BIN_STEPS
            tick_labels.append(
                "0" if steps == 0
                else f"{steps // 1000}k" if steps < 1_000_000
                else f"{steps / 1_000_000:g}M")
        axis.set_xticks(tick_positions + [never_slot])
        axis.set_xticklabels(tick_labels + ["never"])
        axis.set_xlabel("training steps until the goal was first "
                        f"reached ({FIRST_GOAL_BIN_STEPS // 1000}k bins)")
        axis.set_ylabel("environments")
        axis.set_title(f"Steps to first goal by family for {algorithm}")
        axis.margins(x=0.01)
        axis.legend(loc="center left", bbox_to_anchor=(1.005, 0.5),
                    ncols=1, fontsize=5.5, handlelength=1.0,
                    borderaxespad=0.0)
        for extension in ("pdf", "png"):
            path = directory / f"first_goal_by_family-{algorithm}.{extension}"
            figure.savefig(path, bbox_inches="tight")
            written.append(path)
        plt.close(figure)
    logger.info("wrote %s", written[-1])
    return written


def plot_first_goal_histogram(root, units: list,
                              budget: int = 1_000_000,
                              width: float = 6.5):
    """How long every algorithm took to first reach each world's goal.

    One count per (world, algorithm): the cumulative training step at
    which the goal was first reached, binned at
    :data:`FIRST_GOAL_BIN_STEPS`, with a separated terminal bar for
    worlds whose goal was never reached inside the budget -- "never"
    is an outcome, not a 21st number, so it stands apart from the
    numeric axis. Repeated goals in one world do not count again; the
    question is when a method *first* solves a world, across all of
    them.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    from topogym.baselines.gridworld2dv1.report import (
        FIGURE_STYLE,
        PALETTE,
    )

    per_unit = _first_goal_steps(root, units, budget)
    firsts = {name: [s for s in by_unit.values() if s is not None]
              for name, by_unit in per_unit.items()}
    nevers = {name: sum(1 for s in by_unit.values() if s is None)
              for name, by_unit in per_unit.items()}
    names = sorted(per_unit)
    if not names:
        logger.warning("no training episodes found; no histogram")
        return None
    edges = np.arange(0, budget + 1, FIRST_GOAL_BIN_STEPS)
    n_bins = len(edges) - 1
    bar_width = 0.8 / len(names)
    directory = pathlib.Path(root) / "plots"
    directory.mkdir(parents=True, exist_ok=True)

    written = []
    with plt.rc_context(FIGURE_STYLE):
        figure, axis = plt.subplots(figsize=(width, width * 0.5))
        never_slot = n_bins + 1  # one empty slot of air before it
        for index, name in enumerate(names):
            counts, _ = np.histogram(firsts.get(name, []), bins=edges)
            offset = (index - (len(names) - 1) / 2) * bar_width
            color = PALETTE[index % len(PALETTE)]
            axis.bar(np.arange(n_bins) + offset, counts, bar_width,
                     label=name, color=color)
            axis.bar([never_slot + offset], [nevers.get(name, 0)],
                     bar_width, color=color)
        axis.axvline(n_bins + 0.25, linewidth=0.6, linestyle=":",
                     color="0.5", alpha=0.7)
        tick_positions = list(np.arange(0, n_bins + 1, 5) - 0.5)
        tick_labels = []
        for tick_index in range(len(tick_positions)):
            steps = tick_index * 5 * FIRST_GOAL_BIN_STEPS
            tick_labels.append(
                "0" if steps == 0
                else f"{steps // 1000}k" if steps < 1_000_000
                else f"{steps / 1_000_000:g}M")
        axis.set_xticks(tick_positions + [never_slot])
        axis.set_xticklabels(tick_labels + ["never"])
        axis.set_xlabel(f"training steps until the goal was first "
                        f"reached ({FIRST_GOAL_BIN_STEPS // 1000}k bins)")
        axis.set_ylabel("environments")
        axis.set_title("Steps to first goal, across the benchmark")
        axis.margins(x=0.01)
        # Outside the axes on the right, like the by-family figures:
        # inside "upper right" sits exactly on the never bar, which is
        # routinely the tallest thing in the plot.
        axis.legend(loc="center left", bbox_to_anchor=(1.005, 0.5),
                    borderaxespad=0.0)
        for extension in ("pdf", "png"):
            path = directory / f"first_goal_histogram.{extension}"
            figure.savefig(path, bbox_inches="tight")
            written.append(path)
        plt.close(figure)
    logger.info("wrote %s", written[-1])
    return written


def _optimal_from_results(folder: pathlib.Path) -> int | None:
    """The layout's turn-aware optimal route length, read from any
    result already filed for it -- the reference line a steps-to-goal
    figure is judged against."""
    for path in sorted((folder / "results").glob("*.json")):
        try:
            with open(path, encoding="utf-8") as handle:
                value = json.load(handle).get("optimal_actions")
            if value:
                return int(value)
        except Exception:  # a malformed result must not kill the plots
            continue
    return None


def write_single_layout_md(root, layout: str):
    """A summary table for one layout, from whatever results are there.

    Studies are filed one JSON per (layout, algorithm), so runs split
    across machines -- archive methods on one, gradient methods on
    another -- merge by writing into the same root. This reads what has
    landed rather than requiring one run to have produced everything.
    """
    folder = resolve_unit_dir(root, layout) / "results"
    if not folder.is_dir():
        logger.warning("no results for %s", layout)
        return None
    rows = []
    for path in sorted(folder.glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        record = payload.get("evaluation") or {}
        config = payload.get("config") or {}
        rows.append({
            "algorithm": payload["algorithm"],
            "cells": record.get("unique_states"),
            "coverage": record.get("lifetime_coverage"),
            "chambers": record.get("chambers_entered"),
            "resets": record.get("archive_resets"),
            "steps": payload.get("step_budget"),
            "adapts": config.get("adapts_per_instance"),
            "algorithm_seed": config.get("seed"),
            "eval_archive": config.get("eval_archive"),
            "eval_horizon": payload.get("eval_horizon"),
            "train_episodes": payload.get("train_episodes"),
            "eval_episodes": payload.get("eval_episodes"),
            "values": (payload.get("hyperparameters") or {}).get("values"),
            "env_id": payload.get("env_id"),
            "seed": payload.get("seed", 0),
            "row": payload.get("row"),
        })
    if not rows:
        return None
    rows.sort(key=lambda r: -(r["coverage"] or 0))

    ceiling = single_episode_ceiling(rows[0]["env_id"], rows[0]["seed"],
                                     row=rows[0].get("row"))
    lines = [f"# {layout}", ""]
    # Only worth saying where it bites: on a world one episode can
    # cover entirely, the line is at 100% and carries no information.
    if ceiling and ceiling < 0.95:
        lines += [
            f"A single episode from the start reaches at most "
            f"**{ceiling:.1%}** of this world. Anything above that line "
            f"has provably used the archive to leave the region one "
            f"episode can cover; anything below it may simply be a good "
            f"walker.", "",
        ]
    lines += ["| algorithm | cells | coverage | chambers | archive resets |",
              "|---|---:|---:|---:|---:|"]
    for row in rows:
        mark = " †" if row["adapts"] else ""
        cov = f"{row['coverage']:.2%}" if row["coverage"] is not None else "—"
        lines.append(
            f"| `{row['algorithm']}`{mark} | {row['cells'] or '—'} | "
            f"{cov} | {row['chambers'] or 0} | {row['resets'] or 0} |"
        )
    lines += ["",
              "A **†** marks a method that adapts within the layout "
              "rather than transferring a fixed policy.", ""]

    # Provenance. A result nobody can reproduce is an anecdote, and the
    # seeds are the part most easily lost: the layout's seed decides
    # which world this is, the algorithm's decides the run inside it.
    first = rows[0]
    lines += [
        "## How this was run", "",
        f"- **environment**: `{first['env_id']}` at **layout seed "
        f"{first['seed']}**",
        f"- **algorithm seed**: {first['algorithm_seed']}",
        f"- **budget**: {first['steps']:,} environment steps of "
        f"training, {first['train_episodes']} episodes",
        f"- **evaluation**: {first['eval_episodes']} episodes at a "
        f"horizon of {first['eval_horizon']} "
        f"({'with' if first['eval_archive'] else 'without'} archive "
        f"resets)", "",
        "| algorithm | hyperparameters |", "|---|---|",
    ]
    for row in rows:
        lines.append(f"| `{row['algorithm']}` | `{row['values']}` |")
    lines.append("")

    path = resolve_unit_dir(root, layout) / "SUMMARY.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    logger.info("wrote %s", path)
    return path


#: Colour discovered cells are tinted, and how strongly.
COVERAGE_COLOR = (60, 220, 90)
COVERAGE_STRENGTH = 0.55

#: Frames in a coverage animation, and how long it should play.
COVERAGE_FRAMES = 120
COVERAGE_SECONDS = 6.0


def coverage_gif(root, layout: str, algorithm: str,
                 split: str = "single-train", frames: int = COVERAGE_FRAMES):
    """Animate what one algorithm discovered on one map.

    Built from the ``steps`` telemetry rather than by re-running
    anything: the table already holds every position the agent stood
    on, so this works for any algorithm -- including ones whose fitted
    policy did not survive the process that produced it -- and costs a
    read rather than another million steps.

    Each frame tints every cell discovered so far, so the animation
    shows the shape of the search: a corridor crawling outward, a room
    filling in, a method stuck in the region it started in.
    """
    import imageio.v3 as iio
    import numpy as np
    import pandas as pd

    from topogym.baselines.gridworld2dv1.instances import make_instance
    from topogym.rendering import tiles
    from topogym.rendering.rgb import render_rgb_2d

    source = resolve_unit_dir(root, layout) / "telemetry" / "steps"
    results = (resolve_unit_dir(root, layout) / "results"
               / f"{algorithm}.json")
    if not source.exists() or not results.exists():
        return None
    with open(results, encoding="utf-8") as handle:
        payload = json.load(handle)

    table = pd.read_parquet(source)
    table = table[table["algorithm"] == algorithm]
    if "split" in table.columns and split in set(table["split"]):
        table = table[table["split"] == split]
    if table.empty:
        logger.warning("no %s steps for %s on %s", split, algorithm, layout)
        return None
    table = table.sort_values("interaction")

    # The row the study ran, not the registry default for its id --
    # they can be different worlds (size, jitter, start), and painting
    # one world's positions on the other's map is how a coverage GIF
    # comes to tint walls.
    row = (payload.get("row")
           or layout_row(payload["env_id"], int(payload.get("seed", 0))))
    env = make_instance(row, reveal_hidden=True, flatten=False)
    core = env.unwrapped
    core.reset(seed=int(payload.get("seed", 0)))
    base_map = core.layout.base
    width, height = base_map.layout_size()
    # Frame the world, not the base map: some layouts occupy a tenth
    # of their canvas, and at 520px over 200 cells a corridor is two
    # pixels -- the structure reads as a smudge on a field of wall.
    # Sizing the tiles to the free-cell bounding box keeps every wall
    # the world actually has while spending the pixels on it.
    coords = [base_map.layout_coords(tuple(cell))
              for cell in core.layout.free_cells]
    pad = 2
    x0 = max(0, min(c[0] for c in coords) - pad)
    x1 = min(width - 1, max(c[0] for c in coords) + pad)
    y0 = max(0, min(c[1] for c in coords) - pad)
    y1 = min(height - 1, max(c[1] for c in coords) + pad)
    tile = max(2, 520 // max(x1 - x0 + 1, y1 - y0 + 1))
    canvas = render_rgb_2d(core, tile=tile)[y0 * tile:(y1 + 1) * tile,
                                            x0 * tile:(x1 + 1) * tile]
    env.close()
    n_free = max(1, len(core.layout.free_cells))

    # One frame per slice of the run, each showing everything found so
    # far -- cumulative, because the question is what has been reached,
    # not where the agent happens to be.
    cells = list(zip(table["x"].to_numpy(), table["y"].to_numpy()))
    marks = np.linspace(1, len(cells), min(frames, len(cells))).astype(int)
    images, seen, cursor = [], set(), 0
    for mark in marks:
        while cursor < mark:
            seen.add(cells[cursor])
            cursor += 1
        picture = canvas.copy()
        for cell in seen:
            col, rowpix = base_map.layout_coords(tuple(cell))
            col, rowpix = col - x0, rowpix - y0  # into the cropped frame
            tiles.tint(picture[rowpix * tile:(rowpix + 1) * tile,
                               col * tile:(col + 1) * tile],
                       COVERAGE_COLOR, COVERAGE_STRENGTH)
        images.append(picture)

    folder = resolve_unit_dir(root, layout) / "gifs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{algorithm}-coverage.gif"
    duration = max(20, int(COVERAGE_SECONDS * 1000 / max(1, len(images))))
    iio.imwrite(path, images, extension=".gif", duration=duration, loop=0)
    logger.info("wrote %s (%d cells of %d, %d frames)", path, len(seen),
                n_free, len(images))
    return path


def coverage_gifs(root, layout: str) -> list:
    """One coverage animation per algorithm that ran on this layout."""
    folder = resolve_unit_dir(root, layout) / "results"
    if not folder.is_dir():
        return []
    written = []
    for result in sorted(folder.glob("*.json")):
        try:
            path = coverage_gif(root, layout, result.stem)
        except Exception as exc:
            logger.warning("coverage gif for %s on %s failed: %s",
                           result.stem, layout, exc)
            continue
        if path:
            written.append(path)
    return written
