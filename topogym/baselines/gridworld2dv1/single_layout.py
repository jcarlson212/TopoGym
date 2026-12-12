"""Single-layout studies: one world, one long interaction budget.

The benchmark asks *does this policy transfer* -- fit on ``train``,
report on 189 unseen worlds. That is the right question for a
benchmark and the wrong one for an explorer. Go-Explore was never a
transfer method; it is a single-game algorithm, and Montezuma's
Revenge is one layout. Asking "given a million steps in *this* world,
how much of it do you uncover, and do you ever reach the goal" needs a
different harness, and this is it.

The protocol is deliberately simple, and identical for every method:

1. **Learn** for a fixed budget of environment steps on one layout.
   How a method spends them is its own business -- gradient updates,
   an archive, both.
2. **Evaluate** with learning frozen, for a fixed number of episodes.
   That is the headline number.
3. **Record** the whole thing: the per-step and per-episode Parquet
   tables (see :mod:`~topogym.baselines.gridworld2dv1.telemetry`) plus
   a JSON summary, so the learning curve survives alongside the
   scalar.

Steps, not episodes, are the budget: the layouts here have horizons
from 60 to 650, and equal episode counts would hand some methods ten
times the experience of others. ``episodes_for`` converts.

Nothing here is specific to a layout -- ``run_single_layout`` takes a
row, and :func:`layout_row` builds one for any registry id and seed --
so swapping the world under study is a one-line change.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
import time
from dataclasses import dataclass, field

from topogym.baselines.utilities import BudgetPlan, SplitBudget

logger = logging.getLogger("topogym")

__all__ = ["BENCHMARK_PLAN", "SingleLayoutResult", "episodes_for",
           "eval_horizon", "layout_row", "run_single_layout",
           "single_episode_ceiling", "tune_on_layout", "tune_on_rows"]

#: The world hyperparameters are chosen on, and the seed it is drawn
#: at. Deliberately *not* the world under study: a grid search scored
#: on the target layout would pick the values that suit it, and the
#: study would report a fit rather than a method. The seed sits far
#: outside every benchmark split band (tune 1000+, train 2000+, val
#: 3000+, test 4000+) so no tuning instance coincides with one a
#: benchmark uses.
TUNING_LAYOUT = "TopoGym/DontFall-v0"
TUNING_SEED = 987_654_321

#: The declared budgets of the published single-env benchmark, as one
#: :class:`~topogym.baselines.utilities.BudgetPlan`: ``tune`` is what
#: hyperparameter selection may spend per candidate on each tuning
#: layout, ``test`` is what a method gets to spend learning in each
#: hold-out world before its frozen evaluation. Step-authoritative on
#: both, because horizons across the registry span 130 to 7,680 steps
#: and steps are the only currency every world charges the same way.
#: Every recorded result names this plan (``config.plan``), so the
#: numbers state the budget they were bought with.
BENCHMARK_PLAN = BudgetPlan(splits={
    "tune": SplitBudget(steps=100_000),
    "test": SplitBudget(steps=1_000_000),
})

#: The default interaction budget for a single-layout study -- the
#: benchmark's test budget, read from the plan rather than restated.
DEFAULT_STEP_BUDGET = BENCHMARK_PLAN.test.steps

#: What hyperparameter selection spends per candidate per layout.
DEFAULT_TUNE_STEPS = BENCHMARK_PLAN.tune.steps

#: Episodes in the frozen evaluation that produces the headline
#: number. Separate from the learning budget and stated as such, so
#: "a million steps" always means a million steps of *learning*.
DEFAULT_EVAL_EPISODES = 100


@dataclass
class SingleLayoutResult:
    """One (algorithm, layout) study."""

    algorithm: str
    layout: str
    env_id: str
    seed: int
    horizon: int
    optimal_actions: int | None
    step_budget: int
    train_episodes: int
    eval_episodes: int
    #: Episode length at evaluation, larger than ``horizon`` when a
    #: family pins its training budget below what the route needs.
    eval_horizon: int = 0
    #: The manifest row the study actually ran -- canonical config,
    #: jitter, sizes and all. Publishing rebuilds the world from this,
    #: never from ``(env_id, seed)``: the registry default for an id
    #: can be a *different world* than a split row's configuration,
    #: and a GIF of the wrong world paints the run's positions onto
    #: walls it never stood on.
    row: dict = field(default_factory=dict)
    #: Frozen-evaluation record -- the headline.
    evaluation: dict = field(default_factory=dict)
    #: What the learning phase did, in the method's own terms.
    training: dict = field(default_factory=dict)
    hyperparameters: dict = field(default_factory=dict)
    wall_seconds: float = 0.0
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def episodes_for(step_budget: int, horizon: int) -> int:
    """Episodes that fit in a step budget on a layout of this horizon.

    Truncation is the common case in these worlds -- most episodes run
    the full horizon -- so this is close to exact, and erring low keeps
    a run inside its budget rather than over it. The arithmetic lives
    in :class:`~topogym.baselines.utilities.SplitBudget`; this is a
    reading of it, not another copy.
    """
    return SplitBudget(steps=int(step_budget)).resolve(int(horizon)).episodes


def eval_horizon(row: dict) -> int:
    """The episode length evaluation should use on this layout.

    A family may pin its training horizon to make its premise hold --
    EpicChase pins 180 so one episode reaches one chamber, which is
    what forces an archive. Carrying that pin into evaluation makes the
    goal unreachable by construction: 937 actions of route against 180
    of budget, so every policy scores exactly zero and the metric
    distinguishes nothing.

    Evaluation therefore uses the library's ordinary rule, the same
    ``HORIZON_SLACK`` multiple of the turn-aware optimal that every
    unpinned environment derives. Never shorter than the training
    horizon.
    """
    import math

    from topogym.envs.core import HORIZON_SLACK

    horizon = int(row["horizon"])
    optimal = int(row["optimal_actions"] or 0)
    if not optimal:
        return horizon
    return max(horizon, math.ceil(HORIZON_SLACK * optimal / 10) * 10)


def single_episode_ceiling(env_id: str, seed: int = 0,
                           row: dict | None = None) -> float | None:
    """The share of a world one episode from the start can reach.

    The honest denominator for a layout whose goal sits several
    episodes away. A method that never takes an archive reset restarts
    at the layout's start every episode, so this bounds its coverage
    however many steps it is given -- exceeding it is proof the archive
    carried the agent out of the region one episode covers, a sharper
    claim than any coverage number alone.

    Pass the study's manifest ``row`` whenever one exists: the ceiling
    belongs to the world that was actually run, and the registry
    default for an id can be a different world entirely.
    """
    import gymnasium as gym

    import topogym  # noqa: F401  (registers the ids)

    try:
        if row:
            from topogym.baselines.gridworld2dv1.instances import (
                make_instance,
            )

            env = make_instance(row).unwrapped
        else:
            env = gym.make(env_id, seed=seed).unwrapped
        env.reset(seed=seed)
    except Exception as exc:
        logger.warning("cannot size the ceiling for %s: %s", env_id, exc)
        return None
    budget = env._max_steps
    free = env.layout.free_cells
    # One search for every cell. Asking actions_between per cell runs
    # the same BFS once per target -- ~1.75 hours on a 200-size world,
    # silently, which is what wedged every publishing pod on GKE.
    distances = env.actions_from(env.layout.start)
    reachable = sum(
        1 for cell in free
        if (d := distances.get(tuple(cell))) is not None and d <= budget
    )
    env.close()
    return reachable / max(1, len(free))


def layout_row(env_id: str, seed: int = 0) -> dict:
    """A one-instance manifest row for any registry id.

    The same shape ``load_split`` yields, so every part of the harness
    -- evaluation, telemetry, GIF recording -- works unchanged on a
    layout that belongs to no split.
    """
    import gymnasium as gym

    import topogym  # noqa: F401  (registers the ids)
    from topogym import registry

    name = env_id.split("/")[-1].removesuffix("-v0")
    env = gym.make(env_id, seed=seed).unwrapped
    env.reset(seed=seed)
    metadata = env.topology
    slice_name = ("Top" if name.startswith("Top")
                  else "Texture" if name in registry.TEXTURE_SCENARIOS
                  else "GridWorld2D")
    row = {
        "split": "single",
        # Seed 0 keeps the bare name so existing artefact paths are
        # unchanged; any other seed is tagged, because a seed sweep
        # writing every study to one filename leaves one result.
        "unit": name if seed == 0 else f"{name}@{seed}",
        "aliases": "",
        "template_id": env_id,
        "slice": slice_name,
        "family": _family_of(name),
        "size": max(metadata.size),
        "seed": seed,
        "placement_jitter": 0,
        "canonical_config": f"TG-single-{name}-seed{seed}",
        "horizon": env._max_steps,
        "optimal_actions": env.optimal_actions() or "",
        "n_free_cells": metadata.n_free_cells,
        "betti_z2": " ".join(map(str, metadata.betti_z2)),
        "betti_z2_sealed": " ".join(map(str, metadata.betti_z2_sealed)),
    }
    env.close()
    return row


def _family_of(name: str) -> str:
    from topogym import benchmarks

    return benchmarks.family_of(name)


def slice_of(name: str) -> str:
    """The published slice a layout belongs to."""
    from topogym import registry

    return ("Top" if name.startswith("Top")
            else "Texture" if name in registry.TEXTURE_SCENARIOS
            else "GridWorld2D")


def unit_path(unit: str) -> str:
    """The directory a unit's artefacts live in, under a study root.

    ``<slice>/<family>/<leaf>`` -- so one family's sizes and seeds sit
    together and a slice can be read, copied or archived whole. The
    leaf drops the family prefix the folder above already carries
    (``EnlargedChamberCount8-150@3`` under ``EnlargedChamberCount``
    becomes ``8-150@3``), except where that would leave nothing to
    name a directory by: a family whose unit *is* its name, like
    ``BankRobber@4000``, keeps the full unit as its leaf rather than
    being reduced to a bare seed tag.

    Flat ``<unit>/`` paths predate this and are what every artefact
    tree written before 2026-09 used; :func:`resolve_unit_dir` reads
    either.
    """
    bare = unit.split("@")[0]
    family = _family_of(bare)
    leaf = unit[len(family):].lstrip("-") if unit.startswith(family) else unit
    if not leaf or leaf.startswith("@"):
        leaf = unit
    return f"{slice_of(bare)}/{family}/{leaf}"


def resolve_unit_dir(root, unit: str):
    """``root``'s directory for ``unit``, nested or flat.

    Trees written before the nested layout are still readable: if the
    nested path is absent and a flat one exists, the flat one wins.
    New writes always go to the nested path.
    """
    nested = pathlib.Path(root) / unit_path(unit)
    if nested.exists():
        return nested
    flat = pathlib.Path(root) / unit
    return flat if flat.exists() else nested


def run_single_layout(baseline, row: dict, *,
                      step_budget: int = DEFAULT_STEP_BUDGET,
                      eval_episodes: int = DEFAULT_EVAL_EPISODES,
                      telemetry_root: str | None = None,
                      step_stride: int = 1,
                      hyperparameters: dict | None = None,
                      eval_archive: bool = False,
                      ) -> SingleLayoutResult:
    """Learn on one layout for ``step_budget`` steps, then evaluate.

    The generic implementation, expressed entirely through the
    :class:`~topogym.baselines.gridworld2dv1.protocol.Baseline`
    protocol: it tunes nothing (a single layout cannot supply a
    hold-out to tune against), fits on the layout, then evaluates the
    frozen result on the same layout. Methods that need something
    different -- Go-Explore's two phases -- override
    ``single_layout_train_test_run`` and call back into the pieces they
    want.
    """
    from topogym.baselines.gridworld2dv1.evaluate import evaluate_split
    from topogym.baselines.gridworld2dv1.protocol import Hyperparameters

    started = time.time()
    horizon = int(row["horizon"])
    train_episodes = episodes_for(step_budget, horizon)
    logger.info(
        "[%s] %s: %d steps -> %d training episodes of <= %d steps, "
        "then %d frozen evaluation episodes",
        baseline.name, row["unit"], step_budget, train_episodes,
        horizon, eval_episodes,
    )

    # A single layout supplies no hold-out to tune against, so values
    # have to come from outside it. Carrying over what the benchmark
    # sweep chose on tune/train/val is both better than defaults and
    # leak-free: nothing was fitted on the layout under study.
    values = dict(hyperparameters if hyperparameters is not None
                  else baseline.default_hyperparameters())
    hyperparameters = Hyperparameters(values=values, tuning_score=None,
                                      searched=[])
    # One world for the whole study: the same live environment trains
    # and is evaluated, so an archive built during training is still
    # valid at evaluation.
    from topogym.baselines.gridworld2dv1.instances import make_instance
    from topogym.stats import StatsRecorder

    horizon_for_eval = eval_horizon(row)
    env = StatsRecorder(make_instance(row, **baseline.env_options()))
    baseline.bind_env(env)
    # Almost all the exploring happens during training on a
    # single-layout study; recording only evaluation would leave the
    # coverage curve invisible exactly where it was earned.
    baseline.bind_telemetry(telemetry_root, step_stride)
    # Checkpoints live beside the study's telemetry, so a study is still one
    # self-contained directory. Only for local paths: a gs:// or s3:// root
    # is not something RLlib's checkpoint writer can rename atomically.
    if baseline.config.checkpoint_every and "://" not in str(telemetry_root):
        baseline.config.run_dir = pathlib.Path(telemetry_root).parent
    # One call sets both halves of the budget -- the episode count for
    # methods training episode by episode, the iteration cap for those
    # counted in iterations -- so none can honour one and forget the
    # other.
    baseline.apply_step_budget(step_budget, horizon)
    report = baseline.fit([row], [row], hyperparameters)

    baseline.config.eval_episodes = eval_episodes
    # The archive is a *training* artefact. Evaluating with it still
    # available measures "given where the archive can drop you, what
    # happens next"; without it, the thing training was supposed to
    # produce -- a policy. The latter is the honest test, so it is the
    # default, and it needs a fresh world on an unpinned horizon:
    # reusing the trained one would carry its visit history into a
    # coverage figure meant to describe the policy alone.
    if eval_archive:
        eval_env, probe = env, baseline.choose_reset
    else:
        eval_env = StatsRecorder(make_instance(
            row, max_steps=horizon_for_eval, **baseline.env_options()))
        probe = None
    records = evaluate_split(
        [row], baseline.policy(), episodes=eval_episodes, seed=0,
        trace=True, choose_reset=probe,
        env_options=baseline.env_options(), env=eval_env,
        telemetry_root=telemetry_root, algorithm=baseline.name,
        step_stride=step_stride, split="single-eval",
    )
    if eval_env is not env:
        eval_env.close()
    env.close()
    return SingleLayoutResult(
        algorithm=baseline.name,
        layout=row["unit"],
        env_id=row["template_id"],
        seed=int(row["seed"]),
        row=dict(row),
        horizon=horizon,
        optimal_actions=(int(row["optimal_actions"])
                         if row["optimal_actions"] else None),
        step_budget=step_budget,
        train_episodes=train_episodes,
        eval_episodes=eval_episodes,
        eval_horizon=horizon_for_eval,
        evaluation=records[0] if records else {},
        training=report.to_dict(),
        hyperparameters=hyperparameters.to_dict(),
        wall_seconds=time.time() - started,
        config={**baseline.config.to_dict(),
                "env_options": baseline.env_options(),
                "eval_archive": eval_archive,
                "adapts_per_instance": baseline.adapts_per_instance},
    )


def write_result(result: SingleLayoutResult, root: pathlib.Path) -> pathlib.Path:
    """Write one study's JSON under ``<root>/results/<layout>/``."""
    folder = root / "results" / result.layout
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{result.algorithm}.json"
    payload = result.to_dict()
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    logger.info("wrote %s", path)
    return path


def tune_on_rows(factory, config, rows: list, *,
                 step_budget: int = DEFAULT_TUNE_STEPS,
                 eval_episodes: int = DEFAULT_EVAL_EPISODES,
                 telemetry_root: str | None = None,
                 grid: list | None = None) -> dict:
    """Grid-search a baseline's ``tune_grid`` across held-out worlds.

    Every candidate gets its own freshly built baseline and the same
    budget on every row, and a candidate's score is its *mean* across
    the rows -- scored per world and averaged, never pooled, so a row
    with a generous world cannot drown the others. Ranked by
    :func:`~...protocol.rank_candidates`: return when any candidate
    earned one, coverage when none did, chosen once for the whole
    search since ranking one candidate by return and another by
    coverage compares incomparable scales.

    Run with ``eval_archive=True``. An archive method's values govern
    cell selection, which happens only while it builds the archive; the
    study's evaluation takes no archive resets by design, so scoring
    there cannot see them. It ranked sixteen candidates at 0.1116
    coverage each -- identical to four decimals, because they were
    sixteen identical random walks -- and picked the first arbitrarily.
    """
    from topogym.baselines.gridworld2dv1.protocol import rank_candidates

    probe = factory(config)
    if grid is None:
        grid = [dict(candidate) for candidate in (probe.tune_grid or ())]
    else:
        grid = [dict(candidate) for candidate in grid]
    if not grid:
        return {"values": dict(probe.default_hyperparameters()),
                "score": None, "signal": None, "searched": [],
                "rows": [row["unit"] for row in rows]}

    logger.info("[%s] tuning on %s: %d candidates x %d worlds x %d steps",
                probe.name, [row["unit"] for row in rows], len(grid),
                len(rows), step_budget)
    measurements = []
    for index, candidate in enumerate(grid, 1):
        returns, chambers, coverages = [], [], []
        for row in rows:
            baseline = factory(config)
            result = baseline.single_layout_train_test_run(
                row, step_budget=step_budget,
                eval_episodes=eval_episodes,
                telemetry_root=telemetry_root,
                hyperparameters=candidate, eval_archive=True,
            )
            record = result.evaluation or {}
            returns.append(float(record.get("cumulative_return") or 0.0))
            # Raw counts, not fractions: every candidate runs the same
            # rows, so the denominators cancel and the mean compares.
            chambers.append(float(record.get("chambers_entered") or 0))
            coverages.append(float(record.get("lifetime_coverage")
                                   or 0.0))
            if hasattr(baseline, "close"):
                baseline.close()
        measurements.append({
            **candidate,
            "return": sum(returns) / len(returns),
            "chambers": sum(chambers) / len(chambers),
            "coverage": sum(coverages) / len(coverages),
        })
        logger.info("[%s]   %d/%d %s -> mean return %.4f, chambers "
                    "%.2f, coverage %.4f", probe.name, index, len(grid),
                    candidate, measurements[-1]["return"],
                    measurements[-1]["chambers"],
                    measurements[-1]["coverage"])

    ranked, signal = rank_candidates(measurements)
    best = {k: v for k, v in ranked[0].items()
            if k not in ("return", "chambers", "coverage")}
    logger.info("[%s] tuning ranked on %s; chose %s (%.4f)",
                probe.name, signal, best, ranked[0].get(signal, 0.0))
    return {"values": best, "score": ranked[0].get(signal),
            "signal": signal, "searched": measurements,
            "rows": [row["unit"] for row in rows]}


def tune_on_layout(factory, config, *, layout: str = TUNING_LAYOUT,
                   seed: int = TUNING_SEED,
                   step_budget: int = DEFAULT_STEP_BUDGET,
                   eval_episodes: int = DEFAULT_EVAL_EPISODES,
                   telemetry_root: str | None = None) -> dict:
    """Grid-search a baseline's ``tune_grid`` on one held-out world.

    The one-world reading of :func:`tune_on_rows`, kept for the studies
    that tune where the benchmark's tune split is beside the point --
    see :data:`TUNING_LAYOUT` for why the world is fixed and its seed
    sits outside every split band.
    """
    outcome = tune_on_rows(factory, config, [layout_row(layout, seed)],
                           step_budget=step_budget,
                           eval_episodes=eval_episodes,
                           telemetry_root=telemetry_root)
    return {**outcome, "layout": layout, "seed": seed}


#: Figures, GIFs and SUMMARY.md moved to ``single_layout_report``; these
#: names stay importable from here, resolved lazily so the two modules
#: do not import each other at load time.
_REPORT_NAMES = frozenset({
    "SINGLE_FIGURES", "CURVE_SPLIT", "plot_single_layout",
    "plot_first_goal_by_family", "plot_first_goal_histogram",
    "write_single_layout_md", "coverage_gif", "coverage_gifs",
    "_first_goal_steps", "_family_of_unit", "_family_palette",
    "_optimal_from_results",
})


def __getattr__(name: str):
    if name in _REPORT_NAMES:
        from topogym.baselines.gridworld2dv1 import single_layout_report

        return getattr(single_layout_report, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
