"""Replay executed actions against native MuJoCo. Reads completed episode files only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tasks import Task


def finite(value, name):
    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite {name}")
    return value


def replay(item):
    path, settings = item
    row = json.loads(path.read_text())
    name, method, seed = row["task"], row["method"], row["seed"]
    if path.parent.name != name or path.name != f"{method}-{seed}.json":
        raise ValueError(f"{path}: identity mismatch")
    task = Task(name, seed)
    state = task.reset(seed)
    now = float(state[0])
    initial_time = now
    start_hash = hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()
    if start_hash != row["initial_hash"]:
        raise ValueError(f"{path}: seed does not reproduce initial hash")
    ticks = max(1, round(settings["seconds"] / task.control_dt))
    stride = settings["decision_stride"] or max(
        1, round(task.horizon / task.knots / task.control_dt)
    )
    decisions = (ticks + stride - 1) // stride
    np.testing.assert_allclose(
        [row["tick_dt"], row["decision_dt"], row["physics_dt"]],
        [task.control_dt, stride * task.control_dt, task.dt],
        rtol=0,
        atol=1e-12,
    )
    if row["stats"]["decisions"] != decisions or len(row["decision_ms"]) != decisions:
        raise ValueError(f"{path}: invalid decision count")
    if (finite(row["decision_ms"], "decision timing") < 0).any():
        raise ValueError(f"{path}: negative duration")
    actions = finite(row["controls"], "controls")
    observed = finite(row["observations"], "observations")
    expected_cost = finite(row["costs"], "recorded costs")
    if (
        actions.shape != (ticks, task.nu)
        or expected_cost.shape != (ticks,)
        or observed.shape != (ticks, len(task.observation(state)))
        or (np.abs(actions) > 1.0 + 1e-12).any()
    ):
        raise ValueError(f"{path}: invalid trajectories or controls")
    costs = np.empty(ticks)
    observations = np.empty_like(observed)
    max_time_error = 0.0
    for k, action in enumerate(actions):
        if k % stride and not np.array_equal(action, actions[k - 1]):
            raise ValueError(f"{path}: changed action between decisions at tick {k}")
        state = finite(task.step(state, action, task.control_dt), "replayed state")
        next_time = float(state[0])
        delta = next_time - now
        max_time_error = max(max_time_error, abs(delta - task.control_dt))
        if delta <= 0 or abs(delta - task.control_dt) > 1e-9:
            raise ValueError(
                f"{path}: simulated clock changed by {delta:g} at tick {k}"
            )
        now = next_time
        costs[k] = task.cost(state, action)
        observations[k] = task.observation(state)
    for actual, expected in [
        (observations, observed),
        (costs, expected_cost),
        (
            [np.mean(costs), costs[-1], task.terminal_cost(state)],
            [row["mean_cost"], row["final_cost"], row["terminal_cost"]],
        ),
    ]:
        np.testing.assert_allclose(
            actual, expected, rtol=1e-9, atol=1e-9, err_msg=str(path)
        )
    np.testing.assert_allclose(
        now - initial_time, ticks * task.control_dt, rtol=0, atol=1e-9
    )
    return (
        name,
        seed,
        start_hash,
        ticks,
        max_time_error,
        np.max(np.abs(costs - expected_cost)),
        np.max(np.abs(observations - observed)),
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, default=ROOT / "results")
    a.add_argument("--tasks", nargs="+")
    a.add_argument("--methods", nargs="+")
    a.add_argument("--seeds", nargs="+", type=int)
    a.add_argument(
        "--existing",
        action="store_true",
        help="Audit currently available episodes in a partial run. The default requires complete coverage.",
    )
    a.add_argument("--workers", type=int, default=1)
    study = a.add_mutually_exclusive_group()
    study.add_argument("--reported", action="store_true", help="Replay the episodes selected for both reports.")
    study.add_argument("--pendulum-feedback", action="store_true",
                       help="Replay the supplementary iLQR feedback episodes.")
    study.add_argument(
        "--paper-search",
        action="store_true",
        help="Replay the separate 128-candidate GPC+ study.",
    )
    args = a.parse_args()
    settings = json.loads((args.out / "run.json").read_text())["settings"]

    folder = args.out / "episodes"
    if args.paper_search:
        if args.methods and args.methods != ["gpc_plus"]:
            a.error("The 128-candidate study includes only gpc_plus")
        settings = dict(settings, methods=["gpc_plus"])
        folder = args.out / "studies" / "gpc_paper_search"

    if args.pendulum_feedback:
        settings = dict(settings, tasks=["pendulum"], methods=["TubeMPPI", "RobustMPPI"])
        folder = args.out / "studies" / "pendulum_feedback"

    def select(key):
        chosen = getattr(args, key) or settings[key]
        if not set(chosen) <= set(settings[key]):
            a.error(f"{key} outside the configured experiment")
        return chosen

    if args.reported:
        from reports.results import recordings

        sources = recordings(args.out, settings)
        reported_seeds = {s for record in sources.values() for s in record.seeds}
        if args.seeds and not set(args.seeds) <= reported_seeds:
            a.error("Seed outside the reported experiment")
        tasks, methods = select("tasks"), select("methods")
        paths = [
            args.out / record.directory / f"{m}-{seed}.json"
            for (t, m), record in sources.items()
            if t in tasks and m in methods
            for seed in record.seeds
            if not args.seeds or seed in args.seeds
        ]
    else:
        paths = [
            folder / t / f"{m}-{s}.json"
            for t in select("tasks")
            for m in select("methods")
            for s in select("seeds")
        ]
    present = [p for p in paths if p.is_file()]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing and not args.existing:
        a.error(f"{len(missing)} missing episodes; first is {missing[0]}")
    if not present:
        a.error("No episodes available")
    if not args.reported and not any((args.tasks, args.methods, args.seeds)):
        unexpected = set(folder.glob("*/*.json")) - set(paths)
        if unexpected:
            a.error(f"{len(unexpected)} unexpected episode files")
    if args.paper_search:
        for path in present:
            reference = json.loads(path.read_text())
            primary = json.loads(
                (args.out / "episodes" / path.parent.name / path.name).read_text()
            )
            if reference["initial_hash"] != primary["initial_hash"]:
                a.error(f"Unpaired paper-budget episode: {path}")
            if reference["stats"]["rollouts"] != 128 * reference["stats"]["decisions"]:
                a.error(
                    f"Paper-budget episode did not score 128 candidates per decision: {path}"
                )
    work = [(p, settings) for p in present]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(replay, work, chunksize=4))
    else:
        rows = [replay(w) for w in work]
    starts = {}
    for t, s, h, *_ in rows:
        starts.setdefault((t, s), set()).add(h)
    if any(len(x) != 1 for x in starts.values()):
        raise ValueError("Unpaired initial states")
    print(
        json.dumps(
            dict(
                replayed=len(rows),
                expected=len(paths),
                missing=len(missing),
                tasks=sorted({r[0] for r in rows}),
                matched_task_seed_groups=len(starts),
                execution_ticks=sum(r[3] for r in rows),
                max_tick_time_error=max(r[4] for r in rows),
                max_cost_error=max(r[5] for r in rows),
                max_observation_error=max(r[6] for r in rows),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
