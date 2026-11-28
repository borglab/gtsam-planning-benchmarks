"""Closed-loop comparisons on the seven Kurtz–Burdick tasks. Run with py312."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TASK_NAMES = {
    "pendulum": "Inverted pendulum",
    "cart_pole": "Cart-pole",
    "double_cart_pole": "Double cart-pole",
    "push_t": "Push-T",
    "walker": "Planar walker",
    "crane": "Luffing crane",
    "humanoid": "Humanoid stand-up",
}
METHOD_NAMES = {
    "MPPI": "MPPI",
    "CEM": "CEM",
    "PredictiveSampling": "Predictive sampling",
    "EliteMPPI": "Elite MPPI",
    "TsallisMPPI": "Tsallis MPPI",
    "ColoredMPPI": "Colored MPPI",
    "NLN-MPPI": "Normal–lognormal MPPI",
    "SmoothMPPI": "Smooth MPPI",
    "PiecewiseMPPI": "Piecewise-linear MPPI",
    "Primitives": "Motion primitives",
    "TubeMPPI": "Tube MPPI",
    "RobustMPPI": "Robust MPPI",
    "gpc": "GPC",
    "gpc_plus": "GPC+",
    "po_mpc": "PO-MPC",
    "neutral": "Neutral input",
}
LEARNED = {"gpc", "gpc_plus", "po_mpc"}


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(data, allow_nan=False, default=encode, separators=(",", ":"))
    )
    temp.replace(path)


def new_task(task_id, seed, cfg):
    from tasks import Task

    task = Task(task_id, seed, rollout_threads=cfg.get("rollout_threads", 2))
    stride = cfg["decision_stride"] or max(
        1, round(task.horizon / task.knots / task.control_dt)
    )
    task.decision_dt = stride * task.control_dt
    return task, stride


def episode(task_id, method, seed, cfg, trained=None):
    from planners import make_planner

    task, stride = new_task(task_id, seed, cfg)
    x = task.reset(seed)
    initial_hash = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()
    if method == "neutral":
        planner = None
    elif trained is None:
        planner = make_planner(
            method, task, task.knots, cfg["samples"], seed, iterations=cfg["iterations"]
        )
    else:
        planner = trained.make_planner(method, seed, task=task)
    costs, controls, observations, decision_ms = [], [], [], []
    ticks = max(1, round(cfg["seconds"] / task.control_dt))
    for tick in range(ticks):
        if tick % stride == 0:
            started = time.perf_counter()
            sequence = (
                np.zeros((task.knots, task.nu))
                if planner is None
                else np.asarray(planner.plan(x))
            )
            decision_ms.append((time.perf_counter() - started) * 1000)
            if (
                sequence.shape != (task.knots, task.nu)
                or not np.isfinite(sequence).all()
            ):
                raise ValueError(
                    f"{task_id}/{method}: invalid control sequence {sequence.shape}"
                )
            action = np.clip(sequence[0], -1.0, 1.0)
        start_time = float(x[0])
        x = task.step(x, action, task.control_dt)
        if abs(float(x[0]) - start_time - task.control_dt) > 1e-9:
            raise ValueError(
                f"{task_id}/{method}: simulator clock diverged at tick {tick}"
            )
        cost = float(task.cost(x, action))
        if not np.isfinite(x).all() or not np.isfinite(cost):
            raise ValueError(f"{task_id}/{method}: nonfinite transition at {tick}")
        costs.append(cost)
        controls.append(action.tolist())
        observations.append(task.observation(x).tolist())
    return dict(
        task=task_id,
        method=method,
        seed=seed,
        initial_hash=initial_hash,
        costs=costs,
        controls=controls,
        observations=observations,
        mean_cost=float(np.mean(costs)),
        final_cost=costs[-1],
        terminal_cost=float(task.terminal_cost(x)),
        decision_ms=decision_ms,
        tick_dt=task.control_dt,
        decision_dt=task.decision_dt,
        physics_dt=task.dt,
        knots=task.knots,
        horizon=task.horizon,
        actuators=task.nu,
        state_size=len(x),
        observation_size=len(observations[0]),
        stats=(
            dict(planner.stats)
            if planner is not None
            else {
                "decisions": len(decision_ms),
                "rollouts": 0,
                "physics_steps": 0,
                "graph_scores": 0,
            }
        ),
    )


def run_job(task_id, family, methods, seeds, cfg, out):
    out = Path(out)

    def path(method, seed):
        return out / "episodes" / task_id / f"{method}-{seed}.json"

    pending = [(m, s) for m in methods for s in seeds if not path(m, s).exists()]
    paper_search = "gpc_plus" in methods and cfg.get("gpc_paper_search", False)
    warm_start = paper_search and task_id == "double_cart_pole"
    warm_path = out / "studies" / "warm_start.json"
    if paper_search:
        from studies.paper_search import path_for
    if (
        not pending
        and not (
            paper_search
            and any(not path_for(out, task_id, seed).exists() for seed in seeds)
        )
        and not (warm_start and not warm_path.exists())
    ):
        return 0
    learner = None
    if family in LEARNED:
        from learned import train_learned

        train_task, _ = new_task(task_id, cfg["training_seed"], cfg)
        started = time.perf_counter()
        learner, training = train_learned(
            train_task,
            family,
            train_task.knots,
            cfg["samples"],
            cfg["training_seed"],
            iterations=cfg["iterations"],
            cycles=(
                cfg.get("po_cycles", cfg["cycles"])
                if family == "po_mpc"
                else cfg["cycles"]
            ),
            steps=cfg["train_steps"],
            **({"gpc_envs": cfg.get("gpc_envs")} if family == "gpc" else {}),
        )
        training = dict(
            training,
            task=task_id,
            family=family,
            training_seed=cfg["training_seed"],
            elapsed_seconds=time.perf_counter() - started,
        )
        save(out / "training" / task_id / f"{family}.json", training)
    for method, seed in pending:
        result = episode(task_id, method, seed, cfg, learner)
        save(path(method, seed), result)
        print(
            f"  {task_id:17} {method:19} seed {seed}   mean cost {result['mean_cost']:.5g}",
            flush=True,
        )
    if paper_search:
        from studies.paper_search import evaluate

        evaluate(out, task_id, learner, seeds, cfg)
    if warm_start and not warm_path.exists():
        from studies.warm_start import evaluate_frozen

        save(warm_path, evaluate_frozen(learner, training, cfg, seeds))
    return len(pending)


def provenance():
    import gtsam
    import gtsam_unstable
    import mujoco
    import plotly

    binding = Path(gtsam.gtsam.__file__).resolve()
    unstable = Path(gtsam_unstable.gtsam_unstable.__file__).resolve()

    def digest(p):
        with p.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    source = {}
    for p in sorted([*ROOT.glob("*.py"), *ROOT.glob("*.cpp")]):
        if p.name not in ("report.py", "render_models.py"):
            source[p.name] = digest(p)
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "plotly": plotly.__version__,
        "platform": platform.platform(),
        "bindings": {
            p.name: digest(p)
            for p in (binding, unstable)
        },
        "source": source,
    }
    # The Python bindings also load the native libraries from this CMake build.
    # A C++-only change can replace a library while retaining the same wrapper.
    build = binding.parents[2]
    native = {}
    for module in ("gtsam", "gtsam_unstable"):
        for suffix in (".dylib", ".so", ".dll"):
            library = build / module / ("lib" + module + suffix)
            if library.is_file():
                native[module] = digest(library)
                break
    if native:
        info["native_libraries"] = native
    git = subprocess.run(
        ["git", "-C", str(binding.parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if git.returncode == 0:
        info["gtsam_head"] = git.stdout.strip()
    return info


def finalize_results(out, settings):
    """Validate a complete paired episode matrix and export its numerical scores."""
    rows = [
        json.loads(p.read_text()) for p in sorted((out / "episodes").glob("*/*.json"))
    ]
    expected = {
        (t, m, s)
        for t in settings["tasks"]
        for m in settings["methods"]
        for s in settings["seeds"]
    }
    if {(r["task"], r["method"], r["seed"]) for r in rows} != expected:
        raise RuntimeError("Incomplete experiment matrix")
    for t in settings["tasks"]:
        for s in settings["seeds"]:
            initial = {
                r["initial_hash"] for r in rows if r["task"] == t and r["seed"] == s
            }
            if len(initial) != 1:
                raise RuntimeError(f"Different initial states for {t}, seed {s}")
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task",
                "method",
                "seed",
                "mean_cost",
                "terminal_cost",
                "decisions",
                "median_decision_ms",
                "online_work",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["task"],
                    r["method"],
                    r["seed"],
                    r["mean_cost"],
                    r["terminal_cost"],
                    len(r["decision_ms"]),
                    np.median(r["decision_ms"]),
                    json.dumps(r["stats"]),
                ]
            )
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks", nargs="+", choices=TASK_NAMES, default=list(TASK_NAMES)
    )
    parser.add_argument(
        "--methods", nargs="+", choices=METHOD_NAMES, default=list(METHOD_NAMES)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47, 71, 97])
    parser.add_argument("--training-seed", type=int, default=13007)
    parser.add_argument(
        "--gpc-paper-studies",
        "--gpc-paper-search",
        dest="gpc_paper_search",
        action="store_true",
        help="Reuse each fitted flow for 128-candidate GPC+ and for the double cart-pole warm-start study.",
    )
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--cycles",
        type=int,
        help="Collection cycles for both learners (defaults: 8 GPC, 256 PO-MPC).",
    )
    parser.add_argument(
        "--po-cycles",
        type=int,
        help="Override the PO-MPC collection cycles independently.",
    )
    parser.add_argument("--train-steps", type=int, default=64)
    parser.add_argument(
        "--gpc-envs", type=int, help="Independent GPC collection environments per cycle"
    )
    parser.add_argument(
        "--decision-stride",
        type=int,
        default=1,
        help="Replan every N control ticks. Zero approximates one planning knot; one uses the reference control rate.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--rollout-threads",
        type=int,
        default=2,
        help="Native MuJoCo rollout threads per worker process.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.po_cycles is None:
        args.po_cycles = 256 if args.cycles is None else args.cycles
    if args.cycles is None:
        args.cycles = 8
    if args.gpc_paper_search and "gpc_plus" not in args.methods:
        parser.error(
            "--gpc-paper-studies requires gpc_plus among the evaluated methods."
        )
    if args.training_seed in args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct evaluation seeds separate from the training seed.")
    if (
        args.seconds <= 0
        or args.samples < 8
        or args.workers < 1
        or args.rollout_threads < 1
        or args.decision_stride < 0
        or (args.gpc_envs is not None and args.gpc_envs < 1)
        or min(args.iterations, args.cycles, args.po_cycles, args.train_steps) < 1
    ):
        parser.error("Invalid experiment budget.")
    if any(m in LEARNED for m in args.methods) and args.samples % args.iterations:
        parser.error(
            "Learned controllers need equal candidate populations in each search iteration."
        )
    out = args.out.resolve()
    settings = vars(args).copy()
    for key in ("out", "workers"):
        settings.pop(key)
    from assets import PINS, MODELS_TREE, ensure_assets

    ensure_assets()
    config = {
        "settings": settings,
        "provenance": {
            **provenance(),
            "upstream": {k: list(v) for k, v in PINS.items()},
            "model_tree": MODELS_TREE,
        },
    }
    config_file = out / "run.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        parser.error(
            "Existing results use different settings or source code. Select a new --out directory."
        )
    save(config_file, config)
    jobs = []
    # Queue the expensive contact simulations first to keep workers occupied.
    first = ("humanoid", "push_t", "walker")
    for task in sorted(
        args.tasks, key=lambda t: first.index(t) if t in first else len(first)
    ):
        gpc = [m for m in args.methods if m in ("gpc", "gpc_plus")]
        if gpc:
            jobs.append((task, "gpc", gpc, args.seeds))
        if "po_mpc" in args.methods:
            jobs.append((task, "po_mpc", ["po_mpc"], args.seeds))
        for method in args.methods:
            if method not in LEARNED:
                for seed in args.seeds:
                    jobs.append((task, method, [method], [seed]))
    started = time.perf_counter()
    if args.workers == 1:
        for job in jobs:
            run_job(*job, settings, out)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, *job, settings, out) for job in jobs]
            for f in as_completed(futures):
                f.result()
    count = finalize_results(out, settings)
    if args.gpc_paper_search:
        from studies.paper_search import summarize

        summarize(out, settings)
    from report import build_report

    build_report(out)
    print(
        f"{count} episodes verified; report: {out / 'index.html'} ({time.perf_counter()-started:.1f} s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
