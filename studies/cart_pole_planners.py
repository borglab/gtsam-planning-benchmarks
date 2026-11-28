"""Compare sampling planners with paired cart-pole starts and 128 trajectories.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, new_task, save
from planners import METHODS
from studies.cart_pole import HOLDOUT, PROFILES, metrics

sys.path.insert(0, str(ROOT / "tests"))
from audit_results import replay


def evaluate(directory, method, seed, cfg, factory, study="cart_pole_planners"):
    row = episode("cart_pole", method, seed, cfg, factory)
    stats = row["stats"]
    count = stats.get("rollouts", 0) + stats.get("model_rollouts", 0)
    if count != stats["decisions"] * 128 + stats.get("calibration_rollouts", 0):
        raise ValueError(f"Incorrect work count for {method}: {count}")
    horizon_ticks = round(row["horizon"] / row["physics_dt"])
    if stats["horizon_physics_steps"] != stats["rollouts"] * horizon_ticks:
        raise ValueError(f"Inconsistent simulator substep count for {method}")
    extra_steps = sum(
        stats.get(k, 0)
        for k in (
            "feedback_physics_steps",
            "reference_physics_steps",
            "sensor_readout_steps",
        )
    )
    if stats["physics_steps"] != stats["horizon_physics_steps"] + extra_steps:
        raise ValueError(f"Inconsistent total physics step count for {method}")
    path = directory / "studies" / study / "cart_pole" / f"{method}-{seed}.json"
    save(path, row)
    audit = replay((path, cfg))
    base = (
        directory
        / "studies"
        / "cart_pole"
        / "stabilized"
        / "cart_pole"
        / f"PredictiveSampling-{seed}.json"
    )
    reference = json.loads(base.read_text())
    if reference["initial_hash"] != row["initial_hash"]:
        raise ValueError("Different initial states across planners")
    if method == "PredictiveSampling" and row["controls"] != reference["controls"]:
        raise ValueError(
            "The shared implementation changed the predictive sampling trajectory"
        )
    if method == "TsallisMPPI" and study == "mppi_variants":
        original = (
            directory / "studies" / "cart_pole_planners" / "cart_pole" / path.name
        )
        archived = json.loads(original.read_text())
        if any(
            archived[key] != row[key] for key in ("costs", "observations", "controls")
        ):
            raise ValueError("Tsallis weights changed with zero proposal offsets")
    result = metrics(row)
    print(f"{method:20} seed {seed:3}: held={result['held']}", flush=True)
    return dict(
        method=method,
        ticks=audit[3],
        max_cost_error=audit[5],
        max_observation_error=audit[6],
        simulator_rollouts=stats.get("rollouts", 0)
        - stats.get("calibration_rollouts", 0),
        model_rollouts=stats.get("model_rollouts", 0),
        **result,
    )


def learned_group(directory, family, seeds, cfg):
    from learned import train_learned

    profile = PROFILES["stabilized"]
    seed = cfg["training_seed"]
    task, _ = new_task("cart_pole", seed, cfg)
    trained, diagnostics = train_learned(
        task,
        family,
        task.knots,
        cfg["samples"],
        seed,
        iterations=cfg["iterations"],
        cycles=cfg["po_cycles"] if family == "po_mpc" else cfg["cycles"],
        steps=cfg["train_steps"],
        gpc_envs=cfg["gpc_envs"],
    )
    save(
        directory / "studies" / "cart_pole_planners" / f"training-{family}.json",
        diagnostics,
    )
    frozen = replace(
        trained,
        samples=profile.samples,
        iterations=profile.updates,
        sampling_profile=profile,
    )
    method = "gpc_plus" if family == "gpc" else family
    return [
        evaluate(
            directory,
            method,
            s,
            dict(cfg, samples=profile.samples, iterations=profile.updates),
            frozen,
        )
        for s in seeds
    ]


def run(directory, workers, group):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if cfg["seconds"] != 20 or cfg["decision_stride"] != 1:
        raise ValueError(
            "Use the 20-second full-rate run and run studies/cart_pole.py first"
        )
    seeds = [*cfg["seeds"], *HOLDOUT["stabilized"]]
    if group != "classical":
        with ProcessPoolExecutor(min(workers, 2)) as pool:
            jobs = [
                pool.submit(learned_group, directory, family, seeds, cfg)
                for family in ("gpc", "po_mpc")
            ]
            rows = [row for job in jobs for row in job.result()]
        save(
            directory / "studies" / "cart_pole_learned.json",
            dict(seeds=cfg["seeds"], holdout=HOLDOUT["stabilized"], rows=rows),
        )
    if group == "learned":
        return
    cfg = dict(cfg, samples=128, iterations=1)
    # Submit the slower callback-based searches first so the shorter batched
    # episodes can fill idle workers as the long jobs finish.
    tracked = ("SmoothMPPI", "RobustMPPI", "TubeMPPI", "Primitives")
    methods = (*tracked, *(m for m in METHODS if m not in tracked))
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(evaluate, directory, m, s, cfg, PROFILES["stabilized"])
            for m in methods
            for s in seeds
        ]
        rows = [job.result() for job in jobs]
    save(
        directory / "studies" / "cart_pole_planners.json",
        dict(seeds=cfg["seeds"], holdout=HOLDOUT["stabilized"], rows=rows),
    )


def movies(
    directory, study="cart_pole_planners", methods=(*METHODS, "gpc_plus", "po_mpc")
):
    import shutil

    import mujoco
    from media.render_replays import HEIGHT, WIDTH, render_clip
    from tasks import Task

    seed = json.loads((directory / "run.json").read_text())["settings"]["seeds"][0]
    target = directory / "studies" / study
    task = Task("cart_pole", seed)
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))
    with mujoco.Renderer(task.model, height=HEIGHT, width=WIDTH) as renderer:
        for method in methods:
            row = json.loads(
                (target / "cart_pole" / f"{method}-{seed}.json").read_text()
            )
            render_clip(task, row, target / f"{method}.mp4", renderer, ffmpeg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--group", choices=("all", "learned", "classical", "movies"), default="all"
    )
    args = parser.parse_args()
    if args.group == "movies":
        movies(args.directory)
    else:
        run(args.directory, args.workers, args.group)
