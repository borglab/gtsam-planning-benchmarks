"""A paired predictive-sampling study of cart-pole swing-up and stabilization.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, save
from planners import Planner
from studies.settling import endpoint

# Fresh starts for validation at each rollout budget.
HOLDOUT = {"settled": tuple(range(101, 111)), "stabilized": tuple(range(211, 221))}


@dataclass(frozen=True)
class Profile:
    label: str
    samples: int = 32
    updates: int = 2
    sigma: float = 0.35
    advance: bool = False
    scale_noise: bool = False
    mppi_beta: float = 1.0
    tsallis_cutoff: float = 2.0

    def make_planner(self, method, seed, task):
        return Planner(
            method,
            task,
            task.knots,
            self.samples,
            seed,
            self.updates,
            sigma=self.sigma,
            advance=self.advance,
            scale_noise=self.scale_noise,
            exact_budget=True,
            mppi_beta=self.mppi_beta,
            tsallis_cutoff=self.tsallis_cutoff,
        )


PROFILES = {
    "benchmark": Profile("Benchmark"),
    "hydrax": Profile("Hydrax demo settings", 128, 1, 0.3),
    "advance": Profile("Advance warm start", advance=True),
    "scale": Profile("Scale exploration", scale_noise=True),
    "settled": Profile("Advance and scale (32)", advance=True, scale_noise=True),
    "stabilized": Profile("Advance and scale (128)", 128, 1, 0.3, True, True),
}


def metrics(row):
    dt = row["tick_dt"]
    obs = np.asarray(row["observations"])
    angle = np.degrees(np.arctan2(-obs[:, 2], -obs[:, 1]))
    physical = np.column_stack((obs[:, 0], angle, obs[:, 3], obs[:, 4]))
    window = round(2 / dt)
    limits = [0.25, 15.0, 0.5, 1.0]
    outside = np.flatnonzero(np.any(abs(physical) > limits, axis=1))
    held = endpoint(row, 20)
    return dict(
        seed=row["seed"],
        held=held,
        held10=endpoint(row, 10),
        mean_cost=row["mean_cost"],
        peaks=abs(physical[-window:]).max(axis=0),
        settled_since=(
            (int(outside[-1]) + 2) * dt
            if held and len(outside)
            else (dt if held else None)
        ),
    )


def evaluate(job):
    directory, name, seed, cfg = job
    profile = PROFILES[name]
    row = episode(
        "cart_pole",
        "PredictiveSampling",
        seed,
        dict(cfg, samples=profile.samples, iterations=profile.updates),
        profile,
    )
    assert row["stats"]["rollouts"] == len(row["decision_ms"]) * profile.samples + 8
    path = (
        directory
        / "studies"
        / "cart_pole"
        / name
        / "cart_pole"
        / f"PredictiveSampling-{seed}.json"
    )
    save(path, row)
    sys.path.insert(0, str(ROOT / "tests"))
    from audit_results import replay

    audit = replay((path, cfg))
    if seed in cfg["seeds"]:
        original = json.loads(
            (directory / "episodes" / "cart_pole" / path.name).read_text()
        )
        if original["initial_hash"] != row["initial_hash"]:
            raise ValueError("The initial states of the paired runs differ")
        if name == "benchmark" and any(
            original[k] != row[k] for k in ("controls", "observations", "costs")
        ):
            raise ValueError(
                "The reference profile differs from the recorded benchmark"
            )
    return dict(
        profile=name,
        ticks=audit[3],
        max_cost_error=audit[5],
        max_observation_error=audit[6],
        **metrics(row),
    )


def study(directory, workers):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if (
        cfg["seconds"] != 20
        or cfg["decision_stride"] != 1
        or any(set(seeds) & set(cfg["seeds"]) for seeds in HOLDOUT.values())
    ):
        raise ValueError(
            "This study needs a 20-second, full-rate run with disjoint holdout seeds"
        )
    jobs = [(directory, name, seed, cfg) for name in PROFILES for seed in cfg["seeds"]]
    jobs += [
        (directory, name, seed, cfg)
        for name, seeds in HOLDOUT.items()
        for seed in seeds
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    save(
        directory / "studies" / "cart_pole.json",
        dict(
            seeds=cfg["seeds"],
            holdout=HOLDOUT,
            profiles={k: asdict(p) for k, p in PROFILES.items()},
            rows=rows,
        ),
    )


def render_movies(directory):
    import shutil

    import mujoco
    from media.render_replays import HEIGHT, WIDTH, render_clip
    from tasks import Task

    seed = json.loads((directory / "run.json").read_text())["settings"]["seeds"][0]
    task = Task("cart_pole", seed)
    out = directory / "studies" / "cart_pole"
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))
    with mujoco.Renderer(task.model, height=HEIGHT, width=WIDTH) as renderer:
        for name in ("benchmark", "stabilized"):
            row = json.loads(
                (
                    out / name / "cart_pole" / f"PredictiveSampling-{seed}.json"
                ).read_text()
            )
            render_clip(task, row, out / f"{name}.mp4", renderer, ffmpeg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--movies", action="store_true", help="Render the paired first-seed replays."
    )
    args = parser.parse_args()
    study(args.directory, args.workers)
    if args.movies:
        render_movies(args.directory)
