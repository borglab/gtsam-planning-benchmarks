"""Evaluate planar walking on paired 20-second episodes with 128 search rollouts.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys

import gtsam
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, new_task, save
from planners import METHODS as SAMPLERS, Planner, search_batch
from studies.cart_pole import Profile
from studies.settling import endpoint
from tasks import Task


HOLDOUT = tuple(range(211, 221))
SEARCH = Profile(
    "Walker", samples=128, updates=1, sigma=0.32, advance=True, mppi_beta=4096.0
)
METHODS = (*SAMPLERS, "gpc_plus", "gpc", "po_mpc")
WARM_START_METHODS = ("SmoothMPPI", "TubeMPPI", "RobustMPPI")


class WalkingObjective(Task):
    """Score forward progress and torso posture on the original MuJoCo plant."""

    def _path_cost(self, initial, states):
        q = states[:, :, self.qslice]
        v = states[:, :, self.vslice]
        height = 1.3 + q[:, :, 0]
        pitch = q[:, :, 2]
        speed = (q[:, -1, 1] - initial[:, self.qslice][:, 1]) / self.horizon
        # A low or tilted reset gets one control interval to start recovering.
        recovery_ticks = round(self.knot_durations(self.knots)[0] / self.dt)
        height_gap = np.maximum(0, 1.04 - height[:, recovery_ticks:])
        tilt_gap = np.maximum(
            0, np.cos(np.deg2rad(17)) - np.cos(pitch[:, recovery_ticks:])
        )
        return (
            180 * height_gap.max(axis=1) ** 2
            + 200 * tilt_gap.max(axis=1) ** 2
            + 18 * (1 - np.cos(pitch)).mean(axis=1)
            + 18 * (speed - 1.65) ** 2
            + 2 * np.square(v[:, :, 0]).mean(axis=1)
            + 0.35 * np.square(v[:, :, 2]).mean(axis=1)
        )


class RecoveryObjective(WalkingObjective):
    """Use a stand-up goal for CEM when the measured torso is low or tilted."""

    @staticmethod
    def needs_recovery(q):
        return (1.3 + q[..., 0] < 0.98) | (np.cos(q[..., 2]) < 0.83)

    def _path_cost(self, initial, states):
        walking = super()._path_cost(initial, states)
        recover = self.needs_recovery(initial[:, self.qslice])
        if not recover.any():
            return walking
        q = states[:, :, self.qslice]
        height, pitch = 1.3 + q[:, :, 0], q[:, :, 2]
        stand = (
            130 * np.square(height[:, -1] - 1.23)
            + 85 * (1 - np.cos(pitch[:, -1]))
            + 28 * np.square(height - 1.23).mean(axis=1)
            + 24 * (1 - np.cos(pitch)).mean(axis=1)
        )
        return np.where(recover, stand, walking)


class WalkerCEM(Planner):
    def plan(self, state):
        self.sigma = (
            0.62 if self.task.needs_recovery(state[self.task.qslice]) else SEARCH.sigma
        )
        return super().plan(state)

    def _search_controls(self, x, proposal, rule):
        return search_batch(
            proposal,
            gtsam.CEM(3, 0.05),
            self.warm.T,
            self.edges[-1] / self.h,
            self.iterations,
            lambda packed: self._score_batch(x, packed),
            bounded=True,
        ).T


class KnotObjective(Task):
    """Score posture, speed and body motion at the native tracking graph knots."""

    def _objective(self, q, v, sensors, u, terminal=False):
        cost = super()._objective(q, v, sensors, u, terminal)
        height = 1.3 + q[..., 0]
        return (
            cost
            + 35 * (1 - np.cos(q[..., 2]))
            + 5 * (v[..., 1] - 1.65) ** 2
            + 100 * np.maximum(1.06 - height, 0) ** 2
            + 1.5 * v[..., 0] ** 2
            + 0.25 * v[..., 2] ** 2
        )


class PrimitiveObjective(Task):
    """Track mean speed over each constant-control interval in both native branches."""

    speed_weight = 48.0
    speed_reference = 1.68

    def _objective(self, q, v, sensors, u, terminal=False):
        cost = super()._objective(q, v, sensors, u, terminal)
        tilt = np.cos(q[..., 2])
        return (
            cost
            + 72 * (1 - tilt)
            + 270 * np.maximum(1.12 - 1.3 - q[..., 0], 0) ** 2
            + 200 * np.maximum(np.cos(np.deg2rad(16)) - tilt, 0) ** 2
            + 2 * v[..., 0] ** 2
            + 0.25 * v[..., 2] ** 2
        )

    def step_cost(self, state, control, duration=None):
        duration = self.control_dt if duration is None else duration
        next_state, cost = super().step_cost(state, control, duration)
        speed = (next_state[self.qslice][1] - state[self.qslice][1]) / duration
        return (
            next_state,
            cost + duration * self.speed_weight * (speed - self.speed_reference) ** 2,
        )

    def _path_cost(self, initial, states):
        # The eight calibration paths use the same integral as the native graph.
        widths = self.knot_durations(self.knots)
        ends = np.rint(np.cumsum(widths) / self.dt).astype(int) - 1
        position = states[:, ends, self.qslice][:, :, 1]
        start = initial[:, self.qslice][:, 1, None]
        speed = np.diff(np.concatenate([start, position], axis=1), axis=1) / widths
        return self.speed_weight * ((speed - self.speed_reference) ** 2 @ widths)


class WalkerTrackingPlanner(Planner):
    """Choose a posture-safe warm start before the native knot-graph update."""

    def warm_start_rollouts(self):
        # Robust MPPI needs five equal native populations after the three
        # threshold/return paths. The other tracking rules can use 64 starts.
        return 65 if self.method == "RobustMPPI" else 64

    def prepare_warm_start(self, x):
        if not hasattr(self, "walking"):
            self.walking = WalkingObjective(
                "walker", self.seed, rollout_threads=self.task.rollout_threads
            )
        count = self.warm_start_rollouts()
        candidates = np.clip(
            self.warm + 0.36 * self.rng.standard_normal((count, self.h, self.nu)), -1, 1
        )
        candidates[0] = self.warm
        scores = self.walking.batch_scores(x, candidates)
        self._batched_work(count)
        self.warm = candidates[np.argmin(scores)]

    def reference_warm_start(self, shifted):
        return self.warm


class WalkingControllers:
    def __init__(self, trained=None):
        self.trained = trained

    def make_planner(self, method, seed, task):
        objective = RecoveryObjective if method == "CEM" else WalkingObjective
        if method in WARM_START_METHODS:
            objective = KnotObjective
        elif method == "Primitives":
            objective = PrimitiveObjective
        model = objective("walker", seed, rollout_threads=task.rollout_threads)
        model.decision_dt = task.decision_dt
        if method == "gpc_plus":
            fitted = replace(
                self.trained,
                samples=SEARCH.samples,
                iterations=SEARCH.updates,
                sampling_profile=SEARCH,
            )
            return fitted.make_planner(method, seed, model)
        planner = WalkerCEM if method == "CEM" else Planner
        sigma = SEARCH.sigma
        if method in WARM_START_METHODS:
            planner, sigma = WalkerTrackingPlanner, 0.12
        updates = 2 if method == "CEM" else SEARCH.updates
        return planner(
            method,
            model,
            model.knots,
            SEARCH.samples,
            seed,
            updates,
            sigma=sigma,
            advance=SEARCH.advance,
            exact_budget=True,
            mppi_beta=SEARCH.mppi_beta,
            tsallis_cutoff=2 / SEARCH.mppi_beta,
            piecewise_segments=2 if method in ("PiecewiseMPPI", "Primitives") else None,
        )


def evaluate(directory, cfg, method, seed, factory, study="walker", *, refresh=False):
    path = directory / "studies" / study / "walker" / f"{method}-{seed}.json"
    if refresh or not path.is_file():
        if factory is None:
            raise FileNotFoundError(path)
        save(path, episode("walker", method, seed, cfg, factory))
    row = json.loads(path.read_text())
    stats = row["stats"]
    if (row["task"], row["method"], row["seed"]) != ("walker", method, seed):
        raise ValueError(f"Wrong identity in {path}")
    decisions = round(cfg["seconds"] / row["decision_dt"])
    online = SEARCH.samples * decisions
    physical = 0 if method in ("gpc", "po_mpc") else online
    predictions = online if method == "po_mpc" else 0
    if (
        decisions != 1000
        or stats["decisions"] != decisions
        or stats["rollouts"] - stats["calibration_rollouts"] != physical
        or stats.get("model_rollouts", 0) != predictions
        or (method in ("gpc", "po_mpc") and stats["flow_trajectories"] != decisions)
    ):
        raise ValueError(f"Wrong search budget in {path}")
    held = endpoint(row, 20)
    windows = sum(endpoint(row, t) for t in (12, 14, 16, 18, 20))
    print(method, seed, held, flush=True)
    result = dict(seed=seed, held=held, late_windows=windows, mean_cost=row["mean_cost"])
    if not held and method in ("gpc", "po_mpc"):
        obs = np.asarray(row["observations"])
        low = np.flatnonzero(1.3 + obs[:, 2] < 0.65)
        result["first_low_height_s"] = float((low[0] + 1) * row["tick_dt"]) if low.size else None
        final = obs[-round(2 / row["tick_dt"]):]
        result["final_min_height"] = float(1.3 + final[:, 2].min())
        result["final_max_pitch_deg"] = float(np.rad2deg(np.arccos(np.clip(final[:, 0].min(), -1, 1))))
        result["final_mean_speed"] = float(final[:, 10].mean())
    return result


def run_flow(directory, cfg, trained, workers=3):
    # Verify the original direct policy before changing the hybrid search.
    seed = cfg["seeds"][0]
    reference = json.loads(
        (directory / "episodes/walker" / f"gpc-{seed}.json").read_text()
    )
    direct = episode("walker", "gpc", seed, cfg, trained)
    np.testing.assert_allclose(
        direct["controls"], reference["controls"], rtol=0, atol=1e-10
    )
    # Each episode owns its simulator data and proposal RNG. Only the fitted
    # flow weights are shared, and GPCProposal generates from explicit seeds.
    with ThreadPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(
                evaluate, directory, cfg, "gpc_plus", seed, WalkingControllers(trained)
            )
            for seed in (*cfg["seeds"], *HOLDOUT)
        ]
        for job in jobs:
            job.result()


def run(directory, workers, group):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if (
        cfg["seconds"] != 20
        or cfg["decision_stride"] != 1
        or set(cfg["seeds"]) & set(HOLDOUT)
    ):
        raise ValueError("Expected full-rate 20-second episodes with disjoint starts")
    seeds = [*cfg["seeds"], *HOLDOUT]
    if group == "reference":
        with ProcessPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(
                    evaluate,
                    directory,
                    cfg,
                    "PredictiveSampling",
                    s,
                    SEARCH,
                    "walker_reference",
                )
                for s in cfg["seeds"]
            ]
            for job in jobs:
                job.result()
        return
    if group in ("search", "all"):
        with ProcessPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(evaluate, directory, cfg, m, s, WalkingControllers())
                for s in seeds
                for m in METHODS
                if m in SAMPLERS
            ]
            for job in jobs:
                job.result()
    if group in ("flow", "all"):
        from learned import train_learned

        seed = cfg["training_seed"]
        task, _ = new_task("walker", seed, cfg)
        trained, _ = train_learned(
            task,
            "gpc",
            task.knots,
            cfg["samples"],
            seed,
            iterations=cfg["iterations"],
            cycles=cfg["cycles"],
            steps=cfg["train_steps"],
            gpc_envs=cfg["gpc_envs"],
        )
        run_flow(directory, cfg, trained, min(workers, 3))
    if group in ("learned", "all"):
        from studies.walker_learning import run as run_learned

        run_learned(directory, workers)
    if group in ("summary", "all"):
        results = {
            method: [evaluate(directory, cfg, method, seed, None) for seed in seeds]
            for method in METHODS
        }
        save(
            directory / "studies/walker.json",
            dict(seeds=cfg["seeds"], holdout=HOLDOUT, methods=METHODS, results=results),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--group",
        choices=("all", "search", "flow", "learned", "summary", "reference"),
        default="all",
    )
    args = p.parse_args()
    run(args.directory, args.workers, args.group)
