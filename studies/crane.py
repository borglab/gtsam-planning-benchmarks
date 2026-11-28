"""Evaluate crane settling on matched targets from the released reset distribution.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import argparse
import json
import sys

import mujoco
import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, new_task, save

from planners import METHODS, Planner
from studies.cart_pole import Profile
from studies.settling import endpoint
from tasks import Task

HOLDOUT = tuple(range(211, 221))
SEARCH = Profile("Crane settling", 128, 1, 0.08, True, True, 4096.0, 2 / 4096.0)


class HangingLoad:
    """Estimate the closest free-hanging vertical equilibrium of the pinned model."""

    def __init__(self, model):
        d = mujoco.MjData(model)
        self.lo, self.hi = model.actuator_ctrlrange.T.copy()
        gains = model.actuator_gainprm[:, 0]
        weight = -float(model.body("payload").mass[0] * model.opt.gravity[2])
        self.stretch = weight / gains[2]
        self.payload_length = np.linalg.norm(
            model.site("payload_top").pos - model.site("payload_end").pos
        )
        torque = []
        for angle in (0.0, np.pi / 2):
            d.qpos[1] = angle
            mujoco.mj_forward(model, d)
            tip = d.site("boom_end").xpos
            pivot = d.xanchor[model.joint("luff").id]
            if angle == 0:
                self.pivot_height = pivot[2]
                self.radius, self.rise = tip[1] - pivot[1], tip[2] - pivot[2]
            torque.append((d.qfrc_bias[1] + weight * (tip[1] - pivot[1])) / gains[1])
        self.gravity_offset = np.array(torque)
        joint_limit = model.joint("luff").range[1]
        self.max_angle = brentq(
            lambda q: self.luff_command(q) - self.hi[1], 0, joint_limit
        )

    def luff_command(self, pitch):
        return pitch + self.gravity_offset @ [np.cos(pitch), np.sin(pitch)]

    @lru_cache(maxsize=2048)
    def closest(self, target):
        goal = np.asarray(target)
        yaw = np.clip(np.arctan2(-goal[0], goal[1]), self.lo[0], self.hi[0])
        direction = np.array([-np.sin(yaw), np.cos(yaw)])

        def pose(pitch):
            c, s = np.cos(pitch), np.sin(pitch)
            radius = self.radius * c - self.rise * s
            height = self.pivot_height + self.radius * s + self.rise * c
            length = np.clip(
                height - goal[2] - self.payload_length - self.stretch,
                self.lo[2],
                self.hi[2],
            )
            position = np.r_[
                radius * direction, height - length - self.payload_length - self.stretch
            ]
            return np.linalg.norm(position - goal), length

        interior = minimize_scalar(
            lambda q: pose(q)[0] ** 2, bounds=(0, self.max_angle), method="bounded"
        )
        pitch = min((0.0, interior.x, self.max_angle), key=lambda q: pose(q)[0])
        distance, length = pose(pitch)
        physical = np.array([yaw, self.luff_command(pitch), length])
        return float(distance), 2 * (physical - self.lo) / (self.hi - self.lo) - 1


class SettlingObjective(Task):
    """Give payload swing additional weight inside the planning horizon."""

    def _objective(self, q, v, sensors, u, terminal=False):
        return super()._objective(q, v, sensors, u, terminal) + 0.45 * (
            self._s(sensors, "payload_vel") ** 2
        ).sum(axis=-1)


class SettlingPlanner(Planner):
    def prepare_warm_start(self, state):
        if not self.stats["decisions"]:
            self.center = HangingLoad(self.task.model).closest(
                tuple(state[self.task.nphysics : self.task.nphysics + 3])
            )[1]
            self.warm[:] = self.center
        else:
            self.warm += 0.1 * (self.center - self.warm)

    def reference_warm_start(self, shifted):
        return shifted + 0.1 * (self.center - shifted)


class CraneSearch:
    def make_planner(self, method, seed, task):
        model = SettlingObjective("crane", seed, rollout_threads=task.rollout_threads)
        model.decision_dt = task.decision_dt
        return SettlingPlanner(
            method,
            model,
            model.knots,
            128,
            seed,
            1,
            sigma=0.10,
            advance=True,
            scale_noise=True,
            exact_budget=True,
            mppi_beta=4096.0,
            tsallis_cutoff=2 / 4096.0,
        )


class CenteredCrane(Task):
    """Learn corrections around a target-dependent constant actuator command."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.workspace = HangingLoad(self.model)

    def center(self, x):
        return self.workspace.closest(tuple(x[self.nphysics : self.nphysics + 3]))[1]

    def commands(self, state, residual):
        return np.clip(self.center(state) + 0.3 * residual, -1, 1)

    @lru_cache(maxsize=2048)
    def reference_frame(self, goal):
        workspace = self.workspace
        command = self._physical(workspace.closest(goal)[1])
        yaw = command[0]
        pitch = brentq(
            lambda q: workspace.luff_command(q) - command[1],
            -0.001,
            workspace.max_angle + 0.001,
        )
        c, s = np.cos(pitch), np.sin(pitch)
        radius = workspace.radius * c - workspace.rise * s
        length = command[2] + workspace.stretch
        height = (
            workspace.pivot_height
            + workspace.radius * s
            + workspace.rise * c
            - length
            - workspace.payload_length / 2
        )
        axes = np.array([[-np.sin(yaw), np.cos(yaw)], [-np.cos(yaw), -np.sin(yaw)]])
        reference = np.zeros(self.nx)
        reference[self.qslice] = np.r_[
            yaw, pitch, radius * axes[0], height, 1.0, 0.0, 0.0, 0.0
        ]
        return reference, axes, pitch, length

    def observation(self, state):
        reference, axes, pitch, length = self.reference_frame(
            tuple(state[self.nphysics : self.nphysics + 3])
        )
        error = self.diff_state(state, reference).reshape(2, self.model.nv)
        # Rotate horizontal displacements, rotations, and their rates into boom coordinates.
        for start in (2, 5):
            error[:, start : start + 2] = error[:, start : start + 2] @ axes.T
        e = np.arcsinh(error.ravel())
        return np.r_[e, e * pitch, e * length, pitch, length]

    def step(self, state, control, duration=None):
        return super().step(state, self.commands(state, control), duration)

    def batch_scores(self, x, controls):
        if x.ndim == 1:
            physical = self.commands(x, controls)
        else:
            physical = np.stack(
                [
                    self.commands(state, tape)
                    for state, tape in zip(x, controls, strict=True)
                ]
            )
        return super().batch_scores(x, physical)


def measure(directory, cfg, method, seed, controller):
    path = directory / "studies/crane/crane" / f"{method}-{seed}.json"
    if not path.is_file():
        if controller is None:
            raise FileNotFoundError(path)
        save(path, episode("crane", method, seed, cfg, controller))
    row = json.loads(path.read_text())
    stats = row["stats"]
    totals = (
        stats["decisions"],
        stats["rollouts"] - stats["calibration_rollouts"],
        stats.get("model_rollouts", 0),
    )
    if totals != (
        600,
        0 if method in ("gpc", "po_mpc") else 128 * 600,
        128 * 600 if method == "po_mpc" else 0,
    ):
        raise ValueError(f"Wrong crane budget for {method}, seed {seed}: {totals}")
    if method in ("gpc", "po_mpc") and stats["flow_trajectories"] != 600:
        raise ValueError("Expected one nominal flow plan per decision")
    obs = np.asarray(row["observations"])[-60:]
    return dict(
        seed=seed,
        held=endpoint(row, 20),
        mean_cost=row["mean_cost"],
        max_error=float(np.linalg.norm(obs[:, :3], axis=1).max()),
        max_speed=float(np.linalg.norm(obs[:, 3:6], axis=1).max()),
    )


def native(job):
    directory, cfg, method, seed = job
    return measure(directory, cfg, method, seed, CraneSearch())


def run(directory, group, workers):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if (
        cfg["seconds"] != 20
        or cfg["decision_stride"] != 1
        or set(cfg["seeds"]).intersection(HOLDOUT)
    ):
        raise ValueError(
            "The paired crane study requires 20 seconds, 30 Hz and independent holdouts"
        )
    cfg["rollout_threads"] = 1
    seeds = (*cfg["seeds"], *HOLDOUT)
    if group in ("all", "search"):
        with ProcessPoolExecutor(workers) as pool:
            list(
                pool.map(
                    native,
                    [(directory, cfg, m, seed) for m in METHODS for seed in seeds],
                )
            )
    if group in ("all", "learned"):
        from studies.crane_learning import evaluate_learned

        evaluate_learned(directory, cfg, seeds)
    if group in ("all", "summary"):
        methods = (*METHODS, "gpc", "gpc_plus", "po_mpc")
        model = Task("crane")
        workspace = HangingLoad(model.model)
        targets = {}
        for seed in seeds:
            x = model.reset(seed)
            goal = tuple(x[model.nphysics : model.nphysics + 3])
            targets[seed] = dict(
                position=goal, static_distance=workspace.closest(goal)[0]
            )
        results = {
            m: [measure(directory, cfg, m, seed, None) for seed in seeds]
            for m in methods
        }
        save(
            directory / "studies/crane_settling.json",
            dict(
                methods=methods,
                seeds=cfg["seeds"],
                holdout=HOLDOUT,
                targets=targets,
                results=results,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--group", choices=("all", "search", "learned", "summary"), default="all"
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.directory, args.group, args.workers)
