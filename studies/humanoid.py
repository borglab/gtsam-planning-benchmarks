"""Score torso height and tilt while searching for a G1 stand-up motion.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, save
from learned import work
from planners import METHODS, Planner
from studies.settling import endpoint
from scipy.spatial.transform import Rotation
from tasks import Task, _upright


class StandingObjective(Task):
    """Add physical attitude and height penalties at the native graph knots."""

    def _objective(self, q, v, sensors, controls, terminal=False):
        cost = super()._objective(q, v, sensors, controls, terminal)
        vertical = _upright(self._s(sensors, "imu-body-quat"))[..., 2]
        height = self._s(sensors, "benchmark_torso_position")[..., 2]
        return (
            cost
            + 8 * (1 - vertical)
            + 32 * np.maximum(0.87 - height, 0) ** 2
            + 0.06 * np.sum(v[..., 3:6] ** 2, axis=-1)
            + 0.04 * v[..., 2] ** 2
        )


class BalanceFeedback:
    """Track nominal joint angles and stabilize body pitch and roll through the ankles."""

    def __init__(self, task):
        self.task = task
        m = task.model
        joints = m.actuator_trnid[:, 0]
        self.positions = m.jnt_qposadr[joints]
        self.velocities = m.jnt_dofadr[joints]
        self.ankles = {
            axis: [
                m.actuator(f"{side}_ankle_{axis}_joint").id
                for side in ("left", "right")
            ]
            for axis in ("roll", "pitch")
        }

    def command(self, state):
        t = self.task
        q, v = state[t.qslice], state[t.vslice]
        velocity = (
            4 * (t.qstand[self.positions] - q[self.positions])
            - 0.15 * v[self.velocities]
        )
        up = Rotation.from_quat(q[3:7], scalar_first=True).inv().apply([0, 0, 1.0])
        for axis, angle, rate in (
            ("pitch", -np.arctan2(up[0], up[2]), v[4]),
            ("roll", np.arctan2(up[1], up[2]), v[3]),
        ):
            velocity[self.ankles[axis]] += 6 * angle + 0.9 * rate
        return np.clip(velocity / t.hi, -1, 1)


class BalanceOnly:
    """Apply the stance feedback at every tick, including while the robot is down."""

    def make_planner(self, method, seed, task):
        feedback = BalanceFeedback(task)

        class Controller:
            def __init__(self):
                self.stats = work()

            def plan(self, state):
                self.stats["decisions"] += 1
                return np.tile(feedback.command(state), (task.knots, 1))

        return Controller()


def balance_ablation(directory, cfg, seeds):
    holds = {}
    for seed in seeds:
        path = (
            directory
            / "studies/humanoid/ablations/humanoid"
            / f"balance_only-{seed}.json"
        )
        row = episode("humanoid", "balance_only", seed, cfg, BalanceOnly())
        save(path, row)
        holds[seed] = endpoint(row, 20)
    save(directory / "studies/humanoid/training/balance-holds.json", holds)


class StandingPlanner(Planner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback = BalanceFeedback(self.task)

    def plan(self, state):
        obs = self.task.observation(state)
        self.balance = obs[0] > 0.72 and obs[3] > 0.8
        self.sigma = 0.045 if self.balance else 0.38
        return super().plan(state)

    def warm_start_rollouts(self):
        # Reserve four warm starts before robust MPPI's five equal populations.
        return 4 if self.method == "RobustMPPI" else 0

    def prepare_warm_start(self, state):
        if self.balance:
            self.warm = 0.25 * self.warm + 0.75 * self.feedback.command(state)
        if self.method == "RobustMPPI":
            trials = np.tile(self.warm, (4, 1, 1))
            trials[1:] += self.rng.normal(0, self.sigma, trials[1:].shape)
            trials = np.clip(trials, -1, 1)
            self.warm = trials[np.argmin(self.task.batch_scores(state, trials))]
            self._batched_work(4)


class StandSearch:
    def make_planner(self, method, seed, task):
        model = StandingObjective(
            "humanoid", seed, rollout_threads=task.rollout_threads
        )
        model.decision_dt = task.decision_dt
        return StandingPlanner(
            method,
            model,
            model.knots,
            32,
            seed,
            1,
            advance=True,
            exact_budget=True,
            mppi_beta=512.0,
            tsallis_cutoff=2 / 512.0,
        )


HOLDOUT = tuple(range(211, 221))


GPC_PROFILES = {"gpc": "iterative_20s", "gpc_plus": "iterative_20s"}


def evaluate(directory, cfg, method, seed, factory, *, profile=""):
    path = (
        directory / "studies/humanoid" / profile / "humanoid" / f"{method}-{seed}.json"
    )
    if not path.exists() or (profile and factory is not None):
        if factory is None:
            raise FileNotFoundError(path)
        save(path, episode("humanoid", method, seed, cfg, factory))
    row = json.loads(path.read_text())
    stats = row["stats"]
    if len(row["costs"]) != 1000 or stats["decisions"] != 1000:
        raise ValueError(f"Wrong humanoid episode length in {path}")
    physical = stats["rollouts"] - stats["calibration_rollouts"]
    model_rollouts = stats.get("model_rollouts", 0)
    if (physical, model_rollouts) != (
        0 if method in ("gpc", "po_mpc") else 32000,
        32000 if method == "po_mpc" else 0,
    ):
        raise ValueError(f"Wrong humanoid rollout budget in {path}")
    expected_flows = {"gpc": 1000, "gpc_plus": 16000, "po_mpc": 1000}
    if (
        method in expected_flows
        and stats["flow_trajectories"] != expected_flows[method]
    ):
        raise ValueError(f"Wrong humanoid flow budget in {path}")
    obs = np.asarray(row["observations"])[-100:]
    return dict(
        seed=seed,
        held=endpoint(row, 20),
        mean_cost=row["mean_cost"],
        min_height=float(obs[:, 0].min()),
        max_tilt=float(np.rad2deg(np.arccos(obs[:, 3].min().clip(-1, 1)))),
    )


def native(job):
    directory, cfg, method, seed = job
    return evaluate(directory, cfg, method, seed, StandSearch())


def run(directory, workers, group):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if (
        cfg["seconds"] != 20
        or cfg["decision_stride"] != 1
        or set(cfg["seeds"]).intersection(HOLDOUT)
    ):
        raise ValueError(
            "The paired humanoid study requires 20 seconds, 50 Hz and independent holdouts"
        )
    cfg["rollout_threads"] = 1
    seeds = (*cfg["seeds"], *HOLDOUT)
    if group in ("all", "search"):
        with ProcessPoolExecutor(workers) as pool:
            list(
                pool.map(
                    native,
                    [(directory, cfg, method, s) for method in METHODS for s in seeds],
                )
            )
    if group in ("all", "learned", "gpc"):
        from studies.humanoid_learning import run as run_learned

        run_learned(directory, workers, seeds, gpc_only=group == "gpc")
    if group in ("all", "baseline"):
        balance_ablation(directory, cfg, seeds)
    if group in ("all", "summary"):
        methods = (*METHODS, "gpc", "gpc_plus", "po_mpc")
        results = {
            m: [
                evaluate(directory, cfg, m, s, None, profile=GPC_PROFILES.get(m, ""))
                for s in seeds
            ]
            for m in methods
        }
        save(
            directory / "studies/humanoid.json",
            dict(
                methods=methods,
                seeds=cfg["seeds"],
                holdout=HOLDOUT,
                results=results,
                profiles=GPC_PROFILES,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--group",
        choices=("all", "search", "learned", "gpc", "baseline", "summary"),
        default="all",
    )
    args = parser.parse_args()
    run(args.directory, args.workers, args.group)
