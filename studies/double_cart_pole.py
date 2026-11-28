"""Predictive sampling for double cart-pole swing-up and capture at 128 rollouts.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import gtsam
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, save
from planners import Planner
from studies.cart_pole import Profile
from studies.settling import endpoint
from tasks import Task


def angle_error(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class BalanceModel(Task):
    """Use a local value estimate at the planning horizon; evaluation uses the Hydrax task."""

    def __init__(self, seed, threads, terminal_value=True):
        from scipy.linalg import solve_discrete_are

        super().__init__("double_cart_pole", seed, rollout_threads=threads)
        self.terminal_value = terminal_value
        upright = mujoco.MjData(self.model)
        upright.qpos[:] = [0, np.pi, 0]
        mujoco.mj_forward(self.model, upright)
        A, B = np.empty((6, 6)), np.empty((6, 1))
        mujoco.mjd_transitionFD(self.model, upright, 1e-6, True, A, B, None, None)
        Q, R = np.diag([1.0, 5.0, 5.0, 0.15, 0.15, 0.15]), np.array([[0.1]])
        self.value_matrix = solve_discrete_are(A, B, self.dt * Q, self.dt * R)
        # Hold each control over eight simulation steps to obtain the knot dynamics.
        augmented = np.block([[A, B], [np.zeros((1, 6)), np.ones((1, 1))]])
        widths = self.knot_durations(self.knots)
        if not np.allclose(widths, widths[0]):
            raise ValueError("The balance proposal assumes equal knot durations")
        transition = np.linalg.matrix_power(augmented, round(widths[0] / self.dt))
        self.knot_A, self.knot_B = transition[:6, :6], transition[:6, 6]
        b = self.knot_B
        P = solve_discrete_are(self.knot_A, b[:, None], Q, R)
        self.gain = (b @ P @ self.knot_A) / (R.item() + b @ P @ b)

    @staticmethod
    def error(q, v):
        # Joint 2 is relative; at upright q1 = π modulo 2π and q2 = 0 modulo 2π.
        return np.stack(
            (
                q[..., 0],
                angle_error(q[..., 1] - np.pi),
                angle_error(q[..., 2]),
                v[..., 0],
                v[..., 1],
                v[..., 2],
            ),
            axis=-1,
        )

    def _objective(self, q, v, sensors, u, terminal=False):
        cost = super()._objective(q, v, sensors, u, terminal)
        if terminal and self.terminal_value:
            err = self.error(q, v)
            value = np.einsum("...i,ij,...j->...", err, self.value_matrix, err)
            cost += 2 * value / (1 + value / 100)
        return cost

    def balance_tape(self, x):
        err = self.error(x[self.qslice], x[self.vslice])
        controls = np.empty(self.knots)
        for k in range(self.knots):
            controls[k] = np.clip(-self.gain @ err, -1, 1)
            err = self.knot_A @ err + self.knot_B * controls[k]
        return controls


class BalanceSamplingPlanner(Planner):
    """Allocate part of the Gaussian population to a balance-centered proposal."""

    def _search_controls(self, x, proposal, rule):
        state = proposal.initialize(self.warm.T)
        batch = proposal.sample(
            state, gtsam.Values(), self.task.horizon / self.h, rule.includesIncumbent()
        )
        controls = batch.controls.copy()
        tapes = controls.reshape(self.samples, self.h)
        balance = self.task.balance_tape(x)
        # Predictive sampling includes the incumbent among the 96 warm-centered tapes.
        # Every rule gets 31 recentered draws and the exact balance tape.
        tapes[-32:] += balance - self.warm[:, 0]
        tapes[-1] = balance
        batch.controls = np.clip(controls, -1, 1)
        costs = self._score_batch(x, batch.controls)
        rule.apply(proposal, state, batch, costs)
        return state.mean.T


@dataclass(frozen=True)
class BalanceProfile:
    balance_draws: bool = True
    terminal_value: bool = True

    def make_planner(self, method, seed, task):
        model = BalanceModel(seed, task.rollout_threads, self.terminal_value)
        model.decision_dt = task.decision_dt
        planner = BalanceSamplingPlanner if self.balance_draws else Planner
        return planner(
            method,
            model,
            model.knots,
            128,
            seed,
            1,
            sigma=0.4,
            advance=True,
            scale_noise=True,
            exact_budget=True,
        )


PROFILES = {
    "balance": BalanceProfile(),
    "reference": Profile("Kurtz settings", samples=128, updates=1, sigma=0.3),
    "warm": BalanceProfile(False, False),
    "proposal": BalanceProfile(True, False),
    "value": BalanceProfile(False, True),
}


def evaluate(job):
    directory, cfg, seed, profile, target = job
    row = episode("double_cart_pole", "PredictiveSampling", seed, cfg, profile)
    stats = row["stats"]
    if (
        stats["decisions"] != 1000
        or stats["rollouts"] != 128000 + stats["calibration_rollouts"]
        or stats["calibration_rollouts"] != 8
    ):
        raise ValueError("Unexpected predictive-sampling budget")
    path = directory / target / "double_cart_pole" / f"PredictiveSampling-{seed}.json"
    save(path, row)
    sys.path.insert(0, str(ROOT / "tests"))
    from audit_results import replay

    audit = replay((path, cfg))
    return dict(
        seed=seed,
        held=endpoint(row, 20),
        held10=endpoint(row, 10),
        mean_cost=row["mean_cost"],
        ticks=audit[3],
        max_cost_error=audit[5],
        max_observation_error=audit[6],
    )


def run(directory, workers, name):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    seeds, heldout = cfg["seeds"], list(range(211, 221))
    if cfg["seconds"] != 20 or cfg["decision_stride"] != 1 or set(seeds) & set(heldout):
        raise ValueError(
            "Expected a 20-second full-rate run with disjoint evaluation groups"
        )
    if name != "balance":
        heldout = []
    target = Path("studies/double_cart_pole")
    if name != "balance":
        target = target / name
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(
                evaluate,
                [
                    (directory, cfg, seed, PROFILES[name], target)
                    for seed in seeds + heldout
                ],
            )
        )
    save(
        directory / target.with_suffix(".json"),
        dict(seeds=seeds, holdout=heldout, rows=rows),
    )
    print(f"Held at 20 seconds: {sum(r['held'] for r in rows)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--profile", choices=PROFILES, default="balance")
    args = parser.parse_args()
    run(args.directory, args.workers, args.profile)
