"""Evaluate double cart-pole controllers with the same budget and physical hold test.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import gtsam

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import METHOD_NAMES, episode, save
from studies.double_cart_pole import BalanceModel, BalanceSamplingPlanner
from studies.settling import endpoint


class BalancePlanner(BalanceSamplingPlanner):
    """Apply a common balance prior within each algorithm’s trajectory budget."""

    def warm_start_rollouts(self):
        return 5 if self.method == "RobustMPPI" else 2

    def prepare_warm_start(self, x):
        if not hasattr(self, "native"):
            return
        balance = self.task.balance_tape(x)[:, None]
        fractions = np.linspace(0, 1, self.warm_start_rollouts())
        candidates = self.warm + fractions[:, None, None] * (balance - self.warm)
        scores = self._score_batch(x, candidates.reshape(-1, 1).T)
        self.warm = candidates[np.argmin(scores)]

    def reference_warm_start(self, shifted):
        # Robust MPPI takes the nominal tape from the prior state estimate.
        return self.warm if self.method == "RobustMPPI" else shifted

    def _search_controls(self, x, proposal, rule):
        if self.method == "CEM":
            rule = gtsam.CEM(4, 0.0175)
        return super()._search_controls(x, proposal, rule)


class Profile:
    def make_planner(self, method, seed, task):
        model = BalanceModel(seed, task.rollout_threads)
        model.decision_dt = task.decision_dt
        return BalancePlanner(
            method,
            model,
            model.knots,
            128,
            seed,
            1,
            sigma=0.4,
            scale_noise=True,
            advance=True,
            exact_budget=True,
            mppi_beta=8192.0,
            tsallis_cutoff=2.0 / 8192,
        )


def evaluate(job):
    directory, cfg, method, seed = job
    path = (
        directory
        / "studies/double_cart_pole_planners/double_cart_pole"
        / f"{method}-{seed}.json"
    )
    if path.is_file():
        row = json.loads(path.read_text())
    else:
        row = episode("double_cart_pole", method, seed, cfg, Profile())
        if method == "RobustMPPI":
            row["reference_warm_start"] = "scored"
        save(path, row)
    result = dict(
        method=method, seed=seed, held=endpoint(row, 20), cost=row["mean_cost"]
    )
    print(result, flush=True)
    return result


def summarize(directory, cfg):
    methods = [m for m in METHOD_NAMES if m not in ("neutral", "PredictiveSampling")]
    folder = directory / "studies/double_cart_pole_planners"
    holdout = list(range(211, 221))
    if set(cfg["seeds"]) & set(holdout):
        raise ValueError("Repeated tuning and held-out starts")
    # The ablation is outside the 16-column results table and its replay audit.
    sys.path.insert(0, str(ROOT / "tests"))
    from audit_results import replay

    groups = {}
    for method in [*methods, "prior"]:
        held = []
        for seed in [*cfg["seeds"], *holdout]:
            path = folder / "double_cart_pole" / f"{method}-{seed}.json"
            row = json.loads(path.read_text())
            if (row["task"], row["method"], row["seed"]) != (
                "double_cart_pole",
                method,
                seed,
            ):
                raise ValueError(f"Incorrect episode identity in {path}")
            stats = row["stats"]
            decisions = stats["decisions"]
            physical = stats["rollouts"] - stats.get("calibration_rollouts", 0)
            simulated = stats.get("model_rollouts", 0)
            expected_physical = 0 if method in ("gpc", "prior", "po_mpc") else 128
            expected_model = 128 if method == "po_mpc" else 0
            if decisions != 1000 or (physical, simulated) != (
                expected_physical * decisions,
                expected_model * decisions,
            ):
                raise ValueError(f"Incorrect work in {path}")
            if method == "prior":
                replay((path, cfg))
            held.append(endpoint(row, 20))
        groups[method] = dict(
            tuning=sum(held[: len(cfg["seeds"])]),
            heldout=sum(held[len(cfg["seeds"]) :]),
        )
    save(
        folder.with_suffix(".json"),
        dict(seeds=cfg["seeds"], holdout=holdout, methods=methods, holds=groups),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    cfg = json.loads((a.directory / "run.json").read_text())["settings"]
    if cfg["seconds"] != 20 or cfg["decision_stride"] != 1:
        p.error("Use the 20-second full-rate configuration")
    if a.methods is None and a.seeds is None:
        summarize(a.directory, cfg)
        sys.exit(0)
    if not a.methods or not a.seeds:
        p.error("Specify both --methods and --seeds to run episodes")
    with ProcessPoolExecutor(a.workers) as pool:
        list(
            pool.map(
                evaluate, [(a.directory, cfg, m, s) for s in a.seeds for m in a.methods]
            )
        )
