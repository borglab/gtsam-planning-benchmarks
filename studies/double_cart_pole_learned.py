"""Evaluate direct flow, hybrid search and learned-model search on double cart-pole.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import time

import gtsam
import gtsam_unstable as gu
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, save
from learned import FLOW_STEPS, score_raw, work
from planners import advance_tape, control_spread
from po_learning import train_po
from studies.cart_pole import PROFILES
from studies.double_cart_pole import BalanceModel
from studies.double_cart_pole_prior import (
    DemonstrationPrior,
    REFERENCE_SEEDS,
    FLOW_SEEDS,
    TEACHER_DECISIONS,
)
from studies.settling import endpoint


class ResidualTask:
    """Collect learned-model transitions using the same feedback coordinates as deployment."""

    def __init__(self, model, prior):
        self.model, self.prior = model, prior

    def __getattr__(self, key):
        return getattr(self.model, key)

    def observation(self, state):
        tape, scale = self.prior.coordinates(state)
        return np.r_[self.model.observation(state), tape[0], scale]

    def step_cost(self, state, residual, duration):
        tape, scale = self.prior.coordinates(state)
        return self.model.step_cost(
            state, np.clip(tape[0] + scale * residual, -1, 1), duration
        )


class Flow:
    """Fit a native conditional flow to expert corrections on disjoint demonstrations."""

    def __init__(self, model, prior, paths):
        observations, targets = [], []
        for path in paths:
            with np.load(path) as data:
                for x, target in zip(data["states"], data["plans"]):
                    nominal, scale = prior.coordinates(x)
                    observations.append(
                        np.r_[np.arcsinh(model.observation(x)), nominal[:, 0], scale]
                    )
                    targets.append(
                        np.clip((target - nominal) / max(0.01, scale), -1, 1)[:, 0]
                    )
        obs = np.array(observations)
        self.center, self.scale = obs.mean(0), np.maximum(0.15, obs.std(0))
        self.model = gu.GenerativePredictiveControl(
            obs.shape[1], 1, model.knots, 96, 13007
        )
        target = np.array(targets).T
        self.loss = self.model.fitAdamW(
            ((obs - self.center) / self.scale).T,
            np.zeros_like(target),
            target,
            16000,
            64,
            0.001,
            2.0,
        )

    def condition(self, task, state, nominal, scale):
        return (
            np.r_[np.arcsinh(task.observation(state)), nominal[:, 0], scale]
            - self.center
        ) / self.scale


class Controller:
    """Map a frozen learner’s residual controls to normalized actuator commands."""

    def __init__(self, factory, method, seed):
        self.factory, self.method = factory, method
        self.stats = work()
        self.rng = np.random.default_rng(seed)
        self.previous = np.zeros((factory.task.knots, 1))
        if method == "po_mpc":
            self.search = factory.po.make_planner(method, seed, factory.residual_task)
            self.stats = self.search.stats

    def plan(self, x):
        f = self.factory
        base, scale = f.prior.coordinates(x)
        if self.method == "po_mpc":
            return np.clip(base + scale * self.search.plan(x), -1, 1)
        self.stats["decisions"] += 1
        if self.method == "prior":
            return base
        y = f.flow.condition(f.task, x, base, scale)
        if self.method == "gpc":
            residual = f.flow.model.generate(
                y, np.zeros((1, f.task.knots)), 1.0, FLOW_STEPS
            ).T
            chosen = base + scale * np.clip(residual, -1, 1)
            flows = 1
        else:
            self.previous = advance_tape(
                f.task.knot_durations(f.task.knots), self.previous, f.task.decision_dt
            )
            sigma = control_spread(f.task, x, 0.4, True)
            proposal = gu.GPCProposal(
                f.flow.model,
                y,
                np.array([[sigma**2]]),
                64,
                64,
                0.0,
                FLOW_STEPS,
                int(self.rng.integers(2**31)),
            )
            rule = gtsam.PredictiveSampling()
            state = proposal.initialize(self.previous.T)
            batch = proposal.sample(
                state, gtsam.Values(), f.task.horizon / f.task.knots, True
            )
            tapes = batch.controls.copy().reshape(128, f.task.knots)
            balance = f.task.balance_tape(x)
            tapes[32:64] += balance - self.previous[:, 0]
            tapes[63] = balance
            # Flow draws start from noise in residual coordinates. Local draws are physical controls.
            tapes[64:] = base.T + scale * np.clip(tapes[64:], -1, 1)
            batch.controls = np.clip(tapes, -1, 1).reshape(1, -1)
            rule.apply(
                proposal,
                state,
                batch,
                score_raw(f.task, x, batch.controls, f.task.knots, self.stats),
            )
            chosen = state.mean.T
            flows = 64
        self.stats["flow_trajectories"] += flows
        self.stats["flow_steps"] += flows * FLOW_STEPS
        self.previous = np.clip(chosen, -1, 1)
        return self.previous.copy()


@dataclass
class LearnedPolicies:
    task: BalanceModel
    prior: DemonstrationPrior
    flow: Flow | None = None
    residual_task: ResidualTask | None = None
    po: object = None

    def make_planner(self, method, seed, task):
        return Controller(self, method, seed)


def run(directory, methods, seeds):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    out = directory / "studies/double_cart_pole_planners"
    train = out / "training"
    task = BalanceModel(cfg["training_seed"], cfg["rollout_threads"])
    task.decision_dt = task.control_dt
    if set(seeds).intersection((*REFERENCE_SEEDS, *FLOW_SEEDS)):
        raise ValueError("Evaluation starts overlap the demonstrations")
    reference_paths = [train / f"teacher-{s}.npz" for s in REFERENCE_SEEDS]
    flow_paths = [train / f"teacher-{s}.npz" for s in FLOW_SEEDS]
    f = LearnedPolicies(task, DemonstrationPrior(task, reference_paths))
    started = time.perf_counter()
    if {"gpc", "gpc_plus"} & set(methods):
        f.flow = Flow(f.task, f.prior, flow_paths)
        save(
            out / "training-flow.json",
            dict(
                task="double_cart_pole",
                family="gpc",
                losses=[f.flow.loss],
                elapsed_seconds=time.perf_counter() - started,
                teacher_rollouts_per_episode=TEACHER_DECISIONS * 128 + 8,
                teacher_episodes=64,
                teacher_decisions_per_episode=TEACHER_DECISIONS,
                prior_seeds=list(REFERENCE_SEEDS),
                supervision_seeds=list(FLOW_SEEDS),
                gradient_steps=16000,
            ),
        )
    if "po_mpc" in methods:
        f.residual_task = ResidualTask(f.task, f.prior)
        trained, diag = train_po(
            f.residual_task,
            f.task.knots,
            32,
            cfg["training_seed"],
            iterations=2,
            cycles=192,
            steps=48,
        )
        diag.update(
            task="double_cart_pole",
            family="po_mpc",
            elapsed_seconds=diag["wall_seconds"],
            prior_seeds=list(REFERENCE_SEEDS),
        )
        save(out / "training-po_mpc.json", diag)
        f.po = replace(
            trained, samples=128, iterations=1, sampling_profile=PROFILES["stabilized"]
        )
    for method in methods:
        for seed in seeds:
            row = episode("double_cart_pole", method, seed, cfg, f)
            save(out / "double_cart_pole" / f"{method}-{seed}.json", row)
            print(method, seed, endpoint(row, 20), row["mean_cost"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=("prior", "gpc", "gpc_plus", "po_mpc"),
        required=True,
    )
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    a = p.parse_args()
    run(a.directory, a.methods, a.seeds)
