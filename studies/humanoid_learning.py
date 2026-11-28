"""Train iterative G1 predictive control and the demonstration prior used by PO-MPC.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import gtsam_unstable as gu
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tasks import Task
from benchmark import save
from learned import ResidualActions, TrainedGPC, observation, train_learned
from po_learning import train_po
from studies.settling import HOLD_SECONDS, held
from studies.cart_pole import Profile
from studies.humanoid import (
    BalanceFeedback,
    GPC_PROFILES,
    HOLDOUT,
    StandSearch,
    StandingObjective,
    evaluate,
)

TEACHERS = range(18100, 18124)
LENGTH = 400
SEARCH = Profile("Standing residuals", 32, 1, 0.30, True)


class RecoveryTask(StandingObjective):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback = BalanceFeedback(self)

    def coordinates(self, state):
        obs = super().observation(state)
        if obs[0] > 0.72 and obs[3] > 0.8:
            return self.feedback.command(state), 0.20
        return np.zeros(self.nu), 1.0

    def commands(self, state, residual):
        center, width = self.coordinates(state)
        return np.clip(center + width * residual, -1, 1)

    def observation(self, state):
        q, v = state[self.qslice], state[self.vslice]
        rotation = Rotation.from_quat(q[3:7], scalar_first=True)
        up = rotation.inv().apply([0, 0, 1.0])
        # Body-frame gravity and horizontal velocity remove arbitrary reset yaw.
        obs = super().observation(state)
        return np.r_[obs[0], up, q[7:], rotation.inv().apply(v[:3]), v[3:]]

    def step(self, state, residual, duration=None):
        return super().step(state, self.commands(state, residual), duration)

    def step_cost(self, state, residual, duration=None):
        duration = self.control_dt if duration is None else duration
        physical = self.commands(state, residual)
        return super().step(state, physical, duration), duration * super().cost(
            state, physical
        )

    def batch_scores(self, state, controls):
        if state.ndim == 1:
            return super().batch_scores(state, self.commands(state, controls))
        physical = np.stack(
            [self.commands(x, u) for x, u in zip(state, controls, strict=True)]
        )
        return super().batch_scores(state, physical)


def collect(job):
    out, seed = job
    path = out / f"teacher-{seed}.npz"
    if path.is_file():
        return
    plant = StandingObjective("humanoid", seed, rollout_threads=1)
    plant.decision_dt = plant.control_dt
    planner = StandSearch().make_planner("MPPI", seed, plant)
    model = RecoveryTask("humanoid", seed)
    state = plant.reset(seed)
    obs, targets = [], []
    for _ in range(LENGTH):
        absolute = planner.plan(state)
        center, width = model.coordinates(state)
        obs.append(observation(model, state))
        targets.append(np.clip((absolute - center) / width, -1, 1))
        state = plant.step(state, absolute[0])
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        obs=obs,
        targets=targets,
        physics_steps=planner.stats["physics_steps"] + 2 * LENGTH,
    )
    temp.replace(path)


def train_flow(directory):
    """Fit the frozen demonstration prior for the PO-MPC residual model."""
    observations, targets, physics_steps = [], [], 0
    for seed in TEACHERS:
        with np.load(directory / f"teacher-{seed}.npz") as data:
            observations.append(data["obs"])
            targets.append(data["targets"])
            physics_steps += int(data["physics_steps"])
    x = np.concatenate(observations)
    center, scale = x.mean(0), np.maximum(0.15, x.std(0))
    model = RecoveryTask("humanoid", 13007, rollout_threads=1)
    model.decision_dt = model.control_dt
    y = np.concatenate(targets).reshape(-1, model.nu * model.knots).T
    flow = gu.GenerativePredictiveControl(x.shape[1], model.nu, model.knots, 128, 13007)
    loss = flow.fitAdamW(
        ((x - center) / scale).T, np.zeros_like(y), y, 12000, 64, 0.001, 0.0
    )
    policy = TrainedGPC(
        model,
        flow,
        model.knots,
        32,
        1,
        center,
        scale,
        np.full(model.nu, 0.3),
        sampling_profile=SEARCH,
    )
    return (
        model,
        policy,
        dict(
            task="humanoid",
            family="gpc",
            losses=[loss],
            physics_steps=physics_steps,
            training_episode_seeds=list(TEACHERS),
            teacher_length=LENGTH,
            gradient_steps=12000,
        ),
    )


class CorrectionTask(RecoveryTask):
    def commands(self, state, residual):
        source = np.zeros((self.knots, self.nu))
        tape = self.flow.flow_from_source(self.flow.condition(self, state), source)
        center, width = self.coordinates(state)
        return np.clip(
            np.clip(center + width * tape[0], -1, 1) + 0.25 * width * residual, -1, 1
        )


def run_iterative_gpc(directory, cfg, workers, seeds):
    """Fit once in residual coordinates and evaluate both deployment modes."""
    seed = cfg["training_seed"]
    model = RecoveryTask("humanoid", seed, rollout_threads=workers)
    model.decision_dt = model.control_dt
    # Collect at the 50 Hz deployment rate for the whole benchmark episode.
    steps = round(cfg["seconds"] / model.control_dt)
    ticks = {}
    episodes = {}

    def record_tick(seed, state):
        torso = Task.observation(model, state)
        trace = ticks.setdefault(seed, [])
        trace.append(held("humanoid", torso[None, :]))
        if len(trace) == steps:
            if not np.isclose(state[0], cfg["seconds"]):
                raise ValueError("Humanoid training episode ended at the wrong time")
            width = round(HOLD_SECONDS / model.control_dt)
            # Runs of in-bounds post-action observations, measured in plant ticks.
            edges = np.flatnonzero(np.diff([False, *trace, False]))
            longest = int(np.max(edges[1::2] - edges[::2], initial=0))
            episodes[seed] = dict(
                ticks=len(trace),
                longest_hold_ticks=longest,
                final_hold=len(trace) >= width and all(trace[-width:]),
            )
            del ticks[seed]
            if cfg["gpc_envs"] and len(episodes) % cfg["gpc_envs"] == 0:
                print(f"Collected {len(episodes)} training episodes", flush=True)

    flow, stats = train_learned(
        model,
        "gpc",
        model.knots,
        32,
        seed,
        iterations=1,
        cycles=cfg["cycles"],
        steps=steps,
        gpc_envs=cfg["gpc_envs"],
        on_collection_tick=record_tick,
    )
    if (
        ticks
        or set(episodes) != set(stats["training_episode_seeds"])
        or any(n != 1 for n in stats["collection_hold_ticks"])
    ):
        raise ValueError("Incomplete feedback-rate humanoid training episodes")
    if set(seeds).intersection(stats["training_episode_seeds"]):
        raise ValueError("GPC training and evaluation share a reset seed")
    # Preserve the paired study's online local spread and independent flow proposals.
    flow = replace(flow, sampling_profile=SEARCH, proposal_warm_start=0.0)
    factory = ResidualActions(flow, model)
    # Online exploration is expressed in residual coordinates. Its physical
    # width varies with the stance feedback region.
    del stats["online_physical_exploration_stddev"]
    stats.update(
        task="humanoid",
        family="gpc",
        objective="StandingObjective",
        collection_episode_seconds=cfg["seconds"],
        collection_holds=episodes,
        online_normalized_exploration_stddev=np.full(model.nu, SEARCH.sigma).tolist(),
        proposal_warm_start_fraction=flow.proposal_warm_start,
        rollout_threads=workers,
        evaluation_methods=list(GPC_PROFILES),
    )
    for method, profile in GPC_PROFILES.items():
        for s in seeds:
            r = evaluate(directory, cfg, method, s, factory, profile=profile)
            print(method, s, r["held"], flush=True)
    save(
        directory / "studies/humanoid" / GPC_PROFILES["gpc"] / "training/gpc.json",
        stats,
    )


def run(directory, workers, seeds, *, gpc_only=False):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    cfg["rollout_threads"] = 1
    run_iterative_gpc(directory, cfg, workers, seeds)
    if gpc_only:
        return
    training = directory / "studies/humanoid/training"
    training.mkdir(parents=True, exist_ok=True)
    if set(seeds).intersection(TEACHERS):
        raise ValueError("Humanoid teaching and evaluation starts must differ")
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect, [(training, seed) for seed in TEACHERS]))
    _, flow, stats = train_flow(training)
    residual = CorrectionTask("humanoid", 13007, rollout_threads=1)
    residual.decision_dt = residual.control_dt
    residual.flow = flow
    po, record = train_po(residual, 3, 32, 13007, iterations=2, cycles=192, steps=48)
    if set(seeds).intersection(
        record["training_episode_seeds"] + record["diagnostic_seeds"]
    ):
        raise ValueError("PO-MPC training and evaluation share a reset seed")
    po = replace(po, samples=32, iterations=1, sampling_profile=SEARCH)
    record.update(
        task="humanoid",
        family="po_mpc",
        shared_flow_physics_steps=stats["physics_steps"],
    )
    record["physics_steps"] += stats["physics_steps"]
    save(training / "po_mpc.json", record)
    for seed in seeds:
        r = evaluate(directory, cfg, "po_mpc", seed, ResidualActions(po, residual))
        print("po_mpc", seed, r["held"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    settings = json.loads((args.directory / "run.json").read_text())["settings"]
    run(args.directory, args.workers, (*settings["seeds"], *HOLDOUT))
