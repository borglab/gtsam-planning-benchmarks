"""Distill walker recovery trajectories into a native GPC flow and fit residual PO-MPC.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys

import gtsam_unstable as gu
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, save
from learned import FLOW_STEPS, work
from po_learning import train_po
from studies.settling import endpoint
from studies.walker import HOLDOUT, SEARCH, KnotObjective, WalkingControllers, evaluate
from studies.walker_teacher import (
    DEMONSTRATIONS,
    DISTILLATION,
    VALIDATION,
    WalkerTeacher,
    collect_distillation,
    fit_teacher,
)

STEPS = 300


def collect(job):
    out, seed = job
    path = out / f"demo-{seed}.npz"
    if path.exists():
        return
    task = KnotObjective("walker", seed, rollout_threads=1)
    task.decision_dt = task.control_dt
    expert = WalkingControllers().make_planner("MPPI", seed, task)
    state = task.reset(seed)
    inputs, plans = [], []
    for _ in range(STEPS):
        controls = expert.plan(state)
        inputs.append(task.observation(state))
        plans.append(controls)
        state = task.step(state, controls[0], task.control_dt)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, inputs=inputs, plans=plans)
    temp.replace(path)


def load_teacher(out, records):
    # Keep fitted tensors and the costs of producing them in one ignored checkpoint.
    cache = out / "walker-td3.npz"
    torch.set_num_threads(1)
    if cache.is_file():
        with np.load(cache) as data:
            teacher = WalkerTeacher(data["center"], data["scale"])
            teacher.actor.load_state_dict(
                {k: torch.from_numpy(data[k]) for k in teacher.actor.state_dict()}
            )
            return teacher, json.loads(str(data["metadata"]))
    teacher, stats = fit_teacher(records)
    weights = {k: v.numpy() for k, v in teacher.actor.state_dict().items()}
    temp = cache.with_suffix(".tmp.npz")
    np.savez(
        temp,
        center=teacher.center,
        scale=teacher.scale,
        metadata=json.dumps(stats),
        **weights,
    )
    temp.replace(cache)
    return teacher, stats


class WalkerFlow:
    """Predict four future controls using the native conditional flow."""

    def __init__(self, teacher, states, targets, *, encoded=True):
        self.teacher, self.encoded = teacher, encoded
        # Preserve the training batch layout of simultaneous walker trajectories.
        inputs = np.concatenate(
            [
                teacher.condition(batch, encoded)
                for batch in states.reshape(-1, len(DISTILLATION), 18)
            ]
        )
        self.model = gu.GenerativePredictiveControl(inputs.shape[1], 6, 4, 128, 13007)
        self.loss = self.model.fitAdamW(
            inputs.T, np.zeros_like(targets), targets, 18000, 64, 0.001, 0.0
        )

    def plan(self, obs):
        condition = self.teacher.condition(obs, self.encoded)
        return self.model.generate(condition, np.zeros((6, 4)), 1.0, FLOW_STEPS).T.clip(
            -1, 1
        )


class ResidualWalker(KnotObjective):
    """Use the same observation and residual action in training and on the plant."""

    residual_limit = 0.08

    def nominal(self, state, method="gpc"):
        obs = self.observation(state)
        if method == "td3_teacher":
            # Match the double-precision control interface used by the flow and replay.
            return np.tile(self.flow.teacher.action(obs).astype(float), (self.knots, 1))
        return self.flow.plan(obs)

    def action(self, state, residual):
        return np.clip(self.nominal(state) + self.residual_limit * residual, -1, 1)

    def step_cost(self, state, residual, duration):
        return super().step_cost(state, self.action(state, residual)[0], duration)


class Controller:
    def __init__(self, task, method, search=None):
        self.task, self.method, self.search = task, method, search
        self.stats = search.stats if search else work()

    def plan(self, state):
        if self.search:
            controls = self.task.action(state, self.search.plan(state))
        else:
            controls = self.task.nominal(state, self.method)
            self.stats["decisions"] += 1
        if self.method != "td3_teacher":
            self.stats["flow_trajectories"] += 1
            self.stats["flow_steps"] += FLOW_STEPS
        return controls


class Policies:
    def __init__(self, model, po=None):
        self.model, self.po = model, po

    def make_planner(self, method, seed, task):
        search = None
        if method == "po_mpc":
            search = self.po.make_planner(method, seed, self.model)
            search.use_mean = True
        return Controller(self.model, method, search)


def ablation(directory, cfg, model, seeds, method):
    holds = {}
    for seed in seeds:
        path = directory / "studies/walker/ablations/walker" / f"{method}-{seed}.json"
        row = episode("walker", method, seed, cfg, Policies(model))
        save(path, row)
        if row["stats"]["decisions"] != 1000 or row["stats"]["rollouts"]:
            raise ValueError(f"Unexpected ablation work in {path}")
        holds[seed] = endpoint(row, 20)
    return holds


def run(directory, workers):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    seeds = (*cfg["seeds"], *HOLDOUT)
    if set(seeds).intersection((*DEMONSTRATIONS, *VALIDATION, *DISTILLATION)):
        raise ValueError(
            "Walker demonstration, validation and distillation starts must exclude evaluation"
        )
    out = directory / "studies/walker/training"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect, [(out, s) for s in DEMONSTRATIONS]))
    records = []
    for seed in DEMONSTRATIONS:
        with np.load(out / f"demo-{seed}.npz") as data:
            records.append((data["inputs"], data["plans"]))
    teacher, fit = load_teacher(out, records)
    reset_seeds = fit.pop("teacher_reset_seeds")
    if set(seeds).intersection(reset_seeds):
        raise ValueError("Teacher training and evaluation share a reset seed")
    fit["teacher_distinct_training_resets"] = len(reset_seeds)
    fit["torch_version"] = str(torch.__version__)
    states, targets = collect_distillation(teacher)
    model = ResidualWalker("walker", 13007, rollout_threads=2)
    model.decision_dt = model.control_dt
    model.flow = WalkerFlow(teacher, states, targets)
    for seed in seeds:
        evaluate(directory, cfg, "gpc", seed, Policies(model), refresh=True)
    # Each teacher decision scores 60 integration steps and one sensor readout
    # per search trajectory. Each start also has eight calibration paths.
    demo_steps = len(records) * ((128 * STEPS + 8) * 61 + STEPS * 2)
    distill_steps = len(DISTILLATION) * 350 * 2
    shared_steps = (
        demo_steps
        + fit["teacher_training_physics_steps"]
        + fit["teacher_validation_physics_steps"]
        + distill_steps
    )
    save(
        out / "gpc.json",
        dict(
            task="walker",
            family="gpc",
            walker_profile="td3_encoder",
            losses=[model.flow.loss],
            physics_steps=shared_steps,
            demonstration_physics_steps=demo_steps,
            distillation_physics_steps=distill_steps,
            **fit,
            training_episode_seeds=list(DEMONSTRATIONS),
            distillation_seeds=list(DISTILLATION),
            teacher_steps_per_episode=STEPS,
            gradient_steps=18000,
            flow_seed=13007,
            distillation_noise_seed=57801,
        ),
    )
    # Compare the teacher and a flow trained on the exact same states and targets
    # with the raw 18 observations. The ranked direct policy emits only flow actions.
    holds = {"td3_teacher": ablation(directory, cfg, model, seeds, "td3_teacher")}
    raw = ResidualWalker("walker", 13007)
    raw.flow = WalkerFlow(teacher, states, targets, encoded=False)
    holds["raw_flow"] = ablation(directory, cfg, raw, seeds, "raw_flow")
    save(out / "ablation-holds.json", holds)
    trained, stats = train_po(model, 4, 32, 13007, iterations=2, cycles=192, steps=48)
    if set(seeds).intersection(
        stats["training_episode_seeds"] + stats["diagnostic_seeds"]
    ):
        raise ValueError("PO-MPC training and evaluation share a reset seed")
    profile = replace(SEARCH, sigma=0.32)
    trained = replace(trained, samples=128, iterations=1, sampling_profile=profile)
    for seed in seeds:
        evaluate(directory, cfg, "po_mpc", seed, Policies(model, trained), refresh=True)
    stats.update(
        task="walker",
        family="po_mpc",
        online_residual_sigma=profile.sigma,
        online_residual_limit=model.residual_limit,
        shared_teacher_and_flow_physics_steps=shared_steps,
        demonstration_physics_steps=demo_steps,
        walker_profile="td3_encoder",
    )
    stats["physics_steps"] += shared_steps
    save(out / "po_mpc.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.workers)
