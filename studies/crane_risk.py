"""CPU replication of the crane risk experiment, Kurtz & Burdick section VI-C."""

from __future__ import annotations
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gtsam
import gtsam_unstable as gu
import mujoco
import numpy as np
from tasks import Task

AUTHORS_STUDY = (
    "https://github.com/vincekurtz/gpc/tree/95d22017518b9f6a957e1c190b3986567b5577fc"
)
DOMAINS_SOURCE = "https://github.com/vincekurtz/hydrax/blob/137590d69da97a0b7debc4fc32f4727a4dc2bcdf/hydrax/tasks/crane.py"
MODES = ("nominal", "mean", "cvar")
EXACT_MODEL = dict(damping=1.0, mass_inertia=1.0, gain_offset=0.0)
MISMATCHED = dict(damping=0.01, mass_inertia=1.5, gain_offset=0.0)


def parameters(seed):
    rng = np.random.default_rng(seed)
    return [
        dict(
            damping=float(rng.uniform(0.05, 20.0)),
            mass_inertia=float(rng.uniform(0.5, 2.0)),
            gain_offset=float(rng.uniform(-5.0, 5.0)),
        )
        for _ in range(8)
    ]


def crane(params):
    task = Task("crane")
    # Isolate edits to this domain's MjModel from the nominal task and other domains.
    model = copy.copy(task.model)
    task.model = model
    task._models = {task.dt: model}
    model.dof_damping[:] *= params["damping"]
    body = model.body("payload").id
    model.body_mass[body] *= params["mass_inertia"]
    model.body_inertia[body] *= params["mass_inertia"]
    model.actuator_gainprm[:, 0] += params["gain_offset"]
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    return task


def target_sequence(seed, count):
    # Same legacy NumPy RNG as the paper's experiment branch.
    rng = np.random.RandomState(seed)
    return np.vstack(
        [
            [0.0, 1.5, 0.8],
            rng.uniform([-1.5, 1.0, 0.0], [1.5, 2.0, 1.5], size=(count - 1, 3)),
        ]
    )


def train(mode, cfg):
    task = crane(EXACT_MODEL)
    domains = (
        [crane(p) for p in parameters(cfg["domain_seed"])]
        if mode != "nominal"
        else [task]
    )
    seed = cfg["training_seed"]
    rng = np.random.default_rng(seed)
    jitter = np.random.default_rng(seed + 1)
    model = gu.GenerativePredictiveControl(23, 3, 2, cfg["hidden_units"], seed)
    n = cfg["envs"] * cfg["collection_steps"]
    stats_obs = np.array(
        [task.observation(task.reset(seed + 5000 + j)) for j in range(512)]
    )
    # Fixed initial-state moments plus unit scale floor; fitted without evaluation data.
    center, scale = stats_obs.mean(0), np.maximum(stats_obs.std(0), 1.0)

    def observe(t, x):
        return np.clip((t.observation(x) - center) / scale, -8.0, 8.0)

    half = (task.hi - task.lo) / 2
    midpoint = (task.hi + task.lo) / 2
    normalize = lambda u: (u - midpoint) / half
    losses = []
    started = time.perf_counter()
    rule = gtsam.PredictiveSampling()
    for cycle in range(cfg["cycles"]):
        obs = np.empty((23, n))
        prev = np.empty((6, n))
        targets = np.empty((6, n))
        i = 0
        for e in range(cfg["envs"]):
            state = task.reset(seed + 10000 + cycle * cfg["envs"] + e)
            mean = np.clip(normalize(np.zeros((2, 3))), -1.0, 1.0)
            for _ in range(cfg["collection_steps"]):
                y = observe(task, state)
                gaussian = np.clip(
                    mean + rng.normal(0, 0.05, (4, 2, 3)) / half, -1.0, 1.0
                )
                gaussian[0] = mean
                flow_raw = model.candidates(y, mean.T, 0, 2, 0.0, 0.0, 10)
                flow = np.clip(flow_raw.T.reshape(2, 2, 3), -1.0, 1.0)
                U = np.concatenate([gaussian, flow])
                domain_costs = []
                for domain in domains:
                    measure = state
                    if mode != "nominal":
                        measure = state.copy()
                        measure[task.qslice] += jitter.normal(0, 0.01, task.model.nq)
                        measure[task.vslice] += jitter.normal(0, 0.01, task.model.nv)
                    domain_costs.append(domain.batch_scores(measure, U))
                total = np.stack(domain_costs, axis=1)
                scores = gu.GenerativePredictiveControl.riskCosts(
                    total, 0.25 if mode == "cvar" else 1.0
                )
                weights = rule.weights(scores)
                best = U[np.argmax(weights)]
                obs[:, i], prev[:, i], targets[:, i] = y, mean.ravel(), best.ravel()
                # Released strategy="policy" collects on the first independent flow draw.
                state = task.step(state, flow[0, 0], task.dt)
                mean = best
                i += 1
        loss = model.fit(
            obs,
            prev,
            targets,
            cfg["gradient_steps"],
            cfg["batch_size"],
            cfg["learning_rate"],
            2.0,
        )
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite GPC training loss")
        losses.append(float(loss))
    stats = dict(
        policy=mode,
        samples=n * cfg["cycles"],
        losses=losses,
        training_seconds=time.perf_counter() - started,
        domain_rollouts=n * cfg["cycles"] * 6 * len(domains),
    )
    return model, observe, stats


def test(model, observe, mode, plant, seed, cfg):
    task = crane(EXACT_MODEL if plant == "nominal" else MISMATCHED)
    data = mujoco.MjData(task.model)
    mujoco.mj_forward(task.model, data)
    x = task._snapshot(data)
    prior = np.zeros((3, 2))
    records = []
    for i, goal in enumerate(target_sequence(seed, cfg["target_count"])):
        x[task.nphysics : task.nphysics + 3] = goal
        radius = np.linalg.norm(task.observation(x)[:3])
        closest = radius
        for tick in range(1, 1 + round(cfg["timeout"] / task.dt)):
            prior = np.clip(model.generate(observe(task, x), prior, 1.0, 10), -1.0, 1.0)
            x = task.step(x, prior[:, 0], task.dt)
            radius = float(np.linalg.norm(task.observation(x)[:3]))
            closest = min(closest, radius)
            if radius < cfg["tolerance"]:
                break
        hit = radius < cfg["tolerance"]
        elapsed = tick * task.dt
        records.append(
            dict(
                index=i,
                target=goal.tolist(),
                hit=bool(hit),
                censored=not bool(hit),
                observed_seconds=elapsed,
                time_to_hit_seconds=elapsed if hit else None,
                final_distance_m=radius,
                closest_distance_m=float(closest),
            )
        )
    hits = sum(r["hit"] for r in records)
    elapsed = sum(r["observed_seconds"] for r in records)
    return dict(
        policy=mode,
        plant=plant,
        target_seed=seed,
        target_results=records,
        hits=hits,
        censored=len(records) - hits,
        observed_seconds=elapsed,
        completion_seconds=elapsed if hits == len(records) else None,
    )


def run_one(args):
    mode, cfg = args
    model, observe, training = train(mode, cfg)
    trials = [
        test(model, observe, mode, plant, seed, cfg)
        for plant in ("nominal", "mismatched")
        for seed in cfg["target_seeds"]
    ]
    print(mode, [(t["plant"], t["hits"], t["censored"]) for t in trials], flush=True)
    return training, trials


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--envs", type=int, default=6)
    p.add_argument("--collection-steps", type=int, default=60)
    p.add_argument("--gradient-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--hidden-units", type=int, default=48)
    p.add_argument("--learning-rate", type=float, default=0.012)
    p.add_argument("--training-seed", type=int, default=31009)
    p.add_argument("--domain-seed", type=int, default=71023)
    p.add_argument("--target-seeds", type=int, nargs="+", default=[0, 47])
    p.add_argument("--target-count", type=int, default=6)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--tolerance", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, default=ROOT / "results/studies/crane.json")
    args = p.parse_args()
    out = args.output
    cfg = vars(args).copy()
    del cfg["output"]
    if (
        min(
            cfg["cycles"],
            cfg["envs"],
            cfg["collection_steps"],
            cfg["target_count"],
            cfg["workers"],
        )
        < 1
    ):
        p.error("positive budgets required")
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_one, [(mode, cfg) for mode in MODES]))
    trials = [t for _, items in results for t in items]
    summary = []
    for mode in MODES:
        for plant in ("nominal", "mismatched"):
            selected = [
                r for r in trials if r["policy"] == mode and r["plant"] == plant
            ]
            hits = sum(r["hits"] for r in selected)
            total = len(selected) * cfg["target_count"]
            summary.append(
                dict(
                    policy=mode,
                    plant=plant,
                    targets=total,
                    hits=hits,
                    censored=total - hits,
                    observed_seconds=sum(r["observed_seconds"] for r in selected),
                    complete_sequences=sum(
                        r["completion_seconds"] is not None for r in selected
                    ),
                )
            )
    result = dict(
        schema=1,
        study="Crane domain randomization",
        sources=[AUTHORS_STUDY, DOMAINS_SOURCE],
        settings=dict(
            **cfg,
            domains_per_randomized_policy=8,
            cvar_tail_fraction=0.25,
            control_hz=100,
            flow_steps=10,
            warm_start=1.0,
            gaussian_candidates=4,
            flow_candidates=2,
            physical_gaussian_sigma=0.05,
            nominal_parameters=EXACT_MODEL,
            mismatched_parameters=MISMATCHED,
            native_mujoco=mujoco.__version__,
        ),
        domains=parameters(cfg["domain_seed"]),
        training=[s for s, _ in results],
        trials=trials,
        summary=summary,
        deviations=[
            "CPU budgets reduce training to a small tanh MLP with native GTSAM minibatch SGD; the authors trained a CNN with AdamW across 512 environments. Policies are trained from scratch.",
            "All policies share collection seeds, model initialization, held-out initial crane configuration and target sequences. Model-error parameters and eight-domain ranges come directly from upstream code. NumPy sampling replaces JAX and the learner uses fixed reset-state observation standardization.",
            "Eq. (32) is applied to each domain's full trajectory cost. The public Hydrax implementation also offers per-knot risk aggregation, which can rank trajectories differently.",
            "Targets stop exactly at 10 s or on reaching <0.15 m. Distances use the post-step forward state. The historical script's strict >10 comparison and >50 counter permit one extra tick/target.",
            "No standardized paper weights are loaded. These results describe the reduced CPU policies and do not reproduce Table I numerically.",
        ],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, out)


if __name__ == "__main__":
    main()
