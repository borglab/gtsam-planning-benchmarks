"""Paired warm-start sweep on the double cart-pole (Kurtz and Burdick, Figures 3b/4)."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import new_task, save
from learned import FLOW_STEPS, shifted, train_learned

TASK = "double_cart_pole"
SEEDS = (11, 23, 47, 71, 97)
ALPHAS = (0.0, 0.5, 1.0)
SECONDS = 10.0
SETTINGS = dict(
    training_seed=13007,
    cycles=8,
    train_steps=64,
    gpc_envs=12,
    samples=32,
    iterations=2,
    decision_stride=1,
)


def checksum(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def height(task, state):
    # In the source MJCF the cart is at z=2 and both links extend 1 m along -z.
    q1, q2 = state[task.qslice][1:]
    return float(2.0 - np.cos(q1) - np.cos(q1 + q2))


def episode(task, trained, x0, epsilon, seed, alpha, ticks, stride):
    dt = task.control_dt
    x = x0.copy()
    previous = np.zeros((task.knots, task.nu))
    actions, costs, heights = [], [], [height(task, x)]
    for k in range(ticks):
        if k % stride == 0:
            if k:
                previous = shifted(task, previous, task.decision_dt)
            source = alpha * previous + (1.0 - alpha) * epsilon[k // stride]
            previous = trained.flow_from_source(trained.condition(task, x), source)
            u = previous[0]
        x = task.step(x, u, dt)
        actions.append(float(u[0]))
        costs.append(float(task.cost(x, u)))
        heights.append(height(task, x))
    if not np.isfinite(actions + costs + heights).all():
        raise ValueError(
            f"Nonfinite warm-start trial with seed {seed} and alpha {alpha}"
        )
    differences = np.diff(actions)
    rates = differences / dt
    metrics = dict(
        seed=seed,
        alpha=alpha,
        mean_cost=float(np.mean(costs)),
        integrated_running_cost=float(np.sum(costs) * dt),
        terminal_cost=float(task.terminal_cost(x)),
        total_action_variation=float(np.abs(differences).sum()),
        mean_abs_action_rate=float(np.abs(rates).mean()) if rates.size else None,
        rms_action_rate=float(np.sqrt(np.mean(rates**2))) if rates.size else None,
        final_tip_height_m=heights[-1],
    )
    return metrics, dict(alpha=alpha, action=actions, tip_height_m=heights, cost=costs)


def evaluate_frozen(trained, training_record, cfg, seeds):
    """Evaluate a single fitted direct policy across paired warm-start conditions."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("Warm-start evaluation requires at least one seed")
    dt = trained.task.control_dt
    seconds = float(cfg.get("seconds", SECONDS))
    if seconds <= 0:
        raise ValueError("Warm-start duration must be positive")
    n_ticks = max(1, round(seconds / dt))
    representative = dict(
        seed=seeds[0],
        action_time_s=(dt * np.arange(n_ticks)).tolist(),
        state_time_s=(dt * np.arange(1 + n_ticks)).tolist(),
        curves=[],
    )
    rows, paired_draws = [], []
    for seed in seeds:
        task, stride = new_task(TASK, seed, cfg)
        x0 = task.reset(seed)
        epsilon = np.random.default_rng(seed).standard_normal(
            ((n_ticks + stride - 1) // stride, task.knots, task.nu)
        )
        paired_draws.append(
            dict(
                seed=seed, initial_state_hash=checksum(x0), noise_hash=checksum(epsilon)
            )
        )
        for alpha in ALPHAS:
            metrics, curves = episode(
                task, trained, x0, epsilon, seed, alpha, n_ticks, stride
            )
            rows.append(metrics)
            if seed == representative["seed"]:
                representative["curves"].append(curves)
    summary = []
    for alpha in ALPHAS:
        group = [row for row in rows if row["alpha"] == alpha]

        def avg(key):
            values = [row[key] for row in group if row[key] is not None]
            return float(np.mean(values)) if values else None

        summary.append(
            dict(
                alpha=alpha,
                mean_cost=avg("mean_cost"),
                std_cost=(
                    float(np.std([r["mean_cost"] for r in group], ddof=1))
                    if len(group) > 1
                    else None
                ),
                mean_total_action_variation=avg("total_action_variation"),
                mean_abs_action_rate=avg("mean_abs_action_rate"),
                mean_rms_action_rate=avg("rms_action_rate"),
            )
        )
    return dict(
        task=TASK,
        settings=dict(
            cfg,
            alphas=ALPHAS,
            seeds=seeds,
            seconds=seconds,
            dt=dt,
            ticks=n_ticks,
            flow_steps=FLOW_STEPS,
        ),
        reference="https://arxiv.org/abs/2502.13406",
        training=training_record,
        definitions=dict(
            mean_cost=f"Average post-step running cost across {n_ticks} control ticks, then across {len(seeds)} seeds.",
            std_cost="Sample standard deviation of episode mean costs across seeds (ddof=1).",
            total_action_variation="Sum of absolute consecutive normalized action differences.",
            mean_abs_action_rate="Mean absolute consecutive action difference divided by the sample interval.",
            rms_action_rate="Root mean square of the consecutive normalized action differences per second.",
            representative_seed=f"First prespecified held-out seed, {seeds[0]}. Action times mark the start of their intervals. Cost is measured at the interval end.",
        ),
        paired_draws=paired_draws,
        episodes=rows,
        summary=summary,
        representative=representative,
    )


def run():
    train_task, _ = new_task(TASK, SETTINGS["training_seed"], SETTINGS)
    trained, training = train_learned(
        train_task,
        "gpc",
        train_task.knots,
        SETTINGS["samples"],
        SETTINGS["training_seed"],
        iterations=SETTINGS["iterations"],
        cycles=SETTINGS["cycles"],
        steps=SETTINGS["train_steps"],
        gpc_envs=SETTINGS["gpc_envs"],
    )
    return evaluate_frozen(trained, training, SETTINGS, SEEDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/studies/warm_start.json"
    )
    args = parser.parse_args()
    result = run()
    save(args.out, result)
    for row in result["summary"]:
        sd, rate = row["std_cost"], row["mean_abs_action_rate"]
        sd_text = "unavailable" if sd is None else f"{sd:.6f}"
        rate_text = "unavailable" if rate is None else f"{rate:.6f}"
        print(
            f"alpha={row['alpha']:.1f} cost={row['mean_cost']:.6f} std={sd_text} mean |du/dt|={rate_text}"
        )
