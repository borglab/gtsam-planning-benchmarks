"""Validate the frozen PO-MPC configuration on independent seeds and model transitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import TASK_NAMES, episode, new_task, save
from po_learning import train_po


def validate(job):
    task_id, config, seeds = job
    task, _ = new_task(task_id, config["training_seed"], config)
    fitted, training = train_po(
        task,
        task.knots,
        config["samples"],
        config["training_seed"],
        iterations=config["iterations"],
        cycles=config["cycles"],
        steps=config["train_steps"],
    )
    rows = []
    for seed in seeds:
        result = episode(task_id, "po_mpc", seed, config, fitted)
        neutral = episode(task_id, "neutral", seed, config)
        assert result["initial_hash"] == neutral["initial_hash"]
        rows.append(
            dict(
                seed=seed,
                po_mean_cost=result["mean_cost"],
                neutral_mean_cost=neutral["mean_cost"],
                initial_hash=result["initial_hash"],
                stats=result["stats"],
            )
        )
    print(
        task_id,
        "fit seconds",
        round(training["wall_seconds"], 1),
        "median PO",
        round(np.median([r["po_mean_cost"] for r in rows]), 4),
        "median neutral",
        round(np.median([r["neutral_mean_cost"] for r in rows]), 4),
        flush=True,
    )
    return dict(task=task_id, training=training, episodes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks", nargs="+", choices=TASK_NAMES, default=list(TASK_NAMES)
    )
    parser.add_argument("--cycles", type=int, default=256)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/studies/po_validation.json"
    )
    args = parser.parse_args()
    cfg = dict(
        decision_stride=1,
        samples=32,
        iterations=2,
        cycles=args.cycles,
        train_steps=args.steps,
        seconds=10.0,
        training_seed=13007,
    )
    seeds = [701, 709, 719]
    jobs = [(t, cfg, seeds) for t in args.tasks]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(validate, jobs))
    save(args.out, dict(settings=cfg, validation_seeds=seeds, tasks=rows))
