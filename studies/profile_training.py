"""Time native flow fitting or MuJoCo candidate scoring with repeatable inputs."""

import argparse
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def flow_timings():
    import gtsam_unstable as gu

    records = []
    for obs, actuators, knots, hidden, batch in (
        (3, 1, 5, 48, 64),
        (8, 1, 10, 64, 128),
        (56, 23, 3, 96, 128),
    ):
        rng = np.random.default_rng(701)
        x = rng.normal(size=(obs, 400))
        previous = rng.normal(size=(actuators * knots, 400))
        target = np.tanh(rng.normal(size=previous.shape))
        times = []
        for _ in range(3):
            model = gu.GenerativePredictiveControl(obs, actuators, knots, hidden, 137)
            start = perf_counter()
            loss = model.fit(x, previous, target, 120, batch, 0.001, 2.0)
            times.append(perf_counter() - start)
        sample = model.generate(x[:, 0], np.zeros((actuators, knots)), 1.0, 10)
        records.append(
            dict(
                dimensions=[obs, actuators, knots, hidden, batch],
                seconds=median(times),
                loss=loss,
                sample=sample.tolist(),
            )
        )
    return records


def rollout_timings(threads):
    from learned import GPC_TASK
    from tasks import Task

    records = []
    for name, (_, gaussian, policy) in GPC_TASK.items():
        task = Task(name, rollout_threads=threads)
        states = np.stack([task.reset(seed) for seed in range(121, 133)])
        controls = np.random.default_rng(123).uniform(
            -1.0, 1.0, (len(states), gaussian + policy, task.knots, task.nu)
        )

        def batched():
            return task.batch_scores(states, controls)

        def separate():
            return np.stack([task.batch_scores(x, u) for x, u in zip(states, controls)])

        np.testing.assert_allclose(batched(), separate(), atol=1e-11, rtol=1e-11)
        times = {batched: [], separate: []}
        for repeat in range(8):
            for score in (
                (batched, separate) if repeat % 2 == 0 else (separate, batched)
            ):
                start = perf_counter()
                score()
                times[score].append(perf_counter() - start)
        records.append(
            dict(
                task=name,
                threads=threads,
                environments=len(states),
                candidates=gaussian + policy,
                batched_seconds=median(times[batched]),
                separate_seconds=median(times[separate]),
            )
        )
    return records


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", choices=("flow", "rollout"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    records = flow_timings() if args.kernel == "flow" else rollout_timings(args.threads)
    print(json.dumps(records, indent=2, allow_nan=False))
