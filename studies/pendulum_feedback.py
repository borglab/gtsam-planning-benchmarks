"""Compare local input sensitivity and factor-graph iLQR feedback on paired pendulum runs.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
import json
import sys
from pathlib import Path

import gtsam
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import episode, save
from planners import Planner


class PendulumILQR(Planner):
    """Fit time-indexed iLQR gains along the warm-start rollout."""

    def _tracking(self, x, action):
        task = self.task
        duration = self.durations[0]
        if task.task_id != "pendulum" or not np.allclose(self.durations, duration):
            raise ValueError("Expected equal-duration pendulum knots")
        graph = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()
        state_noise = gtsam.noiseModel.Unit.Create(2)
        control_noise = gtsam.noiseModel.Isotropic.Precision(1, 0.05)

        def transition(state, u):
            full = x.copy()
            full[task.qslice], full[task.vslice] = state[:1], state[1:]
            future = task.step(full, u, duration)
            self.stats["feedback_physics_steps"] += int(self.ticks[0])
            self.stats["physics_steps"] += int(self.ticks[0])
            return np.r_[future[task.qslice], future[task.vslice]]

        reference = np.r_[x[task.qslice], x[task.vslice]]
        for k, u in enumerate(self.warm):
            initial.insert(self.X[k], reference)
            initial.insert(self.U[k], u)
            graph.addPriorVector(self.X[k], reference, state_noise)
            graph.addPriorVector(self.U[k], u, control_noise)
            reference = transition(reference, u)
        initial.insert(self.X[-1], reference)
        graph.addPriorVector(self.X[-1], reference, state_noise)
        tracker = gtsam.ILQRTrackingVector(self.X, self.U)
        tracker.optimize(graph, initial, transition, 1)
        gains = [tracker.gain(k) for k in range(self.h)]

        def feedback(k, actual, nominal, u):
            error = task.diff_state(actual[:-2], nominal[:-2])
            return np.clip(u + gains[k] @ error, -1, 1) - u

        return feedback


class FeedbackStudy:
    def __init__(self, settings):
        self.settings = settings

    def make_planner(self, method, seed, task):
        return PendulumILQR(
            method,
            task,
            task.knots,
            self.settings["samples"],
            seed,
            self.settings["iterations"],
        )


def run(directory):
    settings = json.loads((directory / "run.json").read_text())["settings"]
    study = FeedbackStudy(settings)
    rows = []
    for method in ("TubeMPPI", "RobustMPPI"):
        for seed in settings["seeds"]:
            measured = episode("pendulum", method, seed, settings, trained=study)
            path = directory / "studies" / "pendulum_feedback" / "pendulum" / f"{method}-{seed}.json"
            save(path, measured)
            baseline = json.loads(
                (
                    directory / "episodes" / "pendulum" / f"{method}-{seed}.json"
                ).read_text()
            )
            if measured["initial_hash"] != baseline["initial_hash"]:
                raise ValueError("Initial states differ")
            for label, result in (("input sensitivity", baseline), ("iLQR", measured)):
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        feedback=label,
                        mean_cost=result["mean_cost"],
                        median_decision_ms=float(np.median(result["decision_ms"])),
                        feedback_physics_steps=result["stats"][
                            "feedback_physics_steps"
                        ],
                    )
                )
    save(directory / "studies" / "pendulum_feedback.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
