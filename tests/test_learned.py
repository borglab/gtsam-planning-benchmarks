"""Regression tests with the benchmark's actual CPU MuJoCo and GTSAM backends."""

import numpy as np
import pytest
import gtsam_unstable as gu

from learned import FLOW_STEPS, observation, train_learned
from tasks import Task


def pendulum():
    task = Task("pendulum", 13007)
    task.decision_dt = task.control_dt
    return task


def train(task, method):
    return train_learned(
        task, method, task.knots, 8, 13007, iterations=2, cycles=2, steps=3
    )


def test_gpc_updates_flow_and_each_seed_has_an_independent_evaluation_stream():
    task = pendulum()
    fitted, training = train(task, "gpc")
    x = task.reset(11)
    y, zero = observation(task, x), np.zeros((task.nu, task.knots))
    untouched = gu.GenerativePredictiveControl(len(y), task.nu, task.knots, 32, 13007)
    assert not np.allclose(
        fitted.model.generate(y, zero, 1.0, FLOW_STEPS),
        untouched.generate(y, zero, 1.0, FLOW_STEPS),
    )
    assert training["env_steps"] == 6
    assert training["simulator_rollouts"] == 6 * (8 + 2)
    for method in ("gpc", "gpc_plus"):
        a, b, c = [fitted.make_planner(method, seed) for seed in (11, 11, 23)]
        for _ in range(2):
            action = a.plan(x)
            assert np.all(np.abs(action) <= 1.0)
            np.testing.assert_array_equal(action, b.plan(x))
            other_seed = c.plan(x)
            if method == "gpc":
                np.testing.assert_array_equal(action, other_seed)
        stats = a.stats
        if method == "gpc":
            assert stats["physics_steps"] == stats["simulator_rollouts"] == 0
            assert stats["flow_trajectories"] == 2
        else:
            assert stats["calibration_rollouts"] == 0
            assert stats["simulator_rollouts"] == stats["rollouts"] == 2 * 8
            assert stats["physics_steps"] == (2 * 8) * round(task.horizon / task.dt)
            assert stats["flow_trajectories"] == 8  # Two of four candidates per refinement.


def test_sensor_readout_is_charged_separately_from_integrated_horizon():
    from learned import score_raw, work

    task = Task("walker", 13007)
    state = task.reset(11)
    assert task.sensors
    packed = np.zeros((task.nu, 2 * task.knots))
    stats = work()
    assert len(score_raw(task, state, packed, task.knots, stats)) == 2
    assert stats["horizon_physics_steps"] == 2 * round(task.horizon / task.dt)
    assert stats["sensor_readout_steps"] == 2
    assert stats["collection_physics_steps"] == 0
    assert stats["physics_steps"] == stats["horizon_physics_steps"] + 2
