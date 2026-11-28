"""Check the reference cart-pole objective and the stabilized sampling profile.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import episode
from studies.cart_pole import PROFILES
from studies.settling import endpoint
from tasks import Task


def test_cart_pole_objective_matches_hydrax():
    # Independently evaluate the published left-endpoint cost and terminal cost.
    task = Task("cart_pole")
    state = task.reset(23)
    tapes = np.random.default_rng(31).uniform(-1, 1, (4, 10, 1))

    def state_cost(d, angular_weight):
        theta = d.qpos[1] + np.pi
        angular = (np.cos(theta) - 1) ** 2 + np.sin(theta) ** 2
        return angular_weight * angular + d.qpos[0] ** 2 + 0.01 * (d.qvel @ d.qvel)

    expected = []
    for tape in tapes:
        data = mujoco.MjData(task.model)
        data.qpos[:] = state[task.qslice]
        data.qvel[:] = state[task.vslice]
        total = 0.0
        for action in tape:
            total += 0.1 * (state_cost(data, 1) + 0.01 * (action @ action))
            data.ctrl[:] = action
            mujoco.mj_step(task.model, data, nstep=10)
        expected.append(total + state_cost(data, 10))
    np.testing.assert_allclose(task.batch_scores(state, tapes), expected, rtol=1e-12)


def test_cart_pole_swings_up_and_holds():
    cfg = dict(seconds=10, decision_stride=1, samples=128, iterations=1)
    row = episode("cart_pole", "PredictiveSampling", 23, cfg, PROFILES["stabilized"])
    assert endpoint(row, 10)
    assert row["stats"]["rollouts"] == 128 * 500 + 8


def test_advance_across_nonuniform_knots():
    from planners import advance_tape

    widths = np.array([0.1, 0.2, 0.1])
    controls = np.array([[0.0], [1.0], [-1.0]])
    for elapsed, expected in [
        (0.02, [0.2, 0.8, -1]),
        (0.12, [1, -0.2, -1]),
        (0.5, [-1, -1, -1]),
    ]:
        np.testing.assert_allclose(
            advance_tape(widths, controls, elapsed)[:, 0], expected
        )


def test_all_simulator_planners_respect_online_budget():
    from planners import METHODS

    task = Task("cart_pole", 23)
    task.decision_dt = task.control_dt
    for method in METHODS:
        planner = PROFILES["stabilized"].make_planner(method, 23, task)
        x = task.reset(23)
        for decision in (1, 2):
            u = planner.plan(x)[0]
            assert (
                planner.stats["rollouts"] - planner.stats["calibration_rollouts"]
                == 128 * decision
            ), method
            assert (
                planner.stats["horizon_physics_steps"]
                == planner.stats["rollouts"] * 100
            ), method
            x = task.step(x, u, task.control_dt)


def test_fixed_temperature_mppi_holds_with_the_same_rollout_budget():
    from studies.mppi_temperature import Temperature

    cfg = dict(seconds=10, decision_stride=1, samples=128, iterations=1)
    row = episode("cart_pole", "MPPI", 23, cfg, Temperature(8192))
    stats = row["stats"]
    assert endpoint(row, 10)
    assert stats["rollouts"] == 128 * 500 + stats["calibration_rollouts"]
    assert stats["calibration_rollouts"] == 8
    np.testing.assert_allclose(np.sum(stats["initial_weights"]), 1)
    assert stats["effective_samples"][0] < 2
    assert np.median(stats["effective_samples"][-100:]) > 2


def test_temperature_reaches_each_mppi_variant():
    from dataclasses import replace

    from studies.mppi_variants import VARIANTS

    task = Task("cart_pole", 23)
    task.decision_dt = task.control_dt
    initial = task.reset(23)
    warm = PROFILES["stabilized"]
    cold = replace(warm, mppi_beta=8192)
    for method in VARIANTS:
        original = warm.make_planner(method, 23, task).plan(initial)
        transferred = cold.make_planner(method, 23, task).plan(initial)
        if method == "TsallisMPPI":
            np.testing.assert_array_equal(original, transferred)
            narrow = replace(cold, tsallis_cutoff=cold.tsallis_cutoff / cold.mppi_beta)
            assert not np.allclose(
                original, narrow.make_planner(method, 23, task).plan(initial)
            )
        else:
            assert not np.allclose(original, transferred), method
