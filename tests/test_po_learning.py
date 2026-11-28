"""End-to-end regression checks for the native PO-MPC training/evaluation split."""

import numpy as np
import pytest
from tasks import Task
from learned import work
from po_learning import DISCOUNT, plant_transition, train_po


def test_learning_forks_evaluate_without_training_or_simulating(monkeypatch):
    task = Task("pendulum", 13007)
    task.decision_dt = task.control_dt
    trained, stats = train_po(
        task, task.knots, 8, 13007, iterations=2, cycles=4, steps=20
    )
    assert stats["env_steps"] == stats["replay_size"] == 80
    assert stats["reanalysis_batches"] > 0
    assert stats["native_gradient_updates"] == 80
    assert stats["diagnostic_transitions"] > 0
    assert not set(stats["training_episode_seeds"]).intersection(
        stats["diagnostic_seeds"]
    )
    x = task.reset(701)
    a, b, c = [trained.make_planner("po_mpc", s) for s in (701, 701, 719)]
    assert a.model.replaySize() == b.model.replaySize() == 0

    def prohibit(*args):
        raise AssertionError("Frozen PO-MPC evaluation unexpectedly tried to simulate")

    monkeypatch.setattr(task, "batch_scores", prohibit)
    monkeypatch.setattr(task, "step", prohibit)
    for _ in range(3):
        u = a.plan(x)
        assert np.all(np.abs(u) <= 1.0)
        np.testing.assert_array_equal(u, b.plan(x))
        assert not np.array_equal(u, c.plan(x))
    assert trained.model.replaySize() == 80
    assert a.stats["physics_steps"] == a.stats["simulator_rollouts"] == 0
    assert a.stats["model_rollouts"] == 24
    assert a.stats["model_steps"] == 24 * trained.horizon


def test_collection_rolls_out_one_knot_using_actual_plant_ticks():
    task = Task("pendulum", 13007)
    x = task.reset(719)
    a = np.array([0.49])
    w = task.knot_durations(task.knots)[0]
    stats = dict(work(), integrated_collection_cost=0.0)
    predicted, r = plant_transition(task, x, a, w, stats)
    state = x.copy()
    cost = 0.0
    for _ in range(round(w / task.control_dt)):
        state, increment = task.step_cost(state, a, task.control_dt)
        cost += increment
    np.testing.assert_allclose(predicted, state, rtol=0, atol=1e-12)
    assert stats["env_steps"] == 1
    assert stats["integrated_collection_cost"] == pytest.approx(cost)
    assert stats["physics_steps"] == round(w / task.dt)
    assert r == pytest.approx(
        -(cost + DISCOUNT * task.terminal_cost(state) - task.terminal_cost(x))
    )
