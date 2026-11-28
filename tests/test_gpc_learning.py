"""Regression checks for predictive-sampling supervision and frozen native flows."""

import numpy as np
import pytest

from learned import train_learned
from tasks import Task


@pytest.fixture(scope="module")
def fitted():
    task = Task("pendulum")
    task.decision_dt = task.control_dt
    model, record = train_learned(
        task,
        "gpc",
        task.knots,
        32,
        13007,
        iterations=2,
        cycles=2,
        steps=4,
        gpc_envs=3,
    )
    return task, model, record


def test_coverage_bounded_targets_and_offline_work(fitted):
    task, model, record = fitted
    assert record["collection_decisions"] == record["replay_size"] == 3 * 2 * 4
    assert len(set(record["training_episode_seeds"])) == 6
    assert record["on_policy_collection_steps"] > 0
    assert 0 < record["max_target_amplitude"] <= 1
    assert min(record["teacher_cost_reduction"]) >= 0
    expected = record["collection_decisions"] * 2 * (8 + 2)
    assert record["rollouts"] == record["simulator_rollouts"] == expected
    assert (
        record["flow_trajectories"]
        == record["collection_decisions"] * 2 * 2 + record["on_policy_collection_steps"]
    )
    assert record["flow_steps"] == 10 * record["flow_trajectories"]
    assert np.all(model.spread > 0)


def test_direct_gpc_uses_only_the_frozen_conditional_flow(fitted, monkeypatch):
    task, fitted, _ = fitted

    def fail(*args):
        raise AssertionError("Direct inference requested a simulator rollout")

    monkeypatch.setattr(task, "batch_scores", fail)
    a = fitted.make_planner("gpc", 701)
    b = fitted.make_planner("gpc", 701)
    x = task.reset(701)
    for _ in range(3):
        u = a.plan(x)
        np.testing.assert_array_equal(u, b.plan(x))
        assert np.max(np.abs(u)) <= 1.0
        x = task.step(x, u[0])
    assert a.stats["flow_trajectories"] == 3
    assert a.stats["rollouts"] == a.stats["physics_steps"] == 0


def test_gpc_plus_executes_scored_best_bounded_sequence(fitted, monkeypatch):
    task, fit, _ = fitted
    scored, batches = [], []
    original = task.batch_scores

    def record(x, controls):
        assert np.max(np.abs(controls)) <= 1.0
        scores = original(x, controls)
        scored.extend(scores)
        batches.append(controls.copy())
        return scores

    monkeypatch.setattr(task, "batch_scores", record)
    controller = fit.make_planner("gpc_plus", 709)
    result = controller.plan(task.reset(709))
    assert len(scored) == controller.stats["rollouts"] == 32
    assert controller.stats["calibration_rollouts"] == 0
    assert controller.stats["flow_trajectories"] == 16
    np.testing.assert_array_equal(result, np.concatenate(batches)[np.argmin(scored)])
    np.testing.assert_array_equal(batches[1][0], batches[0][np.argmin(scored[:16])])


def test_refinement_seeds_pair_candidates_independently_of_winners(fitted, monkeypatch):
    task, fit, _ = fitted
    populations = []

    def tied_scores(state, controls):
        populations.append(controls.copy())
        return np.zeros(len(controls))

    monkeypatch.setattr(task, "batch_scores", tied_scores)
    state = task.reset(701)
    for seed in (71, 71, 97):
        fit.make_planner("gpc_plus", seed).plan(state)
    np.testing.assert_array_equal(populations[0], populations[2])
    assert not np.allclose(populations[0], populations[4])


def test_warm_start_study_uses_the_identical_frozen_deployment():
    from benchmark import episode as benchmark_episode, new_task
    from studies.warm_start import evaluate_frozen

    cfg = dict(samples=32, iterations=2, seconds=0.16, decision_stride=2)
    task, _ = new_task("double_cart_pole", 13007, cfg)
    model, training = train_learned(
        task, "gpc", task.knots, 32, 13007, iterations=2, cycles=2, steps=3, gpc_envs=2
    )
    test_seed = 701
    study = evaluate_frozen(model, training, cfg, [test_seed])
    direct = benchmark_episode("double_cart_pole", "gpc", test_seed, cfg, model)
    deployed = next(
        r
        for r in study["representative"]["curves"]
        if r["alpha"] == model.direct_warm_start
    )
    np.testing.assert_array_equal(deployed["cost"], direct["costs"])
    np.testing.assert_array_equal(
        np.asarray(deployed["action"])[:, None], direct["controls"]
    )
    assert study["representative"]["seed"] == test_seed
    assert study["training"] is training
    assert all(r["std_cost"] is None for r in study["summary"])
