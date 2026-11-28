"""Check the separation between the walker planning score and physical evaluation.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studies.settling import endpoint
from studies.walker import WalkingObjective
from tasks import Task


def test_posture_between_control_knots_changes_planning_score():
    task = WalkingObjective("walker", 11)
    x = task.reset(11)
    initial = x[None, : task.nphysics]
    states = np.repeat(initial[:, None], 60, axis=1)
    states[:, :, task.qslice] = 0
    states[:, :, task.vslice] = 0
    states[:, :, task.qslice][:, :, 1] = np.arange(1, 61) * task.dt * 1.65
    level = task._path_cost(initial, states)
    states[:, 22, task.qslice][:, 2] = np.deg2rad(42)
    assert task._path_cost(initial, states).item() > level.item()


def test_task_and_walker_study_report_the_same_physical_cost():
    plant = Task("walker", 23)
    model = WalkingObjective("walker", 23)
    x = plant.reset(23)
    u = np.full(plant.nu, 0.2)
    assert plant.cost(x, u) == model.cost(x, u)
    assert plant.terminal_cost(x) == model.terminal_cost(x)
    np.testing.assert_array_equal(plant.step(x, u), model.step(x, u))


def test_walker_hold_rejects_one_bad_height_or_pitch_and_checks_mean_speed():
    obs = np.zeros((100, 18))
    obs[:, 0], obs[:, 10] = 1, 1.5
    r = dict(task="walker", tick_dt=0.02, observations=obs, costs=[0.0] * 100)
    assert endpoint(r, 2)
    for channel, invalid in ((0, np.cos(np.deg2rad(31))), (2, -0.41)):
        previous = obs[51, channel]
        obs[51, channel] = invalid
        assert not endpoint(r, 2)
        obs[51, channel] = previous
    obs[:, 10] = 1.19
    assert not endpoint(r, 2)


def test_report_shows_speed_over_the_complete_hold_window():
    from report import walker_signals

    obs = np.zeros((102, 18))
    obs[:, 0] = 1
    obs[:, 10] = np.arange(102) / 50
    obs[100, 1], obs[100, 0] = np.sin(-0.3), np.cos(-0.3)
    signals = walker_signals(dict(tick_dt=0.02, observations=obs))
    assert all(row[2] is None for row in signals[:99])
    np.testing.assert_allclose(
        signals[100], [1.3, np.rad2deg(-0.3), obs[1:101, 10].mean()]
    )
    np.testing.assert_allclose(signals[101][2], obs[2:102, 10].mean())


def test_cem_uses_128_rollouts_and_a_recovery_target_after_a_fall():
    from studies.walker import WalkingControllers

    plant = Task("walker", 47)
    plant.decision_dt = plant.control_dt
    planner = WalkingControllers().make_planner("CEM", 47, plant)
    state = plant.reset(47)
    state[plant.qslice][0] = -0.5
    assert planner.task.needs_recovery(state[plant.qslice])
    assert planner.plan(state).shape == (plant.knots, plant.nu)
    assert planner.iterations == 2 and planner.sigma == 0.62
    assert planner.stats["rollouts"] - planner.stats["calibration_rollouts"] == 128


def test_leg_exchange_preserves_symmetric_walker_dynamics():
    mirror_observation = [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11, 15, 16, 17, 12, 13, 14]

    mirror_action = [3, 4, 5, 0, 1, 2]

    task = Task("walker", 23)
    x = task.reset(23)
    # Compare a free-flight transition where there are no contact solver ties.
    x[task.qslice][0] = 1.2
    mirrored = x.copy()
    for coordinates in (task.qslice, task.vslice):
        mirrored[coordinates][3:] = x[coordinates][3:][mirror_action]
    action = np.linspace(-0.3, 0.3, task.nu)
    expected = task.observation(task.step(x, action))[mirror_observation]
    actual = task.observation(task.step(mirrored, action[mirror_action]))
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_residual_training_and_execution_apply_same_bounded_first_action():
    from studies.walker import KnotObjective
    from studies.walker_learning import ResidualWalker

    class ConstantFlow:
        def plan(self, observation):
            assert observation.shape == (18,)
            return np.full((4, 6), 0.98)

    task = ResidualWalker("walker", 11)
    task.flow = ConstantFlow()
    x = task.reset(11)
    np.testing.assert_allclose(task.nominal(x), 0.98)
    residual = np.linspace(-1, 1, task.nu)
    tape = task.action(x, np.tile(residual, (4, 1)))
    np.testing.assert_allclose(
        tape[0], np.clip(0.98 + task.residual_limit * residual, -1, 1)
    )
    state, cost = task.step_cost(x, residual, task.control_dt)
    reference, expected_cost = KnotObjective.step_cost(
        task, x, tape[0], task.control_dt
    )
    np.testing.assert_array_equal(state, reference)
    assert cost == expected_cost


def test_motion_primitives_calibration_matches_native_knot_cost():
    from studies.walker import PrimitiveObjective

    model = PrimitiveObjective("walker", 47, rollout_threads=1)
    initial = model.reset(47)
    commands = np.random.default_rng(47).uniform(-0.4, 0.4, size=(4, 6))
    batched = model.batch_scores(initial, commands[None])[0]
    state, accumulated = initial, 0.0
    for command, duration in zip(commands, model.knot_durations(model.knots)):
        state, cost = model.step_cost(state, command, duration)
        accumulated += cost
    np.testing.assert_allclose(
        batched, accumulated + model.terminal_cost(state), rtol=1e-9
    )


def test_warm_start_and_both_native_tracking_branches_share_one_budget():
    from studies.walker import WalkingControllers

    plant = Task("walker", 11, rollout_threads=1)
    plant.decision_dt = plant.control_dt
    for method, count, population in (
        ("SmoothMPPI", 64, 63),
        ("TubeMPPI", 64, 31),
        ("RobustMPPI", 65, 12),
    ):
        planner = WalkingControllers().make_planner(method, 11, plant)
        assert (
            planner.warm_start_rollouts() == count
            and planner.branch_samples == population
        )
        planner.plan(plant.reset(11))
        assert planner.stats["rollouts"] - planner.stats["calibration_rollouts"] == 128
        assert planner.stats["horizon_physics_steps"] == 136 * 60


def test_training_observations_match_evaluation_at_reset_and_after_contact():
    from studies.walker_teacher import advance, observations, reset_simulators

    plant = Task("walker")
    seeds = [11, 23]
    data = reset_simulators(plant, seeds)
    states = [plant.reset(s) for s in seeds]
    actions = np.linspace(-0.4, 0.4, 12).reshape(2, 6)
    for _ in range(40):
        np.testing.assert_allclose(
            observations(data), [plant.observation(x) for x in states], atol=1e-10
        )
        advance(plant, data, actions)
        states = [plant.step(x, u) for x, u in zip(states, actions)]


def test_flow_targets_keep_knots_within_one_training_episode():
    from studies.walker_teacher import distillation_targets

    times, starts, motors = np.indices((31, 3, 6))
    actions = 10000 * starts + 100 * times + motors
    targets = distillation_targets(actions).T.reshape(8, 3, 4, 6)
    for i, offset in enumerate((0, 7, 15, 23)):
        np.testing.assert_array_equal(targets[:, :, i, :], actions[offset : offset + 8])


def test_teacher_ablation_replays_serialized_commands_exactly():
    from types import SimpleNamespace
    from studies.walker_learning import ResidualWalker

    policy = SimpleNamespace(
        action=lambda obs: np.linspace(-0.7, 0.4, 6, dtype=np.float32)
    )
    model = ResidualWalker("walker")
    model.flow = SimpleNamespace(teacher=policy)
    state = model.reset(11)
    action = model.nominal(state, "td3_teacher")[0]
    replayed = np.asarray(action.tolist(), dtype=float)
    np.testing.assert_array_equal(
        model.step(state, action), model.step(state, replayed)
    )
