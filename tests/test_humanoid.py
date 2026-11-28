"""Check the humanoid planning score and motor-coordinate conventions.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studies.humanoid import BalanceFeedback, StandingObjective
from studies.humanoid_learning import RecoveryTask
from tasks import Task


def test_planning_score_penalizes_torso_tilt_with_fixed_height_and_joints():
    task = StandingObjective("humanoid")
    state = task.reset(11)
    readings = task._sensors(state)
    zero = np.zeros(task.nu)
    quat = task.sensors["imu-body-quat"]
    readings[quat] = [1, 0, 0, 0]
    args = state[task.qslice], state[task.vslice]
    up = task._objective(*args, readings, zero)
    original = Task._objective(task, *args, readings, zero)
    readings[quat] = [0, 1, 0, 0]
    np.testing.assert_allclose(task._objective(*args, readings, zero) - up, 16.0)
    np.testing.assert_allclose(Task._objective(task, *args, readings, zero), original)


def test_stance_feedback_stabilizes_nominal_configuration_on_the_original_plant():
    plant = Task("humanoid")
    data = mujoco.MjData(plant.model)
    data.qpos[:] = plant.qstand
    mujoco.mj_forward(plant.model, data)
    state = plant._snapshot(data)
    law = BalanceFeedback(plant)
    for _ in range(180):
        state = plant.step(state, law.command(state))
    obs = plant.observation(state)
    assert obs[0] > 0.8 and obs[3] > np.cos(np.deg2rad(25))


def test_recovery_residuals_use_actuator_order_in_training_and_evaluation():
    model, plant = RecoveryTask("humanoid"), Task("humanoid")
    down = plant.reset(23)
    up = down.copy()
    up[plant.qslice] = plant.qstand
    up[plant.vslice] = 0
    states = np.stack([down, up])
    residuals = np.random.default_rng(531).uniform(-1, 1, (2, 2, 3, plant.nu))
    scores = model.batch_scores(states, residuals)
    for i, state in enumerate(states):
        commands = model.commands(state, residuals[i])
        expected = StandingObjective("humanoid").batch_scores(state, commands)
        np.testing.assert_allclose(scores[i], expected)
        np.testing.assert_array_equal(
            model.step(state, residuals[i, 0, 0]), plant.step(state, commands[0, 0])
        )
        _, stage = model.step_cost(state, residuals[i, 0, 0])
        expected_cost = StandingObjective("humanoid").cost(state, commands[0, 0])
        np.testing.assert_allclose(stage, model.control_dt * expected_cost)


def test_iterative_modes_share_the_fitted_policy_and_online_budget(
    tmp_path, monkeypatch
):
    import json
    from studies import humanoid_learning as learning

    seeds = [11, 23]
    visits = []

    def evaluate(_, cfg, method, seed, factory, *, profile):
        model = factory.model
        planner = factory.make_planner(method, seed, model)
        plan = planner.plan(model.reset(seed))
        assert plan.shape == (3, model.nu)
        assert planner.stats["rollouts"] == (32 if method == "gpc_plus" else 0)
        assert planner.stats["flow_trajectories"] == (16 if method == "gpc_plus" else 1)
        visits.append((factory.trained.model, method, seed, profile))
        return {"held": False}

    monkeypatch.setattr(learning, "evaluate", evaluate)
    cfg = dict(training_seed=13007, cycles=2, seconds=0.06, gpc_envs=1)
    learning.run_iterative_gpc(tmp_path, cfg, 1, seeds)
    assert all(v[0] is visits[0][0] for v in visits)
    assert [(m, s, p) for _, m, s, p in visits] == [
        (m, s, "iterative_20s") for m in ("gpc", "gpc_plus") for s in seeds
    ]
    stats = json.loads(
        (tmp_path / "studies/humanoid/iterative_20s/training/gpc.json").read_text()
    )
    assert stats["collection_episode_seconds"] == 0.06
    assert stats["collection_hold_ticks"] == [1]
    assert len(stats["collection_holds"]) == 2
    assert all(row["ticks"] == 3 for row in stats["collection_holds"].values())
    assert len(stats["losses"]) == 2
    assert stats["gaussian_samples"] == stats["policy_samples"] == 32
    assert stats["on_policy_collection_steps"] > 0


def test_reports_select_iterative_humanoid_episodes_movies_and_fit(tmp_path):
    from benchmark import save
    from reports.results import recordings, training_records
    from studies.humanoid import GPC_PROFILES

    methods = ["gpc", "gpc_plus", "po_mpc", "TsallisMPPI"]
    manifest = dict(seeds=[11], holdout=[211], methods=methods, profiles=GPC_PROFILES)
    save(tmp_path / "studies/humanoid.json", manifest)
    cfg = dict(tasks=["humanoid"], methods=methods, seeds=[11])
    root = Path("studies/humanoid")
    for method in methods:
        record = recordings(tmp_path, cfg)["humanoid", method]
        group = root / GPC_PROFILES.get(method, "")
        assert record.seeds == (11, 211)
        assert record.directory == group / "humanoid"
        assert record.movie == group / f"{method}-11.mp4"
    save(tmp_path / root / "training/gpc.json", {"source": "demonstrations"})
    save(tmp_path / root / "iterative_20s/training/gpc.json", {"source": "iterative"})
    save(tmp_path / root / "training/po_mpc.json", {"source": "residual"})
    assert [r["source"] for r in training_records(tmp_path, "humanoid")] == [
        "iterative",
        "residual",
    ]
