"""Check the balance proposal, its search budget and the independent hold criterion.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import episode
from reports.results import recordings
from studies.double_cart_pole import BalanceModel, BalanceProfile
from studies.settling import endpoint
from tasks import Task


def test_balance_value_and_tape_at_upright():
    model = BalanceModel(11, 1)
    x = model.reset(11)
    x[model.qslice] = [0, np.pi, 0]
    x[model.vslice] = 0
    np.testing.assert_allclose(model.balance_tape(x), 0, atol=1e-10)
    x[model.qslice] += [0.1, 2 * np.pi + 0.03, -2 * np.pi - 0.06]
    np.testing.assert_allclose(
        model.error(x[model.qslice], x[model.vslice])[:3], [0.1, 0.03, -0.06]
    )
    original = Task("double_cart_pole", 11)
    assert model.cost(x, [0]) == original.cost(x, [0])
    assert 0 < model.terminal_cost(x) - original.terminal_cost(x) < 200


def test_predictive_sampling_holds_both_links_with_128_rollouts():
    cfg = dict(seconds=10, decision_stride=1, rollout_threads=2)
    row = episode("double_cart_pole", "PredictiveSampling", 11, cfg, BalanceProfile())
    assert endpoint(row, 10)
    assert row["stats"]["rollouts"] == row["stats"]["decisions"] * 128 + 8
    assert row["knots"] == 10 and row["horizon"] == 0.8


def test_double_cart_pole_report_uses_only_the_measured_planner(tmp_path):
    (tmp_path / "studies").mkdir()
    (tmp_path / "studies/double_cart_pole.json").write_text(
        json.dumps(dict(seeds=[11], holdout=[211]))
    )
    settings = dict(
        tasks=["double_cart_pole"], methods=["PredictiveSampling", "MPPI"], seeds=[11]
    )
    selected = recordings(tmp_path, settings)
    ps = selected["double_cart_pole", "PredictiveSampling"]
    assert ps.seeds == (11, 211) and ps.movie.parent == ps.directory.parent
    assert selected["double_cart_pole", "MPPI"].seeds == (11,)


def test_native_warm_start_draws_count_against_budget():
    from studies.double_cart_pole_planners import Profile

    task = Task("double_cart_pole", 11)
    task.decision_dt = task.control_dt
    for method, branch_size in (
        ("SmoothMPPI", 125),
        ("Primitives", 62),
        ("TubeMPPI", 62),
        ("RobustMPPI", 24),
    ):
        planner = Profile().make_planner(method, 11, task)
        assert planner.branch_samples == branch_size
        planner.plan(task.reset(11))
        assert planner.stats["rollouts"] == 128 + 8


def test_reference_control_coordinates_and_reflection(tmp_path):
    from studies.double_cart_pole_prior import DemonstrationPrior
    from studies.double_cart_pole_learned import ResidualTask

    task = BalanceModel(11, 1)
    x = task.reset(11)
    u = np.full((10, 1), 0.4)
    path = tmp_path / "demo.npz"
    states = [x]
    for k in range(64):
        states.append(task.step(states[-1], u[0], task.control_dt))
    np.savez(path, states=states, plans=np.tile(u[None], (len(states), 1, 1)))
    prior = DemonstrationPrior(task, [path])
    tape, scale = prior.coordinates(x)
    mirrored = x.copy()
    mirrored[task.qslice] *= -1
    mirrored[task.vslice] *= -1
    np.testing.assert_allclose(prior.coordinates(mirrored)[0], -tape)
    residual = np.array([0.3])
    wrapped = ResidualTask(task, prior)
    state, cost = wrapped.step_cost(x, residual, task.control_dt)
    physical_state, physical_cost = task.step_cost(
        x, tape[0] + scale * residual, task.control_dt
    )
    np.testing.assert_allclose(state, physical_state)
    assert cost == physical_cost


def test_planner_manifest_keeps_neutral_reference_and_predictive_sampling(tmp_path):
    directory = tmp_path / "studies"
    directory.mkdir()
    (directory / "double_cart_pole.json").write_text(
        json.dumps(dict(seeds=[11], holdout=[211]))
    )
    (directory / "double_cart_pole_planners.json").write_text(
        json.dumps(dict(seeds=[11], holdout=[211], methods=["MPPI", "gpc"]))
    )
    sources = recordings(
        tmp_path,
        dict(
            tasks=["double_cart_pole"],
            methods=["MPPI", "PredictiveSampling", "gpc", "neutral"],
            seeds=[11],
        ),
    )
    for method in ("MPPI", "gpc"):
        source = sources["double_cart_pole", method]
        assert source.seeds == (11, 211)
        assert source.directory.parent.name == "double_cart_pole_planners"
        assert source.movie.name == f"{method}-11.mp4"
    assert (
        sources["double_cart_pole", "PredictiveSampling"].directory.parent.name
        == "double_cart_pole"
    )
    assert sources["double_cart_pole", "neutral"].seeds == (11,)
