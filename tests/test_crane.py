"""Regression tests for crane target geometry, residual controls and scoring.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studies.crane import CenteredCrane, HangingLoad, SettlingObjective
from studies.crane_learning import SwingFeedback
from tasks import Task


def test_free_hanging_reachable_target_and_boom_radius():
    plant = Task("crane")
    geometry = HangingLoad(plant.model)
    distance, command = geometry.closest((0.0, 2.0, 0.32))
    assert distance < 1e-5
    assert np.all(np.abs(command) <= 1)
    far, _ = geometry.closest((0.0, 3.0, 0.3))
    assert far >= 3 - geometry.radius - 1e-6


def test_hanging_reference_remains_at_rest_under_gravity():
    model = CenteredCrane("crane")
    x = model.reset(71)
    ref, _, _, _ = model.reference_frame(tuple(x[model.nphysics : model.nphysics + 3]))
    stationary = x.copy()
    stationary[model.qslice] = ref[model.qslice]
    stationary[model.vslice] = 0
    stationary[-model.model.nv :] = 0
    final = model.step(stationary, np.zeros(3))
    np.testing.assert_allclose(final[model.qslice], stationary[model.qslice], atol=1e-7)
    np.testing.assert_allclose(final[model.vslice], 0.0, atol=1e-6)


def test_residual_scoring_uses_each_population_target():
    model, plant = CenteredCrane("crane"), Task("crane")
    states = np.stack([plant.reset(s) for s in (71, 97)])
    controls = np.random.default_rng(384).uniform(-1, 1, (2, 3, 2, 3))
    scores = model.batch_scores(states, controls)
    for i, state in enumerate(states):
        commands = model.commands(state, controls[i])
        np.testing.assert_allclose(scores[i], plant.batch_scores(state, commands))
        np.testing.assert_array_equal(
            model.step(state, controls[i, 0, 0]), plant.step(state, commands[0, 0])
        )


def test_sway_cost_and_teacher_are_separate_from_the_scoring_plant():
    plant, planner = Task("crane"), SettlingObjective("crane")
    model = CenteredCrane("crane")
    state = plant.reset(23)
    control = np.full(3, 0.3)
    speed = np.linalg.norm(plant.observation(state)[3:6])
    np.testing.assert_allclose(
        planner.cost(state, control) - plant.cost(state, control), 0.45 * speed**2
    )
    teacher = SwingFeedback(model, state)
    assert np.max(np.abs(teacher.residual(model, state))) <= 1
    np.testing.assert_allclose(teacher.residual(model, teacher.reference), 0)


def test_report_keeps_crane_risk_and_settling_studies_separate(tmp_path):
    import json

    from report import load_studies
    from reports.results import recordings

    studies = tmp_path / "studies"
    studies.mkdir()
    risk = {"settings": {}, "summary": []}
    (studies / "crane.json").write_text(json.dumps(risk))
    settings = dict(tasks=["crane"], methods=["MPPI"], seeds=[11])
    assert recordings(tmp_path, settings)["crane", "MPPI"].seeds == (11,)
    settling = dict(methods=["MPPI"], seeds=[11], holdout=[211])
    (studies / "crane_settling.json").write_text(json.dumps(settling))
    source = recordings(tmp_path, settings)["crane", "MPPI"]
    assert source.seeds == (11, 211)
    assert source.directory == Path("studies/crane/crane")
    assert load_studies(tmp_path)["crane"] == risk
