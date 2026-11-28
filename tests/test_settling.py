"""Regression checks for the physical goal windows in the paired budget study.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studies.settling import endpoint, held


def test_hold_uses_every_tick_before_the_checkpoint():
    record = dict(
        task="pendulum", tick_dt=0.02, costs=[0] * 200, observations=[[-1, 0, 0]] * 200
    )
    record["observations"][50] = [1, 0, 0]
    assert not endpoint(record, 2)
    assert endpoint(record, 4)


def test_second_link_is_measured_in_world_coordinates():
    # First link upright, second hinge straight and stationary.
    obs = np.array([[0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    assert held("double_cart_pole", obs)
    obs[0, 3] = -1
    assert not held("double_cart_pole", obs)


def test_walking_requires_speed_and_posture():
    obs = np.zeros((2, 18))
    obs[:, 0] = 1
    obs[:, 10] = [0.8, 2.2]
    assert held("walker", obs)
    obs[0, 2] = -0.6
    assert not held("walker", obs)
    obs[:, 2] = obs[:, 10] = 0
    assert not held("walker", obs)


def test_crane_must_settle_inside_the_target():
    obs = np.zeros((2, 23))
    assert held("crane", obs)
    obs[0, 4] = 0.3
    assert not held("crane", obs)


def test_report_uses_tuned_records_and_matching_movies(tmp_path):
    import json

    from reports.results import recordings

    studies = tmp_path / "studies"
    studies.mkdir()
    paired = [11, 211]
    (studies / "mppi_temperature.json").write_text(
        json.dumps(dict(original=[11], paired=[211], colder=8192, fresh=[301]))
    )
    (studies / "mppi_variants.json").write_text(
        json.dumps(dict(seeds=paired, rows=[dict(method="TsallisMPPI")]))
    )
    settings = dict(
        tasks=["cart_pole"], methods=["MPPI", "TsallisMPPI", "gpc"], seeds=[11]
    )
    sources = recordings(tmp_path, settings)
    mppi = sources["cart_pole", "MPPI"]
    assert mppi.seeds == tuple(paired)
    assert mppi.directory == Path("studies/mppi_temperature/8192/cart_pole")
    assert mppi.movie == Path("studies/mppi_temperature/tuned.mp4")
    tsallis = sources["cart_pole", "TsallisMPPI"]
    assert (
        tsallis.directory.parent
        == tsallis.movie.parent
        == Path("studies/mppi_variants/tsallis_cutoff")
    )
    direct = sources["cart_pole", "gpc"]
    assert direct.seeds == (11,) and direct.directory == Path("episodes/cart_pole")
