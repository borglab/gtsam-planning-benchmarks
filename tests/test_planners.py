"""End-to-end integration tests for the GTSAM–MuJoCo planning adapters."""

import unittest

import gtsam
import numpy as np

from planners import METHODS, make_planner
from tasks import TASK_IDS, Task


class TestPlanners(unittest.TestCase):
    def test_graph_and_batched_costs_match_on_all_tasks(self):
        rng = np.random.default_rng(29)
        for name in TASK_IDS:
            with self.subTest(task=name):
                task = Task(name)
                x = task.reset(13)
                h = task.knots
                planner = make_planner("TubeMPPI", task, h, 12, 7)
                planner.scale = 1.0
                rollout = gtsam.SamplingPlannerVectorVector(planner.X, planner.U, 1.0)
                # Out-of-range samples also verify identical physical saturation.
                u = rng.uniform(-1.4, 1.4, (h, task.nu))
                actual = rollout.rollout(planner._values(x, u), u.T, planner._field)
                graph_cost = planner.graph.error(actual)
                batched_cost = task.batch_scores(x, np.clip(u[None], -1, 1))[0]
                np.testing.assert_allclose(
                    graph_cost, batched_cost, rtol=2e-8, atol=2e-8
                )
                self.assertEqual(planner.stats["physics_steps"], sum(planner.ticks))
                self.assertEqual(planner.stats["graph_scores"], 1)
                self.assertEqual(planner.stats["rollouts"], 1)

    def test_off_grid_nominal_prediction_and_work(self):
        # Both tasks have published decision periods off their planning physics grid.
        for name in ("crane", "humanoid"):
            for method in ("TubeMPPI", "RobustMPPI"):
                with self.subTest(task=name, method=method):
                    task = Task(name)
                    task.decision_dt = task.control_dt
                    x = task.reset(1)
                    planner = make_planner(method, task, task.knots, 12, 17)
                    plan = planner.plan(x)
                    x = task.step(x, plan[0], task.decision_dt)
                    # Capture the full physical states supplied to the native
                    # method. Its new nominal start must be on the plant clock.
                    values = planner._values
                    starts = []

                    def capture(state, actions):
                        starts.append(state[0])
                        return values(state, actions)

                    planner._values = capture
                    planner.plan(x)
                    np.testing.assert_allclose(
                        starts, task.decision_dt, atol=1.0e-12, rtol=0.0
                    )
                    self.assertEqual(
                        planner.stats["reference_physics_steps"],
                        task.physics_steps(task.decision_dt),
                    )
                    self.assertEqual(
                        planner.stats["sensor_readout_steps"],
                        8 + int(method == "RobustMPPI"),
                    )
            plain = make_planner("MPPI", task, task.knots, 12, 7)
            plain.plan(task.reset(1))
            scores = 8 + 12
            self.assertEqual(plain.stats["sensor_readout_steps"], scores)
            self.assertEqual(
                plain.stats["physics_steps"], scores * (sum(plain.ticks) + 1)
            )

    def test_every_native_planner_and_work_counters(self):
        budget, iterations = 16, 2
        for method in METHODS:
            with self.subTest(method=method):
                task = Task("pendulum")
                task.decision_dt = task.horizon / task.knots
                initial = task.reset(17)
                planner = make_planner(
                    method, task, task.knots, budget, 19, iterations=iterations
                )
                first = planner.plan(initial)
                self.assertEqual(first.shape, (task.knots, task.nu))
                self.assertTrue(np.isfinite(first).all())
                self.assertLessEqual(np.abs(first).max(), 1.0)
                # Calibration scores eight plans. Robust reserves three cohorts
                # to choose a reference and two cohorts per update iteration.
                cohorts = 3 + 2 * iterations if method == "RobustMPPI" else iterations
                self.assertEqual(
                    planner.stats["graph_scores"], 8 + cohorts * (budget // cohorts)
                )
                self.assertEqual(planner.stats["calibration_rollouts"], 8)
                self.assertEqual(planner.stats["decisions"], 1)
                self.assertGreaterEqual(
                    planner.stats["physics_steps"],
                    planner.stats["graph_scores"] * sum(planner.ticks),
                )
                self.assertEqual(
                    planner.stats["feedback_physics_steps"] > 0,
                    method in ("TubeMPPI", "RobustMPPI"),
                )
                stats = planner.stats.copy()
                second = planner.plan(task.step(initial, first[0], task.decision_dt))
                self.assertTrue(np.isfinite(second).all())
                self.assertLessEqual(np.abs(second).max(), 1.0)
                self.assertEqual(planner.stats["decisions"], 2)
                self.assertEqual(planner.stats["calibration_rollouts"], 8)
                self.assertGreater(planner.stats["rollouts"], stats["rollouts"])


if __name__ == "__main__":
    unittest.main()
