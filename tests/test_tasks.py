"""Check the native task adapters at both the physical and planner interfaces."""

import unittest

import mujoco
import numpy as np

from tasks import TASK_IDS, Task


class TaskTests(unittest.TestCase):
    def test_all_paper_tasks(self):
        dimensions = [(1, 3), (1, 5), (1, 8), (2, 5), (6, 18), (3, 23), (23, 56)]
        for name, (nu, ny) in zip(TASK_IDS, dimensions):
            with self.subTest(task=name):
                task = Task(name)
                state = task.reset(13)
                np.testing.assert_array_equal(state, task.reset(13))
                self.assertEqual(task.observation(state).shape, (ny,))
                self.assertEqual(task.nu, nu)
                rng = np.random.default_rng(119)
                candidates = rng.uniform(-1, 1, (3, task.knots, nu))
                expected = []
                for controls in candidates:
                    x = state
                    total = 0.0
                    for dt, u in zip(task.knot_durations(task.knots), controls):
                        x, cost = task.step_cost(x, u, dt)
                        total += cost
                    expected.append(total + task.terminal_cost(x))
                np.testing.assert_allclose(
                    task.batch_scores(state, candidates),
                    expected,
                    rtol=5e-10,
                    atol=5e-10,
                )
                self.assertGreater(np.ptp(expected), 1.0e-8)
                evolved = task.step(state, candidates[0, 0])
                other = task.step(state, candidates[1, 0])
                self.assertFalse(np.allclose(evolved[task.vslice], other[task.vslice]))
                self.assertAlmostEqual(evolved[0], task.control_dt)
                np.testing.assert_array_equal(state, task.reset(13))
                self.assertTrue(np.isfinite(task.observation(evolved)).all())

    def test_independent_rollout_populations_match_individual_scores(self):
        for name in TASK_IDS:
            with self.subTest(task=name):
                task = Task(name)
                starts = np.stack([task.reset(seed) for seed in (2, 3, 5)])
                controls = np.random.default_rng(89).uniform(
                    -1, 1, size=(len(starts), 4, task.knots, task.nu)
                )
                expected = np.stack(
                    [task.batch_scores(x, u) for x, u in zip(starts, controls)]
                )
                np.testing.assert_allclose(
                    task.batch_scores(starts, controls),
                    expected,
                    rtol=1e-11,
                    atol=1e-11,
                )
                with self.assertRaises(ValueError):
                    task.batch_scores(starts[:2], controls)

    def test_double_cart_pole_uses_xml_tip(self):
        t = Task("double_cart_pole")
        x = t.reset(15)
        d = mujoco.MjData(t.model)
        d.qpos[:] = x[t.qslice]
        mujoco.mj_forward(t.model, d)
        p = d.site("tip").xpos
        expected = (
            (p[2] - 4.0) ** 2
            + (p[0] - d.qpos[0]) ** 2
            + 0.1 * np.sum(x[t.vslice][1:] ** 2)
        )
        self.assertAlmostEqual(t.cost(x, np.zeros(1)), expected)

    def test_published_swingup_target(self):
        for name in ("pendulum", "cart_pole"):
            t = Task(name)
            x = t.reset(1)
            x[t.qslice] = 0.0
            x[t.vslice] = 0.0
            x[t.qslice][-1] = np.pi
            self.assertAlmostEqual(t.terminal_cost(x), 0.0)

    def test_crane_target_stays_with_snapshot(self):
        t = Task("crane")
        x = t.reset(4)
        cost = t.terminal_cost(x)
        t.reset(83)
        self.assertEqual(t.terminal_cost(x), cost)


if __name__ == "__main__":
    unittest.main()
