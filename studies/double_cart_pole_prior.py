"""A demonstration feedback prior for learned double cart-pole controllers.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studies.double_cart_pole import BalanceModel, BalanceProfile, angle_error


REFERENCE_SEEDS = range(13007, 13039)
FLOW_SEEDS = range(13039, 13071)
TEACHER_DECISIONS = 350


class DemonstrationPrior:
    """Track a demonstration chosen by its local cost-to-go and actuator feasibility.

    The double cart-pole is symmetric under reflection of all positions, velocities
    and inputs. Its tracking gain and value Hessian are invariant to this reflection.
    """

    def __init__(self, task, demonstrations):
        self.task = task
        self.states, self.tapes, self.gains, self.values = [], [], [], []
        for path in demonstrations:
            with np.load(path) as data:
                states, plans = data["states"], data["plans"]
            gains, values = self.tracking_gains(states, plans)
            mirrored = states.copy()
            mirrored[:, task.qslice] *= -1
            mirrored[:, task.vslice] *= -1
            for trajectory, tapes in ((states, plans), (mirrored, -plans)):
                self.states.extend(trajectory)
                self.tapes.extend(tapes)
                self.gains.extend(gains)
                self.values.extend(values)
        self.states = np.asarray(self.states)
        self.tapes = np.asarray(self.tapes)
        self.gains = np.asarray(self.gains)
        self.values = np.asarray(self.values)
        self.tree = cKDTree(self.features(self.states))

    def features(self, states):
        q, v = states[..., self.task.qslice], states[..., self.task.vslice]
        a, b = q[..., 1], q[..., 1] + q[..., 2]
        return np.stack(
            (
                0.6 * q[..., 0],
                np.cos(a),
                np.sin(a),
                np.cos(b),
                np.sin(b),
                0.15 * v[..., 0],
                0.17 * v[..., 1],
                0.17 * (v[..., 1] + v[..., 2]),
            ),
            axis=-1,
        )

    def tracking_gains(self, states, plans):
        task = self.task
        # Controls are held for one plant decision (two physics steps).
        Q, R = np.diag([1, 5, 5, 0.15, 0.15, 0.15]), 0.1
        P = task.value_matrix.copy()
        gains, values = [], []
        for x, tape in zip(states[::-1], plans[::-1]):
            data = task._load(x)
            data.ctrl[:] = task._physical(tape[0])
            transition = np.eye(7)
            for _ in range(round(task.control_dt / task.dt)):
                mujoco.mj_forward(task.model, data)
                A, B = np.empty((6, 6)), np.empty((6, 1))
                mujoco.mjd_transitionFD(task.model, data, 1e-6, True, A, B, None, None)
                step = np.eye(7)
                step[:6, :6], step[:6, 6:] = A, B * (0.5 * (task.hi - task.lo))
                transition = step @ transition
                mujoco.mj_step(task.model, data)
            A, b = transition[:6, :6], transition[:6, 6]
            gain = (b @ P @ A) / (R * task.control_dt + b @ P @ b)
            closed = A - np.outer(b, gain)
            P = (
                Q * task.control_dt
                + R * task.control_dt * np.outer(gain, gain)
                + closed.T @ P @ closed
            )
            gains.append(gain)
            values.append(P)
        return gains[::-1], values[::-1]

    def coordinates(self, x):
        task = self.task
        error = task.error(x[task.qslice], x[task.vslice])
        # Close to equilibrium the exact local feedback is a less noisy reference.
        value = error @ task.value_matrix @ error
        if value < 0.8:
            tape = task.balance_tape(x)[:, None]
        else:
            _, neighbors = self.tree.query(self.features(x), k=64)
            ref = self.states[neighbors]
            delta = np.column_stack(
                (
                    x[task.qslice] - ref[:, task.qslice],
                    x[task.vslice] - ref[:, task.vslice],
                )
            )
            delta[:, 1:3] = angle_error(delta[:, 1:3])
            correction = np.einsum("ni,ni->n", self.gains[neighbors], delta)
            controls = self.tapes[neighbors, 0, 0] - correction
            penalties = np.einsum("ni,nij,nj->n", delta, self.values[neighbors], delta)
            best = np.argmin(penalties + np.maximum(abs(controls) - 1, 0) ** 2)
            tape = self.tapes[neighbors[best]].copy()
            tape[0] = controls[best]
        # Preserve local feedback to first order while allowing refinements throughout swing-up.
        return np.clip(tape, -1, 1), min(0.45, 0.2 * value)


def demonstrate(job):
    directory, seed = job
    path = directory / f"teacher-{seed}.npz"
    if path.exists():
        return
    model = BalanceModel(seed, 1)
    model.decision_dt = model.control_dt
    teacher = BalanceProfile().make_planner("PredictiveSampling", seed, model)
    x = model.reset(seed)
    states, plans = [], []
    for _ in range(TEACHER_DECISIONS):
        u = teacher.plan(x)
        states.append(x)
        plans.append(u)
        x = model.step(x, u[0], model.decision_dt)
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, states=states, plans=plans)
    Path(temporary.name).replace(path)
    print(seed, flush=True)


def dataset(directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                demonstrate, [(directory, s) for s in (*REFERENCE_SEEDS, *FLOW_SEEDS)]
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    dataset(args.directory, args.workers)
