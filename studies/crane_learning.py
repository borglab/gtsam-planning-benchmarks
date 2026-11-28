"""Distill a local swing-damping teacher and fit crane residual dynamics offline.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from dataclasses import replace
import mujoco
import numpy as np
import gtsam_unstable as gu
from scipy.optimize import brentq

from benchmark import episode, save
from learned import ResidualActions, TrainedGPC, observation, work
from po_learning import train_po
from studies.crane import CenteredCrane, SEARCH, measure
from studies.settling import endpoint
from tasks import Task

DEMONSTRATIONS = range(16000, 16128)
TRAIN_TICKS = 300


class SwingFeedback:
    """Finite-horizon LQR about a vertical cable at the closest static setpoint."""

    def __init__(self, task, state):
        model = task.model
        geom = task.workspace
        center = task.center(state)
        control = task._physical(center)
        pitch = brentq(
            lambda q: geom.luff_command(q) - control[1], -0.001, geom.max_angle + 0.001
        )
        d = mujoco.MjData(model)
        d.qpos[:2] = [control[0], pitch]
        mujoco.mj_forward(model, d)
        d.qpos[2:5] = d.site("boom_end").xpos - [
            0,
            0,
            control[2] + geom.stretch + geom.payload_length / 2,
        ]
        d.mocap_pos[0] = state[task.nphysics : task.nphysics + 3]
        d.ctrl[:] = control
        mujoco.mj_forward(model, d)
        self.reference = task._snapshot(d)
        n = model.nv
        A, B = np.zeros((2 * n, 2 * n)), np.zeros((2 * n, model.nu))
        mujoco.mjd_transitionFD(model, d, 1.0e-5, 1, A, B, None, None)
        J = np.zeros((3, n))
        mujoco.mj_jacSite(model, d, J, None, model.site("payload_end").id)
        Q = np.zeros_like(A)
        Q[:n, :n] = J.T @ J + 0.03 * np.eye(n)
        Q[n:, n:] = 0.3 * J.T @ J + 0.003 * np.eye(n)
        P = Q.copy()
        for _ in range(280):
            K = np.linalg.solve(0.5 * np.eye(model.nu) + B.T @ P @ B, B.T @ P @ A)
            P = Q + A.T @ P @ (A - B @ K)
            P = 0.5 * (P + P.T)
        self.gain = (2 / (task.hi - task.lo))[:, None] * K

    def residual(self, task, state):
        return np.clip(-self.gain @ task.diff_state(state, self.reference) / 0.3, -1, 1)


def fit_flow(model):
    rng = np.random.default_rng(16483)
    features, targets = [], []
    offset = round(0.4 / model.control_dt)
    for seed in DEMONSTRATIONS:
        state = model.reset(seed)
        teacher = SwingFeedback(model, state)
        obs, commands = [], []
        for _ in range(TRAIN_TICKS):
            u = teacher.residual(model, state)
            obs.append(observation(model, state))
            commands.append(u)
            state = model.step(state, np.clip(u + rng.normal(0, 0.15, model.nu), -1, 1))
        features.extend(obs[:-offset])
        targets.extend(np.concatenate((commands[:-offset], commands[offset:]), axis=1))
    x, targets = np.asarray(features), np.asarray(targets).T
    center, spread = x.mean(axis=0), np.maximum(x.std(axis=0), 0.1)
    flow = gu.GenerativePredictiveControl(x.shape[1], 3, 2, 96, 13007)
    loss = flow.fitAdamW(
        ((x - center) / spread).T,
        np.zeros_like(targets),
        targets,
        14000,
        64,
        0.001,
        0.0,
    )
    return (
        TrainedGPC(
            model,
            flow,
            2,
            128,
            1,
            center,
            spread,
            np.full(3, 0.15),
            sampling_profile=SEARCH,
        ),
        loss,
    )


class FlowResidualCrane(CenteredCrane):
    def commands(self, state, residual):
        nominal = self.flow.flow_from_source(
            self.flow.condition(self, state), np.zeros((2, 3))
        )[0]
        physical = super().commands(state, nominal)
        ref, _, _, _ = self.reference_frame(
            tuple(state[self.nphysics : self.nphysics + 3])
        )
        displacement = np.linalg.norm(state[self.qslice][2:5] - ref[self.qslice][2:5])
        speed = np.linalg.norm(state[self.vslice][2:5])
        # Keep residual search from imposing a persistent actuator offset at equilibrium.
        width = 0.12 * np.clip(displacement + 0.2 * speed, 0.025, 1.0)
        return np.clip(physical + width * residual, -1, 1)


class FixedSource:
    def __init__(self, model, flow=None, teacher=False):
        self.model, self.flow, self.teacher = model, flow, teacher

    def make_planner(self, method, seed, task):
        model, flow = self.model, self.flow
        feedback = SwingFeedback(model, model.reset(seed)) if self.teacher else None

        class Controller:
            def __init__(self):
                self.stats = work()

            def plan(self, state):
                self.stats["decisions"] += 1
                residual = np.zeros((2, 3))
                if flow:
                    residual = flow.flow_from_source(
                        flow.condition(model, state), residual
                    )
                    self.stats["flow_trajectories"] += 1
                    self.stats["flow_steps"] += 10
                elif feedback:
                    residual[:] = feedback.residual(model, state)
                return model.commands(state, residual)

        return Controller()


def evaluate_learned(directory, cfg, seeds):
    model = CenteredCrane("crane", cfg["training_seed"], rollout_threads=1)
    model.decision_dt = model.control_dt
    if set(DEMONSTRATIONS).intersection(seeds):
        raise ValueError("The flow demonstrations overlap the evaluation starts")
    flow, loss = fit_flow(model)
    training = directory / "studies/crane/training"
    # Centered differences for 2*nv states and nu inputs, plus the nominal step.
    derivative_steps = len(DEMONSTRATIONS) * (1 + 2 * (2 * model.model.nv + model.nu))
    shared_steps = (
        len(DEMONSTRATIONS) * TRAIN_TICKS * model.physics_steps(model.control_dt)
    )
    save(
        training / "gpc.json",
        dict(
            task="crane",
            family="gpc",
            losses=[loss],
            physics_steps=shared_steps,
            training_episode_seeds=list(DEMONSTRATIONS),
            gradient_steps=14000,
            teacher_linearizations=len(DEMONSTRATIONS),
            derivative_step_upper_bound=derivative_steps,
        ),
    )
    for method, factory in (
        ("gpc", FixedSource(model, flow)),
        ("gpc_plus", ResidualActions(flow, model)),
    ):
        for seed in seeds:
            row = measure(directory, cfg, method, seed, factory)
            print(method, seed, row["held"], flush=True)
    residual = FlowResidualCrane("crane", cfg["training_seed"])
    residual.flow = flow
    residual.decision_dt = model.control_dt
    po, stats = train_po(
        residual, 2, 32, cfg["training_seed"], iterations=2, cycles=192, steps=64
    )
    if set(seeds).intersection(
        stats["training_episode_seeds"] + stats["diagnostic_seeds"]
    ):
        raise ValueError("PO-MPC training overlaps evaluation")
    po = replace(po, samples=128, iterations=1, sampling_profile=SEARCH)
    stats.update(task="crane", family="po_mpc", shared_flow_physics_steps=shared_steps)
    stats["physics_steps"] += shared_steps
    save(training / "po_mpc.json", stats)
    for seed in seeds:
        row = measure(directory, cfg, "po_mpc", seed, ResidualActions(po, residual))
        print("po_mpc", seed, row["held"], flush=True)
    ablations = {}
    for name in ("static_command", "swing_lqr"):
        ablations[name] = {}
        for seed in seeds:
            row = episode(
                "crane",
                name,
                seed,
                cfg,
                FixedSource(model, teacher=name == "swing_lqr"),
            )
            save(
                directory / "studies/crane/ablations/crane" / f"{name}-{seed}.json", row
            )
            ablations[name][seed] = endpoint(row, 20)
    save(training / "ablations.json", ablations)
