"""CPU learning and frozen evaluation of GTSAM's GPC, GPC+ and PO-MPC.

All controls are normalized. MuJoCo supplies collection transitions and the
published running/terminal costs. Online GPC+ scores MuJoCo trajectories;
direct GPC and PO-MPC use only a flow and a learned world model, respectively.
"""

from dataclasses import dataclass
from time import perf_counter

import gtsam
import gtsam_unstable as gu
import numpy as np


FLOW_STEPS = 10


def observation(task, state):
    # Fixed invertible compression for velocities and distances on different
    # scales. This transform does not fit statistics on evaluation states.
    return np.arcsinh(np.asarray(task.observation(state), dtype=float))


def work():
    return dict(
        decisions=0,
        physics_steps=0,
        horizon_physics_steps=0,
        sensor_readout_steps=0,
        collection_physics_steps=0,
        graph_scores=0,
        calibration_rollouts=0,
        simulator_rollouts=0,
        rollouts=0,
        env_steps=0,
        model_rollouts=0,
        model_steps=0,
        flow_trajectories=0,
        flow_steps=0,
    )


class ResidualActions:
    """Apply the same residual-action coordinates in model training and on the plant."""

    def __init__(self, trained, model):
        self.trained, self.model = trained, model

    def make_planner(self, method, seed, task):
        search = self.trained.make_planner(method, seed, self.model)
        nominal_flow = method == "po_mpc"
        if nominal_flow:
            search.use_mean = True
        return ResidualController(self.model, search, nominal_flow)


class ResidualController:
    def __init__(self, model, search, nominal_flow):
        self.model, self.search, self.nominal_flow = model, search, nominal_flow
        self.stats = search.stats

    def plan(self, state):
        controls = self.model.commands(state, self.search.plan(state))
        if self.nominal_flow:
            self.stats["flow_trajectories"] += 1
            self.stats["flow_steps"] += FLOW_STEPS
        return controls


def record_scores(stats, task, count):
    stats["graph_scores"] += count
    stats["simulator_rollouts"] += count
    stats["rollouts"] += count
    horizon_steps = count * round(task.horizon / task.dt)
    readout_steps = count if task.sensors else 0
    stats["horizon_physics_steps"] += horizon_steps
    stats["sensor_readout_steps"] += readout_steps
    stats["physics_steps"] += horizon_steps + readout_steps


def score_raw(task, state, packed, horizon, stats):
    controls = np.clip(packed.T.reshape(-1, horizon, task.nu), -1.0, 1.0)
    costs = np.asarray(task.batch_scores(state, controls), dtype=float)
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite simulator trajectory cost during GPC search")
    record_scores(stats, task, len(controls))
    return costs


def collect_step(task, state, action, duration, stats):
    next_state, cost = task.step_cost(state, np.clip(action, -1.0, 1.0), duration)
    stats["env_steps"] += 1
    ticks = task.physics_steps(duration)
    stats["collection_physics_steps"] += ticks
    stats["physics_steps"] += ticks
    stats["integrated_collection_cost"] += float(cost)
    return next_state, float(cost)


def shifted(task, plan, elapsed):
    # Recede by elapsed physical time, including fractional knot intervals and
    # the rounded physics tick widths of the published spline knots.
    starts = np.r_[0.0, np.cumsum(task.knot_durations(len(plan)))[:-1]]
    index = np.searchsorted(starts, starts + elapsed + 1e-12, side="right") - 1
    return plan[np.minimum(index, len(plan) - 1)].copy()


# Physical Gaussian action spread and offline (Gaussian, flow) training populations
# in the paper's pinned example scripts and Table III.
GPC_TASK = {
    "pendulum": (0.1, 8, 2),
    "cart_pole": (0.1, 8, 2),
    "double_cart_pole": (0.3, 16, 16),
    "push_t": (0.4, 128, 32),
    "walker": (0.3, 16, 16),
    "crane": (0.05, 4, 2),
    "humanoid": (1.0, 32, 32),
}


@dataclass
class TrainedGPC:
    task: object
    model: object
    horizon: int
    samples: int
    iterations: int
    center: np.ndarray
    spread: np.ndarray
    sigma: np.ndarray
    proposal_warm_start: float = 0.0
    direct_warm_start: float = 1.0
    sampling_profile: object = None

    def condition(self, task, state):
        return (observation(task, state) - self.center) / self.spread

    def flow_from_source(self, condition, source):
        """Run the deployed flow from an explicit, normalized control seed."""
        return np.clip(
            self.model.generate(condition, source.T, 1.0, FLOW_STEPS).T, -1.0, 1.0
        )

    def make_planner(self, method, test_seed, task=None):
        if method not in ("gpc", "gpc_plus"):
            raise ValueError(f"Unknown GPC mode {method}")
        return GPCController(
            self, method, self.task if task is None else task, test_seed
        )


class GPCController:
    def __init__(self, trained, method, task, seed):
        self.trained, self.task, self.method = trained, task, method
        self.rng = np.random.default_rng(seed)
        self.previous = np.zeros((trained.horizon, task.nu))
        self.stats = work()

    def plan(self, state):
        t, task, stats = self.trained, self.task, self.stats
        profile = t.sampling_profile
        if stats["decisions"]:
            if profile and profile.advance:
                from planners import advance_tape

                self.previous = advance_tape(
                    task.knot_durations(t.horizon), self.previous, task.decision_dt
                )
            else:
                self.previous = shifted(task, self.previous, task.decision_dt)
        y = t.condition(task, state)
        if self.method == "gpc":
            # Warm-start draws come from this episode's RNG, leaving the policy frozen.
            source = t.direct_warm_start * self.previous
            if t.direct_warm_start < 1.0:
                source += (1.0 - t.direct_warm_start) * self.rng.normal(
                    size=source.shape
                )
            chosen = t.flow_from_source(y, source)
            flows = 1
        else:
            from planners import control_spread, search_batch

            policy_samples = t.samples // 2
            sigma = (
                control_spread(task, state, profile.sigma, profile.scale_noise)
                * np.ones(task.nu)
                if profile
                else t.sigma
            )
            proposal = gu.GPCProposal(
                t.model,
                y,
                np.diag(sigma**2),
                t.samples - policy_samples,
                policy_samples,
                t.proposal_warm_start,
                FLOW_STEPS,
                int(self.rng.integers(0, 2**31)),
            )
            chosen = search_batch(
                proposal,
                gtsam.PredictiveSampling(),
                self.previous.T,
                task.horizon / t.horizon,
                t.iterations,
                lambda batch: score_raw(task, state, batch, t.horizon, stats),
                bounded=True,
            ).T
            flows = policy_samples * t.iterations
            if (
                profile
                and stats["rollouts"] != (stats["decisions"] + 1) * profile.samples
            ):
                raise ValueError("Incorrect GPC+ online trajectory count")
        stats["flow_trajectories"] += flows
        stats["flow_steps"] += flows * FLOW_STEPS
        self.previous = np.clip(chosen, -1.0, 1.0)
        stats["decisions"] += 1
        return self.previous.copy()


def train_gpc(
    task,
    horizon,
    per_iteration,
    iterations,
    cycles,
    steps,
    train_seed,
    stats,
    gpc_envs=None,
    on_collection_tick=None,
):
    start = perf_counter()
    physical_sigma, gaussian, policies = GPC_TASK[task.task_id]
    sigma = 2 * physical_sigma / (task.hi - task.lo)
    rng = np.random.default_rng(train_seed)
    envs = max(1, min(12, steps // 3)) if gpc_envs is None else gpc_envs
    if not isinstance(envs, int) or envs < 1:
        raise ValueError("GPC needs a positive number of training environments")
    seeds = rng.integers(0, 2**32, (cycles, envs), dtype=np.uint32)
    nx = len(observation(task, task.reset(int(seeds[0, 0]))))
    d = horizon * task.nu
    hidden = max(64, 2 * d)
    model = gu.GenerativePredictiveControl(nx, task.nu, horizon, hidden, train_seed)
    # The released hybrid demos use a narrower local population on Push-T
    # and G1 and partial warm starts on their flow candidates.
    online_sigma, online_warm = {
        "push_t": (0.1, 0.5),
        "walker": (0.3, 0.5),
        "humanoid": (0.5, 0.9),
    }.get(task.task_id, (physical_sigma, 0.0))
    t = TrainedGPC(
        task,
        model,
        horizon,
        per_iteration,
        iterations,
        np.zeros(nx),
        np.ones(nx),
        2 * online_sigma / (task.hi - task.lo),
        online_warm,
    )
    replay_obs, replay_old, replay_target = [], [], []
    teacher = gtsam.PredictiveSampling()
    count = gaussian + policies
    teacher_iterations = min(iterations, max(1, int(np.ceil(per_iteration / count))))
    # Native MuJoCo materializes all states and sensors along each horizon.
    # Chunk large environment batches when their rollout arrays exceed 64 MiB.
    fields = task.nphysics + task.model.nsensordata + 2 * (task.nu + task.nmocap)
    bytes_per_env = 8 * count * (1 + round(task.horizon / task.dt)) * fields
    score_batch_envs = max(1, min(envs, (64 * 1024**2) // bytes_per_env))
    losses, fractions, improvements, updates = [], [], [], 0
    student_draws = 0
    batch = min(64, envs * steps)
    rate = 0.001
    # Longer holds expose steady-state and recovery data even in short CPU
    # collection episodes. At least one group uses the true execution interval.
    max_stride = max(
        1,
        min(
            round(task.horizon / horizon / task.decision_dt),
            round(4.0 / steps / task.decision_dt),
        ),
    )
    strides = np.rint(np.linspace(1, max_stride, envs)).astype(int)
    hold = strides * task.decision_dt
    for cycle in range(cycles):
        states = [task.reset(int(s)) for s in seeds[cycle]]
        nominal = np.zeros((envs, horizon, task.nu))
        student = np.zeros_like(nominal)
        policy_wins, improvement = 0, 0.0
        for k in range(steps):
            obs = np.array([observation(task, x) for x in states])
            y = (obs - t.center) / t.spread
            targets = nominal
            for search_step in range(teacher_iterations):
                local = targets[:, None] + sigma * rng.normal(
                    size=(envs, gaussian, horizon, task.nu)
                )
                local[:, 0] = targets
                flow = np.array(
                    [
                        model.candidates(
                            z, u.T, 0, policies, 0.0, 0.0, FLOW_STEPS
                        ).T.reshape(policies, horizon, task.nu)
                        for z, u in zip(y, targets)
                    ]
                )
                controls = np.clip(np.concatenate((local, flow), axis=1), -1.0, 1.0)
                # Score and store identical bounded candidates for supervision.
                scores = np.concatenate(
                    [
                        task.batch_scores(
                            np.asarray(states[j : j + score_batch_envs]),
                            controls[j : j + score_batch_envs],
                        )
                        for j in range(0, envs, score_batch_envs)
                    ]
                )
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite GPC teacher rollout score")
                if search_step == 0:
                    initial_cost = scores[:, 0]
                idx = np.array([teacher.weights(row).argmax() for row in scores])
                targets = controls[np.arange(envs), idx]
                record_scores(stats, task, envs * count)
            improvement += np.sum(initial_cost - scores[np.arange(envs), idx])
            replay_obs.append(obs)
            replay_old.append(nominal.reshape(envs, d).copy())
            replay_target.append(targets.reshape(envs, d).copy())
            policy_wins += int(np.count_nonzero(idx >= gaussian))
            # Relabel learner-visited states in half of later trajectories.
            # The other environments supply teacher stabilization trajectories.
            for i, (x, u) in enumerate(zip(states, targets)):
                if cycle and (cycle + i) % 2:
                    student_plan = np.clip(
                        model.generate(
                            y[i], student[i].T, t.direct_warm_start, FLOW_STEPS
                        ).T,
                        -1.0,
                        1.0,
                    )
                    action = student_plan[0]
                    student[i] = shifted(task, student_plan, float(hold[i]))
                    student_draws += 1
                else:
                    action = u[0]
                ticks = round(hold[i] / task.control_dt)
                for _ in range(ticks):
                    x = collect_step(task, x, action, task.control_dt, stats)[0]
                    if on_collection_tick is not None:
                        on_collection_tick(int(seeds[cycle, i]), x)
                states[i] = x
                nominal[i] = shifted(task, u, float(hold[i]))
        raw = np.concatenate(replay_obs)
        if cycle == 0:
            t.center = raw.mean(0)
            t.spread = np.maximum(raw.std(0), 0.15)
        xfit = ((raw - t.center) / t.spread).T
        old = np.concatenate(replay_old).T
        target = np.concatenate(replay_target).T
        gradient_steps = min(2400, max(40, round(40 * len(raw) / batch)))
        loss = model.fitAdamW(xfit, old, target, gradient_steps, batch, rate, 2.0)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite native flow matching loss")
        losses.append(loss)
        fractions.append(policy_wins / (envs * steps))
        improvements.append(float(improvement / (envs * steps)))
        updates += gradient_steps
    # Figure 3b's intermediate warm start is an inference setting. Hold training
    # fixed so the direct policy and warm-start study evaluate the same model.
    if task.task_id == "double_cart_pole":
        t.direct_warm_start = 0.5
    flows = cycles * envs * steps * policies * teacher_iterations + student_draws
    stats.update(
        training_episode_seeds=seeds.astype(int).ravel().tolist(),
        training_environments_per_cycle=envs,
        on_policy_collection_steps=student_draws,
        collection_decisions=cycles * envs * steps,
        score_batch_environments=score_batch_envs,
        collection_hold_ticks=np.rint(hold / task.control_dt).astype(int).tolist(),
        teacher_rule="Predictive sampling of bounded controls, including the incumbent",
        gaussian_samples=gaussian,
        policy_samples=policies,
        physical_exploration_stddev=physical_sigma,
        normalized_exploration_stddev=sigma.tolist(),
        flow_integration_steps=FLOW_STEPS,
        collection_policy_warm_start_fraction=1.0,
        direct_warm_start_fraction=t.direct_warm_start,
        proposal_warm_start_fraction=t.proposal_warm_start,
        online_physical_exploration_stddev=online_sigma,
        online_normalized_exploration_stddev=t.sigma.tolist(),
        gaussian_samples_per_online_iteration=per_iteration - per_iteration // 2,
        policy_samples_per_online_iteration=per_iteration // 2,
        replay_size=len(xfit.T),
        observation_center=t.center.tolist(),
        observation_spread=t.spread.tolist(),
        native_gradient_updates=updates,
        losses=losses,
        teacher_policy_win_fraction=fractions,
        teacher_cost_reduction=improvements,
        max_target_amplitude=float(np.max(np.abs(target))),
        native_collection_search_iterations=teacher_iterations,
        optimizer="AdamW",
        learning_rate=rate,
        hidden_units=hidden,
        minibatch_size=batch,
        cosine_weight=2.0,
        flow_trajectories=flows,
        flow_steps=flows * FLOW_STEPS,
        wall_seconds=perf_counter() - start,
    )
    return t, stats


def train_learned(
    task,
    method,
    horizon,
    samples,
    train_seed,
    *,
    iterations=1,
    cycles=2,
    steps=8,
    gpc_envs=None,
    on_collection_tick=None,
):
    """Fit a native learner, returning (frozen planner factory, offline-work metadata)."""
    if min(horizon, samples, iterations, cycles, steps) < 1:
        raise ValueError(
            "Positive horizon, candidate count, iterations and training budgets required"
        )
    per_iteration = samples // iterations
    if per_iteration < 2:
        raise ValueError(
            "The mixed learned proposals require at least two candidates per iteration"
        )
    if method == "po_mpc":
        from po_learning import train_po

        return train_po(
            task,
            horizon,
            samples,
            train_seed,
            iterations=iterations,
            cycles=cycles,
            steps=steps,
        )
    stats = dict(
        work(),
        integrated_collection_cost=0.0,
        training_cycles=cycles,
        collection_steps_per_cycle=steps,
        horizon_knots=horizon,
        candidate_budget_per_decision=samples,
        candidates_per_online_iteration=per_iteration,
        iterations=iterations,
        observation_transform="elementwise arcsinh of the task observation",
    )
    if method == "gpc":
        return train_gpc(
            task,
            horizon,
            per_iteration,
            iterations,
            cycles,
            steps,
            train_seed,
            stats,
            gpc_envs,
            on_collection_tick,
        )
    raise ValueError(f"Unknown learning algorithm {method}")
