"""Offline identification, native replay training and frozen PO-MPC evaluation."""

from dataclasses import dataclass
from time import perf_counter

import gtsam
import gtsam_unstable as gu
import numpy as np


DISCOUNT = 0.99
TEMPERATURE = 0.75
MIN_STDDEV = 0.05


def widths_for(duration, dt):
    n = int(np.floor(duration / dt + 1.0e-10))
    widths = [dt] * n
    remaining = duration - dt * n
    if remaining > 1.0e-10:
        widths.append(remaining)
    return widths


def plant_transition(task, state, action, width, stats):
    """Hold a model action over a knot using the evaluation plant integrator."""
    terminal = task.terminal_cost(state)
    integrated = 0.0
    for dt in widths_for(width, task.control_dt):
        state, stage = task.step_cost(state, action, dt)
        integrated += stage
        ticks = task.physics_steps(dt)
        stats["physics_steps"] += ticks
        stats["collection_physics_steps"] += ticks
    stats["env_steps"] += 1
    stats["integrated_collection_cost"] += integrated
    return state, -(integrated + DISCOUNT * task.terminal_cost(state) - terminal)


def explore(task, seed, steps, widths, stats):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 109]))
    x = task.reset(seed)
    u = np.zeros(task.nu)
    episode = []
    for k in range(steps):
        # Sustained random controls visit motion regimes that isolated small
        # perturbations miss. Occasional independent draws identify the input effect.
        mean = 0.7 * u if rng.uniform() < 0.75 else np.zeros_like(u)
        sd = 0.65
        u = np.clip(mean + sd * rng.standard_normal(task.nu), -1.0, 1.0)
        nxt, reward = plant_transition(task, x, u, widths[k % len(widths)], stats)
        episode.append(
            (task.observation(x), u.copy(), reward, task.observation(nxt), mean, sd)
        )
        x = nxt
    return episode


@dataclass
class Encoding:
    center: np.ndarray
    scale: np.ndarray
    reward_center: float
    reward_scale: float

    @classmethod
    def fit(cls, episodes):
        states = np.arcsinh(
            np.vstack([y for ep in episodes for z in ep for y in (z[0], z[3])])
        )
        rewards = np.asarray([z[2] for ep in episodes for z in ep])
        return cls(
            np.mean(states, axis=0),
            np.maximum(0.15, np.std(states, axis=0)),
            float(np.mean(rewards)),
            max(1.0e-4, float(np.std(rewards))),
        )

    def state(self, y):
        return (np.arcsinh(y) - self.center) / self.scale

    def reward(self, r):
        return (r - self.reward_center) / self.reward_scale


@dataclass
class TrainedPO:
    task: object
    model: object
    encoding: Encoding
    horizon: int
    samples: int
    iterations: int
    knot_durations: np.ndarray
    sampling_profile: object = None

    def make_planner(self, method, test_seed, task=None):
        if method != "po_mpc":
            raise ValueError(f"Unknown PO-MPC evaluation mode {method}")
        return POController(self, task or self.task, test_seed)


class POController:
    def __init__(self, trained, task, seed):
        from learned import work

        self.trained, self.task = trained, task
        self.model = trained.model.fork(seed)
        self.stats = work()
        self.stats.update(
            model_horizon=trained.horizon,
            model_horizon_seconds=float(
                trained.knot_durations[: trained.horizon].sum()
            ),
        )
        self.previous = np.zeros((trained.horizon, task.nu))
        self.use_mean = False
        self.rng = np.random.default_rng(seed)

    def plan(self, state):
        t = self.trained
        profile = t.sampling_profile
        if self.stats["decisions"] and profile and profile.advance:
            from planners import advance_tape

            self.previous = advance_tape(
                t.knot_durations[: t.horizon], self.previous, self.task.decision_dt
            )
        elif self.stats["decisions"]:
            starts = np.r_[0.0, np.cumsum(t.knot_durations[: t.horizon - 1])]
            index = (
                np.searchsorted(
                    starts, starts + self.task.decision_dt + 1e-12, side="right"
                )
                - 1
            )
            self.previous = self.previous[index]
        encoded = t.encoding.state(self.task.observation(state))
        if profile:
            from planners import control_spread

            sigma = control_spread(self.task, state, profile.sigma, profile.scale_noise)
            sampler = gtsam.GaussianNoiseSampler(
                sigma**2 * np.eye(self.task.nu),
                t.samples,
                int(self.rng.integers(2**31)),
            )
            elites = max(1, t.samples // 4)
            plan = self.model.searchFrom(
                encoded,
                self.previous.T,
                sampler,
                elites,
                gtsam.EliteMPPI(elites, 1.0 / TEMPERATURE, MIN_STDDEV),
                t.iterations,
            )
            if plan.modelRollouts != profile.samples:
                raise ValueError("Incorrect PO-MPC online trajectory count")
        else:
            plan = self.model.planFrom(encoded, self.previous.T)
        self.previous = plan.mean.T.copy()
        controls = self.previous.copy()
        if not self.use_mean:
            controls[0] = plan.action
        self.stats["decisions"] += 1
        self.stats["model_rollouts"] += plan.modelRollouts
        self.stats["model_steps"] += plan.modelRollouts * t.horizon
        # The runner consumes only the first action. Extend the last control
        # for its fixed-width display/return contract beyond the learned horizon.
        tail = len(t.knot_durations) - t.horizon
        return (
            np.vstack([controls, np.tile(controls[-1], (tail, 1))])
            if tail
            else controls
        )


def model_errors(model, enc, holdout):
    n = len(enc.center)
    errors, baseline, rewards, model_rewards = [], [], [], []
    for y, u, r, nxt, _, _ in holdout:
        s, target = enc.state(y), enc.state(nxt)
        pred = model.predict(s, u)
        errors.append(pred[:n] - target)
        baseline.append(s - target)
        rewards.append(enc.reward(r))
        model_rewards.append(pred[n])
    rewards = np.asarray(rewards)
    return dict(
        state_rmse=float(np.sqrt(np.mean(np.square(errors)))),
        persistence_rmse=float(np.sqrt(np.mean(np.square(baseline)))),
        reward_rmse=float(np.sqrt(np.mean(np.square(model_rewards - rewards)))),
        mean_reward_baseline_rmse=float(np.sqrt(np.mean(np.square(rewards)))),
    )


def train_po(task, horizon, samples, seed, *, iterations, cycles, steps):
    from learned import work

    started = perf_counter()
    counts = work()
    counts["integrated_collection_cost"] = 0.0
    seeds = [
        int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(cycles)
    ]
    widths = np.asarray(task.knot_durations(horizon))
    warm_episodes = max(1, cycles // 3)
    warm = [explore(task, s, steps, widths, counts) for s in seeds[:warm_episodes]]
    enc = Encoding.fit(warm)
    # Frozen diagnostic starts are disjoint from training and from evaluation.
    diag = work()
    diag["integrated_collection_cost"] = 0.0
    diagnostics = [
        int(s.generate_state(1)[0])
        for s in np.random.SeedSequence([seed, 333]).spawn(4)
    ]
    holdout = [
        z for ds in diagnostics for z in explore(task, ds, min(steps, 20), widths, diag)
    ]
    per_iteration = samples // iterations
    p = gu.PolicyOptimizationMPCParams()
    request_horizon = horizon
    horizon = min(3, horizon)
    p.horizon, p.samples, p.iterations = horizon, per_iteration, iterations
    p.policySamples = p.elites = max(1, per_iteration // 4)
    p.hiddenSize, p.valueBins, p.valueLimit = 48, 51, 20.0
    p.minStddev, p.maxStddev, p.temperature, p.discount = (
        MIN_STDDEV,
        1.0,
        TEMPERATURE,
        DISCOUNT,
    )
    p.actionLimit = 1.0
    p.learnedPrior, p.forwardPriorKL = True, False
    p.seed, p.batchSize, p.replayCapacity = seed, min(16, steps), cycles * steps
    p.useAdam = True
    p.learningRate, p.targetMix = 0.001, 0.01
    p.warmupSteps = warm_episodes * steps
    p.updateInterval, p.reanalyzeInterval = 0, 10
    model = gu.PolicyOptimizationMPC(len(enc.center), task.nu, p)
    before = model_errors(model, enc, holdout)
    for ep in warm:
        for y, u, r, nxt, mean, sd in ep:
            plan = gu.PolicyOptimizationPlan()
            plan.action = u
            plan.mean = np.tile(mean[:, None], (1, horizon))
            plan.stddev = np.full((task.nu, horizon), sd)
            model.observe(enc.state(y), plan, enc.reward(r), enc.state(nxt), False)
        model.reset()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 404]))
    searches = 0
    for episode_seed in seeds[warm_episodes:]:
        x = task.reset(episode_seed)
        for k in range(steps):
            y = enc.state(task.observation(x))
            plan = model.plan(y)
            searches += 1
            # The authors use an elite for evaluation and add the final planner
            # standard deviation as action noise only during data collection.
            u = np.clip(
                plan.action + plan.stddev[:, 0] * rng.standard_normal(task.nu),
                -1.0,
                1.0,
            )
            plan.action = u
            nxt, r = plant_transition(task, x, u, widths[k % len(widths)], counts)
            model.observe(
                y, plan, enc.reward(r), enc.state(task.observation(nxt)), False
            )
            x = nxt
        model.reset()
        model.train(steps)
    if cycles == warm_episodes:
        model.train(
            steps
        )  # Even the one-cycle smoke configuration fits its actor/prior.
    updates = (cycles - warm_episodes) * steps if cycles > warm_episodes else steps
    after = model_errors(model, enc, holdout)
    reanalyses = (
        updates + p.warmupSteps
    ) // p.reanalyzeInterval - p.warmupSteps // p.reanalyzeInterval
    counts.update(
        training_episode_seeds=seeds,
        training_cycles=cycles,
        collection_steps_per_cycle=steps,
        horizon_knots=request_horizon,
        model_horizon=horizon,
        model_horizon_seconds=float(widths[:horizon].sum()),
        optimizer="Adam",
        candidate_budget_per_decision=samples,
        candidates_per_online_iteration=per_iteration,
        iterations=iterations,
        native_gradient_updates=updates + p.warmupSteps,
        replay_size=model.replaySize(),
        model_rollouts=searches * per_iteration * iterations,
        model_steps=searches * per_iteration * iterations * horizon,
        reanalysis_batches=reanalyses,
        additional_reanalysis_model_rollouts_bounds=[
            reanalyses * per_iteration * iterations,
            reanalyses * horizon * per_iteration * iterations,
        ],
        native_rng="Per-test-seed native fork sharing a single fitted snapshot.",
        training_reward="-(integrated running cost + discount * next terminal potential - current terminal potential), centered and scaled on warm data",
        reward_center=enc.reward_center,
        reward_scale=enc.reward_scale,
        observation_transform="arcsinh followed by training-only mean/std, floor 0.15",
        reward_discount=p.discount,
        value_limit=p.valueLimit,
        value_bins=p.valueBins,
        batch_size=p.batchSize,
        warmup_transitions=p.warmupSteps,
        hidden_units=p.hiddenSize,
        learned_prior=True,
        reanalysis_interval=p.reanalyzeInterval,
        learning_rate=p.learningRate,
        target_mix=p.targetMix,
        knot_durations=widths.tolist(),
        model_validation_before=before,
        model_validation_after=after,
        diagnostic_seeds=diagnostics,
        diagnostic_physics_steps=diag["physics_steps"],
        diagnostic_transitions=len(holdout),
        wall_seconds=perf_counter() - started,
    )
    counts["physics_steps"] += diag["physics_steps"]
    return (
        TrainedPO(task, model, enc, horizon, per_iteration, iterations, widths),
        counts,
    )
