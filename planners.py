"""GTSAM planners for the Kurtz benchmark. All controls in this module are normalized."""

from threading import Lock

import numpy as np
import gtsam


METHODS = (
    "MPPI",
    "CEM",
    "PredictiveSampling",
    "EliteMPPI",
    "TsallisMPPI",
    "ColoredMPPI",
    "NLN-MPPI",
    "SmoothMPPI",
    "PiecewiseMPPI",
    "Primitives",
    "TubeMPPI",
    "RobustMPPI",
)
SIGMA = 0.35


def advance_tape(widths, actions, elapsed):
    """Average the shifted zero-order-hold tape over each new knot interval."""
    widths = np.asarray(widths)
    if elapsed < 0:
        raise ValueError("Negative elapsed time")
    if elapsed <= min(widths):
        following = np.vstack((actions[1:], actions[-1:]))
        return actions + (elapsed / widths[:, None]) * (following - actions)
    edges = np.r_[0.0, np.cumsum(widths)]
    times = edges + elapsed
    knots = np.minimum(
        np.searchsorted(edges, times, side="right") - 1, len(actions) - 1
    )
    integral = np.vstack(
        (np.zeros(actions.shape[1]), np.cumsum(actions * widths[:, None], axis=0))
    )
    shifted = integral[knots] + (times - edges[knots])[:, None] * actions[knots]
    return np.diff(shifted, axis=0) / widths[:, None]


def control_spread(task, state, sigma, scale_noise):
    """Use the cart-pole state residual to reduce exploration near upright."""
    if scale_noise:
        residual = np.sqrt(task.cost(state, np.zeros(task.nu)))
        return sigma * np.clip(residual, 0.01, 1.0)
    return sigma


def search_batch(proposal, rule, nominal, dt, iterations, score, bounded=False):
    """Send each packed control batch through MuJoCo in one call."""
    state = proposal.initialize(nominal)
    initial = gtsam.Values()
    for _ in range(iterations):
        batch = proposal.sample(state, initial, dt, rule.includesIncumbent())
        if bounded:
            batch.controls = np.clip(batch.controls, -1, 1)
        rule.apply(proposal, state, batch, score(batch.controls))
    return state.mean


def search_components(
    method, covariance, samples, horizon, seed, mppi_beta=1.0, tsallis_cutoff=2.0,
    piecewise_segments=None,
):
    elites = max(1, samples // 4)
    if method == "ColoredMPPI":
        return gtsam.ColoredNoiseProposal(covariance, samples, 2.0, seed), gtsam.MPPI(
            mppi_beta
        )
    if method == "NLN-MPPI":
        return gtsam.NormalLognormalProposal(
            covariance, samples, 0.6, seed
        ), gtsam.MPPI(mppi_beta)
    if method == "PiecewiseMPPI":
        if piecewise_segments is None:
            piecewise_segments = max(1, horizon // 3)
        return gtsam.PiecewiseLinearProposal(
            covariance, samples, piecewise_segments, seed
        ), gtsam.MPPI(mppi_beta)
    rules = {
        "MPPI": gtsam.MPPI(mppi_beta),
        "CEM": gtsam.CEM(elites, 0.05 * SIGMA),
        "PredictiveSampling": gtsam.PredictiveSampling(),
        "EliteMPPI": gtsam.EliteMPPI(elites, mppi_beta, 0.05 * SIGMA),
        "TsallisMPPI": gtsam.TsallisMPPI(tsallis_cutoff, 2.0, mppi_beta),
    }
    return gtsam.GaussianProposal(covariance, samples, seed), rules[method]


def calibrate_costs(task, state, horizon):
    """Estimate a common objective scale on eight reproducible initial plans."""
    candidates = np.clip(
        SIGMA * np.random.default_rng(2026).normal(size=(8, horizon, task.nu)),
        -1.0,
        1.0,
    )
    candidates[0] = 0.0
    values = np.asarray(task.batch_scores(state, candidates), dtype=float).reshape(8)
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite MuJoCo costs during temperature calibration")
    return float(
        max(
            np.quantile(values, 0.85) - np.quantile(values, 0.15),
            1.0e-6 * abs(values[0]),
            1.0e-8,
        )
    ), float(values[0])


class Planner:

    def __init__(
        self,
        method,
        task,
        horizon,
        samples,
        seed,
        iterations,
        *,
        sigma=SIGMA,
        advance=False,
        scale_noise=False,
        exact_budget=False,
        mppi_beta=1.0,
        tsallis_cutoff=2.0,
        piecewise_segments=None,
    ):
        if method not in METHODS or min(horizon, samples, iterations) <= 0:
            raise ValueError("Unknown planner or invalid budget")
        self.sigma, self.advance, self.scale_noise = sigma, advance, scale_noise
        self.mppi_beta = mppi_beta
        self.tsallis_cutoff = tsallis_cutoff
        self.piecewise_segments = (
            max(1, horizon // 3) if piecewise_segments is None else piecewise_segments
        )
        self.exact_budget = exact_budget
        self.method, self.task, self.h, self.seed = method, task, horizon, seed
        self.samples, self.iterations, self.nu = samples, iterations, task.nu
        self.durations = np.asarray(task.knot_durations(horizon), dtype=float)
        self.edges = np.r_[0.0, np.cumsum(self.durations)]
        self.ticks = np.rint(self.durations / task.dt).astype(int)
        self.warm = np.zeros((horizon, self.nu))
        self.scale = None
        self.stats = dict(
            physics_steps=0,
            horizon_physics_steps=0,
            graph_scores=0,
            rollouts=0,
            decisions=0,
            calibration_rollouts=0,
            feedback_physics_steps=0,
            sensor_readout_steps=0,
            reference_physics_steps=0,
        )
        self.rng = np.random.default_rng(seed)
        self.last_nominal = None
        self.last_alternative = None
        self.last_nominal_plan = None
        self.base_cost = None
        if method in ("TubeMPPI", "RobustMPPI", "Primitives", "SmoothMPPI"):
            self._advanced_setup()

    def warm_start_rollouts(self):
        """Number of complete trajectories reserved for selecting the initial tape."""
        return 0

    def prepare_warm_start(self, x):
        """Allow a task-specific planning prior to initialize the native search."""

    def _advanced_setup(self):
        counts = {
            "SmoothMPPI": self.iterations,
            "TubeMPPI": 2 * self.iterations,
            "Primitives": 2 * self.iterations,
            "RobustMPPI": 3 + 2 * self.iterations,
        }
        n = max(
            2 if self.method == "Primitives" else 1, self.samples // counts[self.method]
        )
        if self.exact_budget:
            # Reserve the returned trajectories, plus robust's warm-plan threshold.
            overhead = {
                "TubeMPPI": 2,
                "RobustMPPI": 3,
                "Primitives": 2,
                "SmoothMPPI": 1,
            }
            n, remainder = divmod(
                self.samples - overhead[self.method] - self.warm_start_rollouts(),
                counts[self.method],
            )
            if remainder or n < (2 if self.method == "Primitives" else 1):
                raise ValueError(
                    "Budget cannot be distributed across native search branches"
                )
        self._work_lock = Lock()
        self.branch_samples = n
        self.X = [gtsam.symbol("x", i) for i in range(self.h + 1)]
        self.U = [gtsam.symbol("u", i) for i in range(self.h)]
        # The wrapped Euler operation adds a full MuJoCo transition difference.
        self.planner = gtsam.SamplingPlannerVectorVector(self.X, self.U, 1.0)
        self.native = gtsam.MPPITracking(
            SIGMA**2 * np.eye(self.nu), n, self.mppi_beta, self.seed
        )
        self.graph = gtsam.NonlinearFactorGraph()

        def error(factor, values, jacobians):
            z = values.atVector(self.X[-1])
            self.stats["graph_scores"] += 1
            value = (z[-2] + self.task.terminal_cost(z[:-2])) / self.scale
            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid trajectory cost")
            return np.array([np.sqrt(2.0 * value)])

        self.graph.add(
            gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(1), [self.X[-1]], error)
        )

    def _batched_work(self, n):
        self.stats["rollouts"] += n
        self.stats["graph_scores"] += n
        readout = n if self.task.sensors else 0
        self.stats["sensor_readout_steps"] += readout
        self.stats["horizon_physics_steps"] += int(n * self.ticks.sum())
        self.stats["physics_steps"] += int(n * self.ticks.sum()) + readout

    def _score_batch(self, x, packed):
        u = np.clip(packed.T.reshape(-1, self.h, self.nu), -1.0, 1.0)
        self._batched_work(len(u))
        values = np.asarray(self.task.batch_scores(x, u), dtype=float) / self.scale
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite batch scores")
        return values

    def _field(self, z, u):
        k = int(round(z[-1]))
        duration = self.durations[k]
        x, cost = self.task.step_cost(z[:-2], np.clip(u, -1.0, 1.0), duration)
        # Native rollout workers can enter the Python callback concurrently.
        steps = int(self.ticks[k])
        with self._work_lock:
            self.stats["physics_steps"] += steps
            self.stats["horizon_physics_steps"] += steps
            self.stats["rollouts"] += int(k == 0)
        return np.r_[np.asarray(x) - z[:-2], cost, 1.0]

    def _values(self, x, controls):
        v = gtsam.Values()
        z = np.r_[x, 0.0, 0.0]
        for k in self.X:
            v.insert(k, z)
        for k, u in zip(self.U, controls):
            v.insert(k, u)
        return v

    def _actions(self, v):
        return np.clip(np.stack([v.atVector(k) for k in self.U]), -1.0, 1.0)

    def _shift(self, actions, elapsed):
        if self.advance:
            return advance_tape(self.durations, actions, elapsed)
        indices = np.searchsorted(
            self.edges[1:], self.edges[:-1] + elapsed + 1e-12, side="right"
        )
        return actions[np.minimum(indices, self.h - 1)]

    def _tracking(self, x, action):
        # Linearized finite-duration input sensitivity in the MuJoCo tangent
        # space, with one damped least-squares feedback step at each knot.
        duration = self.durations[0]
        eps = 0.03
        columns = []
        for i in range(self.nu):
            hi, lo = action.copy(), action.copy()
            hi[i] = min(1.0, hi[i] + eps)
            lo[i] = max(-1.0, lo[i] - eps)
            xhi = self.task.step(x, hi, duration)
            xlo = self.task.step(x, lo, duration)
            columns.append(self.task.diff_state(xhi, xlo) / (hi[i] - lo[i]))
        b = np.column_stack(columns)
        reg = max(1.0e-6, 0.05 * np.sum(b * b) / self.nu)
        gain = np.linalg.solve(b.T @ b + reg * np.eye(self.nu), b.T)
        steps = int(2 * self.nu * self.ticks[0])
        self.stats["physics_steps"] += steps
        self.stats["feedback_physics_steps"] += steps

        def feedback(k, actual, nominal, u):
            corrected = u - gain @ self.task.diff_state(actual[:-2], nominal[:-2])
            return np.clip(corrected, -1.0, 1.0) - u

        return feedback

    def reference_warm_start(self, shifted):
        """Initial controls for prediction from the tracked reference state."""
        return shifted

    def _advanced(self, x, elapsed):
        measured = self._values(x, self.warm)
        reference_plan = (
            self.last_nominal_plan if self.last_nominal is not None else self.warm
        )
        shifted = (
            self._shift(reference_plan, elapsed)
            if self.last_nominal is not None
            else self.warm
        )
        shifted = self.reference_warm_start(shifted)
        if self.method == "Primitives":
            alternate = (
                self._shift(self.last_alternative, elapsed)
                if self.last_alternative is not None
                else self.warm
            )
            result = self.native.primitives(
                self.planner,
                self.graph,
                measured,
                self._values(x, alternate),
                self._field,
                self.piecewise_segments,
                2.0,
                0.0,
                self.iterations,
                self.iterations,
                0.0,
                np.zeros((self.nu, self.h)),
            )
            self.last_alternative = self._actions(result.actual)
            selected = result.nominal
        else:
            feedback = self._tracking(x, self.warm[0])
            stride = min(
                self.h,
                int(np.searchsorted(self.edges[1:], elapsed + 1e-12, side="right")),
            )
            if self.last_nominal is None:
                prior = measured
                predicted = x
                stride = 0
            else:
                # Reconstruct the precise nominal start at the control decision
                # time from the previously optimized open-loop sequence.
                predicted = self.last_nominal.atVector(self.X[stride])[:-2]
                remaining = max(0.0, elapsed - self.edges[stride])
                if remaining > 1e-12:
                    predicted = self.task.step(
                        predicted,
                        reference_plan[min(stride, self.h - 1)],
                        remaining,
                    )
                    steps = self.task.physics_steps(remaining)
                    self.stats["physics_steps"] += steps
                    self.stats["reference_physics_steps"] += steps
                prior = self._values(
                    self.last_nominal.atVector(self.X[0])[:-2] if stride else predicted,
                    shifted if self.advance and not stride else reference_plan,
                )
                prior.update(self.X[stride], np.r_[predicted, 0.0, 0.0])
            if self.method == "TubeMPPI":
                result = self.native.tube(
                    self.planner,
                    self.graph,
                    self._values(predicted, shifted),
                    measured,
                    self._field,
                    feedback,
                    0.0,
                    self.iterations,
                )
            else:
                if self.stats["decisions"] == 0 and not self.exact_budget:
                    threshold = self.base_cost / self.scale + 1.0
                else:
                    self._batched_work(1)
                    threshold = (
                        float(self.task.batch_scores(x, self.warm[None])[0])
                        / self.scale
                        + 1.0
                    )
                result = self.native.robust(
                    self.planner,
                    self.graph,
                    prior,
                    measured,
                    self._field,
                    feedback,
                    threshold,
                    3,
                    stride,
                    self.iterations,
                    0.01 * np.eye(self.nu),
                )
            selected = result.actual
        self.last_nominal = result.nominal
        self.last_nominal_plan = self._actions(result.nominal)
        return self._actions(selected)

    def _search_controls(self, x, proposal, rule):
        return search_batch(
            proposal, rule, self.warm.T, self.edges[-1] / self.h,
            self.iterations, lambda packed: self._score_batch(x, packed),
        ).T

    def plan(self, state):
        x = np.asarray(state, dtype=float)
        elapsed = getattr(self.task, "decision_dt", self.task.control_dt)
        if self.scale is None:
            self.scale, self.base_cost = calibrate_costs(self.task, x, self.h)
            self._batched_work(8)
            self.stats["calibration_rollouts"] += 8
        before = self.stats["rollouts"]
        sigma = control_spread(self.task, x, self.sigma, self.scale_noise)
        if self.stats["decisions"]:
            self.warm = self._shift(self.warm, elapsed)
        self.prepare_warm_start(x)
        if self.method == "SmoothMPPI":
            # The planner's unit Euler step realizes one complete simulator knot.
            # Scale derivative noise in those same units to give physical spread SIGMA.
            proposal = gtsam.SmoothControlProposal(
                sigma**2 * np.eye(self.nu),
                self.branch_samples,
                int(self.rng.integers(1, 2**31)),
            )
            # Run the Python simulator on the caller. Preserve the unit-step
            # integration used by the graph-based tracking variants.
            step = gtsam.discreteTransition(lambda z, u: z + self._field(z, u))
            result = self.planner.optimize(
                self.graph,
                self._values(x, self.warm),
                step,
                proposal,
                gtsam.MPPI(self.mppi_beta),
                self.iterations,
            )
            u = self._actions(result)
        elif hasattr(self, "native"):
            if self.scale_noise or self.sigma != SIGMA:
                self.native = gtsam.MPPITracking(
                    sigma**2 * np.eye(self.nu),
                    self.branch_samples,
                    self.mppi_beta,
                    int(self.rng.integers(1, 2**31)),
                )
            u = self._advanced(x, elapsed)
        else:
            proposal, rule = search_components(
                self.method,
                sigma**2 * np.eye(self.nu),
                max(1, self.samples // self.iterations),
                self.h,
                int(self.rng.integers(1, 2**31)),
                self.mppi_beta,
                self.tsallis_cutoff,
                self.piecewise_segments,
            )
            u = self._search_controls(x, proposal, rule)
        self.warm = np.clip(u, -1.0, 1.0)
        if self.exact_budget and self.stats["rollouts"] - before != self.samples:
            raise RuntimeError(
                f"{self.method}: {self.stats['rollouts'] - before} trajectories, expected {self.samples}"
            )
        self.stats["decisions"] += 1
        return self.warm.copy()


def make_planner(method, task, horizon, samples, seed, *, iterations=1):
    return Planner(method, task, horizon, samples, seed, iterations)
