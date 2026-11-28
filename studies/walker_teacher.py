"""Train a walker-specific observation encoder and a demonstration policy offline.

The actor is initialized from MPPI demonstrations, then refined with TD3.
Only the native flow produces the direct GPC evaluation actions.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from copy import deepcopy

import mujoco
import numpy as np
import torch
from torch import nn

from tasks import Task

DEMONSTRATIONS = range(14000, 14048)
VALIDATION = range(45000, 45024)
DISTILLATION = range(58000, 58128)
TEACHER_SEED = 54136
UPDATES = 18001
CONTROL_TICKS = 1000


def network(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, outputs),
    )


def observations(data):
    """Batch the public walker observation, excluding horizontal translation."""
    q = np.stack([d.qpos for d in data])
    v = np.stack([d.qvel for d in data])
    return np.column_stack((np.cos(q[:, 2]), np.sin(q[:, 2]), q[:, 0], q[:, 3:], v))


def training_reward(obs, controls):
    upright = np.exp(
        -18 * np.maximum(1.12 - (1.3 + obs[:, 2]), 0) ** 2 - 8 * (1 - obs[:, 0])
    )
    speed = np.exp(-0.8 * (obs[:, 10] - 1.5) ** 2)
    return upright * (0.35 + 1.6 * speed) - 0.015 * (controls**2).mean(axis=1)


def load_physical_state(task, data, q, v):
    mujoco.mj_resetData(task.model, data)
    data.qpos[:], data.qvel[:] = q, v
    mujoco.mj_forward(task.model, data)
    data.qacc_warmstart[:] = 0


def reset_simulators(task, seeds):
    data = []
    for seed in seeds:
        state = task.reset(seed)
        d = mujoco.MjData(task.model)
        load_physical_state(task, d, state[task.qslice], state[task.vslice])
        data.append(d)
    return data


def advance(task, data, actions):
    for d, action in zip(data, actions, strict=True):
        d.ctrl[:] = action
        mujoco.mj_step(task.model, d, nstep=2)


class WalkerTeacher:
    def __init__(self, center, scale):
        self.center, self.scale = center, scale
        self.actor = network(18, 6)
        self.encoder = self.actor[:-1]

    def normalize(self, obs):
        values = ((np.arcsinh(obs) - self.center) / self.scale).clip(-8, 8)
        return torch.as_tensor(values, dtype=torch.float32)

    @torch.inference_mode()
    def condition(self, obs, encoded=True):
        x = self.normalize(obs)
        return (self.encoder(x) if encoded else x).numpy()

    @torch.inference_mode()
    def action(self, obs):
        return self.actor(self.normalize(obs)).tanh().numpy()

    def validation_score(self, task):
        from studies.settling import held

        data = reset_simulators(task, VALIDATION)
        final, total = [], 0.0
        for k in range(CONTROL_TICKS):
            controls = self.action(observations(data))
            advance(task, data, controls)
            obs = observations(data)
            total += training_reward(obs, controls).mean()
            if k >= CONTROL_TICKS - 100:
                final.append(obs)
        fraction = np.mean(
            [held("walker", trace) for trace in np.swapaxes(final, 0, 1)]
        )
        return float(fraction + total / CONTROL_TICKS)


class Replay:
    def __init__(self, teacher):
        self.teacher = teacher
        self.buffer = torch.empty((450000, 44))
        self.position = self.count = 0

    def add(self, x, y, controls, reward, terminal):
        rows = torch.cat(
            (
                self.teacher.normalize(x),
                torch.as_tensor(controls, dtype=torch.float32),
                self.teacher.normalize(y),
                torch.as_tensor(reward, dtype=torch.float32)[:, None],
                torch.as_tensor(terminal, dtype=torch.float32)[:, None],
            ),
            dim=1,
        )
        indices = np.arange(self.position, self.position + len(rows)) % len(self.buffer)
        self.buffer[indices] = rows
        self.position = (self.position + len(rows)) % len(self.buffer)
        self.count = min(len(self.buffer), self.count + len(rows))


class TwinCriticFit:
    """Twin delayed deterministic policy gradients with target policy smoothing."""

    def __init__(self, teacher):
        self.actor = teacher.actor
        self.critics = nn.ModuleList([network(24, 1), network(24, 1)])
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=0.00025)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=0.0005)

    def initialize(self, teacher, observations, controls, rng):
        x = teacher.normalize(observations)
        u = torch.as_tensor(controls, dtype=torch.float32)
        for _ in range(1600):
            ids = rng.integers(len(x), size=256)
            loss = (self.actor(x[ids]).tanh() - u[ids]).square().mean()
            self.actor_optimizer.zero_grad()
            loss.backward()
            self.actor_optimizer.step()
        self.target_actor = deepcopy(self.actor)
        self.target_critics = deepcopy(self.critics)

    def update(self, batch, update_actor):
        x, action, y, reward, done = torch.split(batch, [18, 6, 18, 1, 1], dim=1)
        with torch.no_grad():
            noise = (0.18 * torch.randn_like(action)).clamp(-0.4, 0.4)
            target_action = (self.target_actor(y).tanh() + noise).clamp(-1, 1)
            target_pair = torch.cat((y, target_action), dim=1)
            q1, q2 = (q(target_pair) for q in self.target_critics)
            target = reward + 0.985 * (1 - done) * torch.minimum(q1, q2)
        pair = torch.cat((x, action), dim=1)
        first, second = ((q(pair) - target).square().mean() for q in self.critics)
        self.critic_optimizer.zero_grad()
        (first + second).backward()
        self.critic_optimizer.step()
        if update_actor:
            command = self.actor(x).tanh()
            loss = -self.critics[0](torch.cat((x, command), dim=1)).mean()
            self.actor_optimizer.zero_grad()
            loss.backward()
            self.actor_optimizer.step()
            with torch.no_grad():
                for target, current in (
                    (self.target_actor, self.actor),
                    (self.target_critics, self.critics),
                ):
                    for delayed, parameter in zip(
                        target.parameters(), current.parameters(), strict=True
                    ):
                        delayed.lerp_(parameter, 0.01)


def reset_training(task, data, practice, demonstrations, rng, reset_seeds):
    if rng.random() < practice:
        obs = demonstrations[rng.integers(len(demonstrations))]
        q = np.r_[obs[2], 0.0, np.arctan2(obs[1], obs[0]), obs[3:9]]
        load_physical_state(task, data, q, obs[9:])
    else:
        seed = int(rng.integers(50000, 2**31))
        reset_seeds.add(seed)
        state = task.reset(seed)
        load_physical_state(task, data, state[task.qslice], state[task.vslice])


def fit_teacher(records):
    """Select the checkpoint using 24 independent, full-length validation episodes."""
    torch.set_num_threads(1)
    torch.manual_seed(TEACHER_SEED)
    rng = np.random.default_rng(TEACHER_SEED)
    raw = np.concatenate([obs for obs, _ in records])
    transformed = np.arcsinh(raw)
    teacher = WalkerTeacher(transformed.mean(0), np.maximum(0.18, transformed.std(0)))
    fit = TwinCriticFit(teacher)
    fit.initialize(
        teacher, raw, np.concatenate([plans[:, 0] for _, plans in records]), rng
    )
    replay = Replay(teacher)
    for obs, plans in records:
        actions = plans[:-1, 0]
        replay.add(
            obs[:-1],
            obs[1:],
            actions,
            training_reward(obs[1:], actions),
            np.zeros(len(actions)),
        )
    demo_size = replay.count
    task = Task("walker")
    data = [mujoco.MjData(task.model) for _ in range(24)]
    age = np.zeros(len(data), dtype=int)
    reset_seeds = set()
    for d in data:
        reset_training(task, d, 0.5, raw, rng, reset_seeds)
    best_score = -np.inf
    validations = 0
    for k in range(UPDATES):
        x = observations(data)
        mean = teacher.action(x)
        actions = (mean + 0.23 * rng.normal(size=mean.shape)).clip(-1, 1)
        advance(task, data, actions)
        age += 1
        y = observations(data)
        fallen = ((y[:, 2] < -0.62) | (y[:, 0] < 0.45)) & (age > 25)
        replay.add(x, y, actions, training_reward(y, actions), fallen)
        for j in np.flatnonzero(fallen | (age >= 500)):
            reset_training(task, data[j], 0.23, raw, rng, reset_seeds)
            age[j] = 0
        for j in range(2):
            indices = rng.integers(replay.count, size=192)
            if replay.count < 430000:
                indices[:16] = rng.integers(demo_size, size=16)
            fit.update(replay.buffer[indices], update_actor=(j == 1))
        if k % 500 == 0:
            validations += 1
            score = teacher.validation_score(task)
            if score > best_score:
                best_score, best_epoch = score, k
                best_weights = deepcopy(teacher.actor.state_dict())
    teacher.actor.load_state_dict(best_weights)
    return teacher, dict(
        teacher_seed=TEACHER_SEED,
        teacher_reset_seeds=sorted(reset_seeds),
        teacher_iterations=UPDATES,
        teacher_selected_iteration=best_epoch,
        teacher_validation_seeds=list(VALIDATION),
        teacher_training_physics_steps=2 * len(data) * UPDATES,
        teacher_validation_physics_steps=2
        * CONTROL_TICKS
        * len(VALIDATION)
        * validations,
    )


def collect_distillation(teacher):
    """Keep all four labels within one trajectory and sample at the physical knot starts."""
    task = Task("walker")
    data = reset_simulators(task, DISTILLATION)
    rng = np.random.default_rng(57801)
    states, actions = [], []
    for _ in range(350):
        obs = observations(data)
        command = teacher.action(obs)
        states.append(obs)
        actions.append(command)
        advance(
            task, data, (command + 0.11 * rng.normal(size=command.shape)).clip(-1, 1)
        )
    targets = distillation_targets(actions)
    count = targets.shape[1] // len(data)
    return np.concatenate(states[:count]), targets


def distillation_targets(actions):
    """Flatten four knot labels at 0, 140, 300 and 460 ms for each start and tick."""
    offsets = (0, 7, 15, 23)
    count = len(actions) - offsets[-1]
    labels = np.stack([actions[s : s + count] for s in offsets], axis=2)
    return labels.reshape(-1, 24).T
