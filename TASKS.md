# Benchmark environments

The seven domains use the MuJoCo XML, meshes and running and terminal costs available at the publication of *Generative Predictive Control*. The G1 has 23 actuators and 29 velocity coordinates, matching Table II. A March 2025 upstream update changed the G1 model to 29 actuators and changed the cost. The assets manifest pins the February release of GPC and the Hydrax commit available on its publication date, including the hash of the complete model tree. Original asset licenses remain in each downloaded repository. [Paper](https://arxiv.org/abs/2502.13406) · [GPC environment code](https://github.com/vincekurtz/gpc/tree/85712bbe4faa178a8d54fa48908db0c92ca2cd6d/gpc/envs) · [Hydrax cost functions and XML models](https://github.com/vincekurtz/hydrax/tree/137590d69da97a0b7debc4fc32f4727a4dc2bcdf/hydrax)

| Environment | Actuators | Observations | Planning horizon (s) | ZOH knots | Planning physics step (s) | Nominal replanning (Hz) |
|---|---:|---:|---:|---:|---:|---:|
| Pendulum | 1 | 3 | 0.5 | 5 | 0.02 | 50 |
| Cart-pole | 1 | 5 | 1.0 | 10 | 0.01 | 50 |
| Double cart-pole | 1 | 8 | 0.8 | 10 | 0.01 | 50 |
| Push-T | 2 | 5 | 0.5 | 5 | 0.01 | 50 |
| Walker | 6 | 18 | 0.6 | 4 | 0.01 | 50 |
| Crane | 3 | 23 | 0.8 | 2 | 0.01 | 30 |
| Humanoid | 23 | 56 | 0.9 | 3 | 0.03 | 50 |

The public action space is the normalized interval from −1 to 1 in each channel. The simulator maps it affinely to each XML actuator's control range. Running cost evaluates the physical actuator input. For asymmetrically bounded actuators, a normalized zero means the midpoint of the actuator range. Running and terminal costs return scalar costs with lower values preferred.

Each planning objective holds one action per knot, scores the running cost at the knot's starting state, multiplies it by its duration, then adds a terminal cost. Batch evaluation passes the same initial warm start and mocap goal to each native rollout. For sensor-dependent tasks, an extra readout step gives the terminal sensors at the final integrated state. Its resulting state and duration are discarded. The original MJX terminal calculation did not explicitly refresh every sensor after integration. The benchmark refreshes them consistently for scalar and batched objectives. A passive frame-position sensor reports the G1 torso site's height without changing the dynamics.

Reset distributions and observations follow the original environment source. Push-T observes the first component of the relative axis-angle vector in its MuJoCo sensor frame. Rotating the planar joint changes this component by the signed yaw. The cost uses all three components. The G1 orientation cost is the squared norm of a rotated unit vertical vector, as implemented in the paper release. This term is effectively constant. Crane states include the sampled target via MuJoCo's mocap state.

The CPU simulator uses the installed native MuJoCo version (recorded in the run environment). The source used 3.2.4 and MJX for training. Seeds select the same reset distributions using NumPy PCG64; sample sequences differ from JAX. Benchmarks use the nominal XML dynamics across methods, including the humanoid whose original MPPI training example enabled two domain randomizations. No policy inherits pretrained parameters or example-specific demonstration data through these task adapters.

For arbitrary requested durations the simulator uses equal substeps near the XML physics timestep that end at the requested simulated time. This gives the crane exactly 1/30 s per evaluation tick; the original interactive demo floored the count to three 0.01 s steps. The humanoid uses the source demo's 0.01 s *plant* timestep for a 50 Hz tick and the original XML's 0.03 s *prediction* timestep for planning. Each result records its actual decision interval, which may span multiple ticks for reduced compute budgets.

`Task.step` accepts and returns a flat independent state snapshot containing time, generalized positions, velocities, mocap data if present, and the solver warm start. `Task.observation` returns the Table II observation. `Task.diff_state(x, reference)` returns local position and velocity differences using MuJoCo joint and quaternion conventions. `Task.knot_durations(H)` returns the ZOH durations and `Task.step_cost` returns the knot's next state and integrated running cost. `Task.batch_scores(x, U)` accepts normalized candidates of shape `(K,H,nu)`. Passing states of shape `(B,nx)` and controls of shape `(B,K,H,nu)` scores B independent populations in one native call and returns `(B,K)`. The asset downloader serializes verification and first fetch across workers. An existing verified cache works offline.
