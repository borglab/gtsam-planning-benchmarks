# Published settings and CPU training costs

## GPC and GPC+

Kurtz and Burdick varied the sampling distribution and the amount of training with the task. Table III of the March 2026 revision gives the values below. The two middle sampling columns describe **training**. The quantitative GPC+ evaluation in Appendix III instead draws 64 Gaussian plans and 64 flow plans for every task. The main experiment uses 32 candidates. The optional `--gpc-paper-studies` run evaluates the same frozen policy again with 128 candidates. [Paper, Appendix III and Table III](https://arxiv.org/pdf/2502.13406v3#page=10)

| Task | Flow network | Training cycles | Environments / cycle | Gaussian plans | Flow plans | Episode seconds | Minibatch | Epochs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pendulum | MLP | 10 | 128 | 8 | 2 | 4 | 128 | 10 |
| Cart-pole | MLP | 10 | 128 | 8 | 2 | 2 | 128 | 100 |
| Double cart-pole | MLP | 50 | 256 | 16 | 16 | 4 | 128 | 10 |
| Push-T | CNN | 20 | 128 | 128 | 32 | 4 | 128 | 10 |
| Walker | CNN | 20 | 128 | 16 | 16 | 5 | 128 | 10 |
| Crane | CNN | 10 | 512 | 4 | 2 | 5 | 1024 | 20 |
| Humanoid | CNN | 20 | 128 | 32 | 32 | 8 | 128 | 10 |

The paper uses ten Euler steps for flow integration, a learning rate of 0.001, and 100 ten-second test runs per task. Its larger experiments use convolutional networks and GPU simulation. GTSAM uses a native fully connected flow, CPU MuJoCo, and five paired evaluation seeds. The current report links the numerical settings and compute used by every fit. [Paper, Sections VI and Appendix III](https://arxiv.org/pdf/2502.13406v3) · [Benchmark learning protocol](LEARNING.md)

Six of the seven released training examples use predictive sampling, which selects the lowest-cost candidate. The humanoid script trains with MPPI at temperature 0.1 and two domain randomizations, then switches to predictive sampling for online GPC+. This CPU comparison uses a predictive-sampling teacher and nominal dynamics on all seven tasks. The paper itself reports that the standalone flow struggled to stand the humanoid up reliably. [Released humanoid example](https://github.com/vincekurtz/gpc/blob/85712bbe4faa178a8d54fa48908db0c92ca2cd6d/examples/humanoid.py) · [Paper, Section VI-D](https://arxiv.org/pdf/2502.13406v3)

The released training examples use Gaussian standard deviations of 0.1, 0.1, 0.3, 0.4, 0.3, 0.05, and 1.0 in physical control units, in the task order above. Some scripts differ from the paper table. For example, the double cart-pole script requests 100 epochs, while Table III lists 10. The GTSAM CPU profile collects 6,144 labeled planning decisions per task across 96 independent starts. The optional search-budget study reuses the fitted weights. [Pinned GPC examples](https://github.com/vincekurtz/gpc/tree/85712bbe4faa178a8d54fa48908db0c92ca2cd6d/examples) · [Predictive-sampling implementation](https://github.com/vincekurtz/hydrax/blob/137590d69da97a0b7debc4fc32f4727a4dc2bcdf/hydrax/algs/predictive_sampling.py)

Both implementations enforce normalized actuator limits. The released policy clips after every Euler step. The GTSAM flow integrates in Euclidean control coordinates and the benchmark clips each complete plan before it is scored or executed. These two operations can produce different proposals near actuator limits. [Released policy integrator](https://github.com/vincekurtz/gpc/blob/85712bbe4faa178a8d54fa48908db0c92ca2cd6d/gpc/policy.py)

The training gap is particularly large for gait learning. The walker example generates 500 labeled decisions per environment per cycle. With 128 environments and 20 cycles, that is 1,280,000 labels, about 208 times the CPU profile here. A run with the paper’s online candidate count still uses the smaller fitted policy. [Released walker example](https://github.com/vincekurtz/gpc/blob/85712bbe4faa178a8d54fa48908db0c92ca2cd6d/examples/walker.py)

## PO-MPC

Serra-Gómez and colleagues trained PO-MPC for one million environment steps, with a replay buffer of one million transitions. Table 3 specifies Adam at 0.0003, minibatches of 256, gradient norm clipping at 20, a 512-dimensional learned latent state, five value networks, 101 value bins, and a three-step planning horizon. Their online planner uses 512 candidates per iteration, including 24 policy samples, 64 elites, a temperature of 1, and a discount of 0.99. Eight iterations are listed in the paper and six are configured in the public release. The experiments use separate continuous-control suites. [Paper, Appendix A, Table 3](https://proceedings.mlr.press/v306/serra-gomez26a.html) · [Authors’ configuration](https://github.com/alvaro-serra/pompc/blob/master/pompc/config.yaml)

The GTSAM benchmark measures transfer to the seven Kurtz–Burdick tasks with the same initial conditions and score used for the other controllers. The CPU profile uses 16,384 transitions per task, a 48-unit observation-space model, two critics, Adam at 0.001, and 32 learned-model trajectories across two iterations per decision. The report records offline work separately from online decision cost. [PO-MPC experiments and training settings](LEARNING.md)
