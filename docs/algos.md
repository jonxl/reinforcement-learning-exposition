# Algorithm settings

`sac-nn` supports LQR and NLQR; see [Neural SAC](sac-nn.md).
`sac-lg` additionally supports unbounded and bounded LQR through the same runner.
See [Structured SAC for LQR](sac-lqr.md) for its actor/critic representations,
entropy objective, declared defaults and evaluation convention. The historical
seven-variant configurations below are unchanged; SAC must be selected explicitly.

`ddpg-nn` (alias `ddpg`, for NLQR) and `ddpg-lg` (for LQR) implement DDPG
(Lillicrap et al. 2015) and are also selected explicitly; the default comparison
lists do not include them. Their rows are added to the tables below; see
[DDPG](ddpg.md) for the paper settings and the choices the paper leaves open.

[README](../README.md) · [Running experiments](usage.md) · [Reading the graphs](reading-the-graphs.md) · [Creating reports](reports.md)

<<<<<<< HEAD
This reference describes the current implementations and default settings. Values
in a saved run's `meta.json` are authoritative for that run: explicit overrides,
experiment budgets and historical implementations can differ from these defaults.
The original seven variants and the two SAC representations are listed below. Historical reproduction entry
points are described separately at the end.
=======
This reference describes the current implementations and their default settings.
For a saved run, the values in its `meta.json` are correct for that run. Explicit
overrides, experiment budgets and historical implementations can be different from
these defaults. This page lists the seven registered variants. The last section
describes the historical reproduction entry points.
>>>>>>> presentation-drafting

## Representations and network counts

The counts are **for each independent training seed**. Parallel environments
collect data for the same policy. They are not independently trained actors.
Target networks are moving copies of the online parameters. They are not more
independently optimized policies. `S` is the observation dimension and `A` is the
action dimension.

| Algorithm | Actor / policy | Critics | Target copies | Other learned components |
| --- | --- | --- | --- | --- |
| `sac-nn` | 1 neural squashed Gaussian actor | 2 neural soft-Q critics | 2 Q critics | Learned log temperature; state-dependent mean and log standard deviation |
| `sac-lg` | 1 linear-Gaussian actor | 2 quadratic-feature soft-Q critics | 2 Q critics | Learned log temperature; state-independent log standard deviation |
| `monte_carlo` | Epsilon-greedy table policy; no actor network | One tabular Q function; no critic network | None | State-action visit counts |
| `ppo-nn` | 1 neural Gaussian actor | 1 neural state-value critic | None | State-independent log standard deviation, one per action coordinate |
| `ppo-lg` | 1 linear-Gaussian actor | 1 quadratic-feature state-value critic | None | State-independent log standard deviation |
| `td3-nn` | 1 deterministic neural actor | 2 neural Q critics | 1 actor + 2 Q critics | None |
| `td3-lg` | 1 deterministic linear actor | 2 quadratic-feature Q critics | 1 actor + 2 Q critics | None |
| `ddpg-nn` | 1 deterministic neural actor | 1 neural Q critic | 1 actor + 1 Q critic | Batch-normalization running statistics (not trained) |
| `ddpg-lg` | 1 deterministic linear actor | 1 quadratic-feature Q critic | 1 actor + 1 Q critic | None |
| `td-mpc2-nn` | 1 neural Gaussian policy prior | 5 distributional Q critics | 5 Q critics | 1 encoder, 1 latent dynamics model, 1 distributional cost model |
| `td-mpc2-lg` | 1 linear-Gaussian policy prior | 2 quadratic-feature cost critics | 2 cost critics | 1 linear dynamics model, 1 quadratic-feature stage-cost model |

<<<<<<< HEAD
TD-MPC2 deploys a receding-horizon sampling planner. Its actor supplies proposals
and bootstrap actions; evaluating that actor alone would evaluate a different
controller. The `-lg` variants have no hidden neural layers. TD3-LG is deterministic
despite the registry suffix; PPO-LG, SAC-LG and the TD-MPC2-LG prior are Gaussian.
=======
TD-MPC2 acts with a receding-horizon sampling planner. Its actor gives proposals
and bootstrap actions. If you evaluate the actor alone, you evaluate a different
controller. The `-lg` variants have no hidden neural layers. TD3-LG is
deterministic, although its registry name ends in `-lg`. Only PPO-LG and the
TD-MPC2-LG prior are Gaussian.
>>>>>>> presentation-drafting

## Neural architectures

Each arrow chain includes the input and output dimensions. The hidden layers do
not include the output.

| Component | Dimensions | Activation / output |
| --- | --- | --- |
| PPO-NN actor mean | `S → 64 → 64 → A` | tanh hidden layers, linear mean output |
| PPO-NN value critic | `S → 64 → 64 → 1` | tanh hidden layers, linear output |
| TD3-NN actor | `S → 400 → 300 → A` | ReLU hidden layers; scaled tanh output on every task |
| Each TD3-NN critic | `(S+A) → 400`; concatenate action again; `(400+A) → 300 → 1` | ReLU hidden layers, linear output |
| DDPG-NN actor | `S → 400 → 300 → A` | BatchNorm on the state input and both hidden layers (before ReLU); scaled tanh output |
| DDPG-NN critic | `S → 400`; concatenate action; `(400+A) → 300 → 1` | BatchNorm on the state input and the first hidden layer only (before the action enters); ReLU hidden layers, linear output |
| TD-MPC2-NN encoder | `S → 256 → 512` | LayerNorm + Mish, then LayerNorm + SimNorm |
| TD-MPC2-NN dynamics | `(512+A) → 512 → 512 → 512` | LayerNorm + Mish hidden layers; LayerNorm + SimNorm output |
| TD-MPC2-NN cost | `(512+A) → 512 → 512 → 101` | LayerNorm + Mish hidden layers; linear bin logits |
| TD-MPC2-NN policy prior | `512 → 512 → 512 → 2A` | LayerNorm + Mish hidden layers; mean and log-std parameters |
| Each TD-MPC2-NN critic | `(512+A) → 512 → 512 → 101` | LayerNorm + Mish hidden layers; linear bin logits; 1% dropout after first linear layer, before LayerNorm |

The Gaussian actor of PPO **is a neural network**. The network predicts the mean.
A separate learned vector gives the standard deviation, which does not change with
the state. TD-MPC2 predicts the mean and the standard deviation from the latent
state.

The initial weights are as follows:

- PPO and TD3: orthogonal hidden weights with gain `sqrt(2)`, zero biases, actor
  output gain `0.01` and critic output gain `1`. Where the papers do not give these
  values, they are project choices.
- TD-MPC2: truncated normal weights (`std=0.02`, truncation bounds `[-2,2]`), zero
  biases and zero cost and Q output weights.

Each SimNorm group contains 8 coordinates. Target critics and planning use
evaluation mode. Online critic dropout is active during learning.

## Structured representations

| Algorithm | Policy / prior | Value or model representation |
| --- | --- | --- |
| PPO-LG | Mean `-Kx`, diagonal Gaussian variance | `V(x)` linear in constant, state coordinates and unique quadratic state features |
| TD3-LG | `b·tanh(-Kx/b)` when bounded (`actor_output="tanh"`, the paper's final tanh; `"clip"` reproduces the original `clip(-Kx)`), `-Kx` otherwise | Each `Q(x,u)` is a symmetric quadratic in concatenated state/action plus a constant |
| DDPG-LG | `b·tanh(-Kx/b)` when bounded, `-Kx` otherwise | One `Q(x,u)`, a symmetric quadratic in concatenated state/action plus a constant; LQR only |
| TD-MPC2-LG | Mean `-Kx`, diagonal Gaussian variance; clip sampled bounded actions | Learned `x_next = Ax + Bu`; stage cost and two terminal cost critics are symmetric quadratics plus constants; observed state is the latent state |
| Monte Carlo | Epsilon-greedy over a discrete action grid | One Q table and visit-count table, with `41^S` state cells and 61 scalar actions by default |

Structured TD-MPC2 supports vector observations and actions through
`VectorLQLearner`. It is not limited to scalar LQR. Monte Carlo supports only one
action coordinate. On LQR, the structured variants can represent the optimum. This
does not mean that they can represent the value of the learned policy exactly on
NLQR. With the matched defaults, TD3-LG keeps its documented critic instability.
See the [source](../algos/td3.py).

## Configuration defaults

These tables give the real dataclass field names that `--set` accepts for `run`
and `crude`. `—` means that the field is not part of that variant. Python API
configs use the CPU by default. CLI commands select the device automatically by
default. For TD-MPC2-NN, a `null` `warmup` selects the rule described below.

### PPO

| Field | `ppo-nn` | `ppo-lg` |
| --- | --- | --- |
| `epochs` | `10` | `10` |
| `lr` | `0.0003` | `0.0003` |
| `gae_lambda` | `0.95` | `0.95` |
| `clip` | `0.2` | `0.2` |
| `c_value` | `0.5` | `0.5` |
| `c_entropy` | `0.0` | `0.0` |
| `max_grad_norm` | `0.5` | `0.5` |
| `normalize_advantages` | `true` | `true` |
| `init_std` | `0.5` | `0.5` |
| `total_steps` | `1000000` | `1000000` |
| `n_checkpoints` | `20` | `20` |
| `implementation_version` | `paper-v2` | — |
| `device` | `cpu` | — |
| `precision` | `auto` | — |
| `hidden_size` | `64` | — |
| `hidden_layers` | `2` | — |
| `actor_out_gain` | `0.01` | — |
| `horizon` | `2048` | `250` |
| `n_envs` | `1` | `8` |
| `episode_length` | `500` | — |
| `minibatch_size` | `64` | — |
| `eval_horizon` | `5000` | `5000` |
| `n_minibatches` | — | `4` |
| `init_gain` | — | `0.0` |

### TD3

| Field | `td3-nn` | `td3-lg` |
| --- | --- | --- |
| `implementation_version` | `paper-v2` | — |
| `device` | `cpu` | — |
| `precision` | `auto` (float32 on CUDA, float64 on CPU) | as PPO-NN |
| `hidden_sizes` | `(400, 300)` | — |
| `actor_out_gain` | `0.01` | — |
| `critic_out_gain` | `1.0` | — |
| `batch_size` | `100` | `64` |
| `lr` | `0.001` | `0.0003` |
| `tau` | `0.005` | `0.01` |
| `warmup` | `10000` | `2500` |
| `episode_length` | `500` | `500` |
| `exploration_noise` | `0.1` | `0.1` |
| `policy_noise` | `0.2` | `0.2` |
| `noise_clip` | `0.5` | `0.5` |
| `policy_delay` | `2` | `2` |
| `update_every` | `1` | `1` |
| `action_scale` | `1.0` | `2.0` |
| `total_steps` | `1000000` | `1000000` |
| `n_checkpoints` | `20` | `20` |
| `eval_horizon` | `5000` | `5000` |
| `init_gain` | — | `0.0` |
| `critic_init_std` | — | `0.01` |
| `actor_output` | — | `tanh` |

### DDPG

| Field | `ddpg-nn` | Source |
| --- | --- | --- |
| `implementation_version` | `paper-v1` | — |
| `device` | `cpu` | — |
| `precision` | `auto` | as TD3-NN |
| `hidden_sizes` | `(400, 300)` | paper |
| `batch_norm` | `true` | paper |
| `bn_eps` | `1e-05` | PyTorch default (paper silent) |
| `bn_momentum` | `0.1` | PyTorch default (paper silent) |
| `final_init` | `0.003` | paper: last layer `U[-3e-3, 3e-3]`, others `U[-1/sqrt(fan_in), 1/sqrt(fan_in)]` |
| `actor_lr` | `0.0001` | paper |
| `critic_lr` | `0.001` | paper |
| `weight_decay` | `0.01` | paper (L2 on Q; applied to weight matrices) |
| `tau` | `0.001` | paper |
| `batch_size` | `64` | paper |
| `replay_capacity` | `1000000` | paper (FIFO) |
| `ou_theta` | `0.15` | paper |
| `ou_sigma` | `0.2` | paper (physical action units) |
| `warmup` | `0` | paper (no random warm-up; learning starts once 64 transitions are stored) |
| `update_every` | `1` | paper |
| `episode_length` | `500` | shared |
| `action_scale` | `1.0` | as TD3-NN |
| `total_steps` | `1000000` | — |
| `n_checkpoints` | `20` | — |
| `eval_horizon` | `5000` | — |

`ddpg-lg` shares every row above that applies to a linear actor and quadratic
critic (learning rates, `weight_decay` on the quadratic coefficients only, `tau`,
`batch_size`, `replay_capacity`, OU noise, `warmup`, `update_every`,
`episode_length`). It replaces the network fields with `init_limit = 0.003` (K and
critic coefficients `~ U[-3e-3, 3e-3]`) and has `action_scale = 2.0` (the warm-up
range on unbounded LQR), `implementation_version = structured-ddpg-v1`.

Each environment step after the first 64 performs one critic step, one actor step
through the updated critic, and a soft update of both targets (Algorithm 1). There
is one critic and no target smoothing or delay. The Ornstein–Uhlenbeck noise
restarts at zero each episode. Batch normalization uses minibatch statistics in
training, including for the target networks on next states, and running averages
for exploration and evaluation.

### TD-MPC2

| Field | `td-mpc2-nn` | `td-mpc2-lg` |
| --- | --- | --- |
| `device` | `cpu` | — |
| `precision` | `auto` | — |
| `hidden_size` | `512` | — |
| `encoder_dim` | `256` | — |
| `latent_dim` | `512` | — |
| `simnorm_dim` | `8` | — |
| `critic_dropout` | `0.01` | — |
| `encoder_lr` | `0.0001` | — |
| `log_std_min` | `-10.0` | — |
| `log_std_max` | `2.0` | — |
| `implementation_version` | `paper-v2` | — |
| `action_scale` | `1.0` | — |
| `num_critics` | `5` | — |
| `num_bins` | `101` | — |
| `value_limit` | `10.0` | — |
| `horizon` | `3` | `3` |
| `candidates` | `512` | `64` |
| `elites` | `64` | `8` |
| `prior_candidates` | `24` | `8` |
| `iterations` | `6` | `3` |
| `min_std` | `0.05` | — |
| `max_std` | `2.0` | — |
| `temperature` | `0.5` | — |
| `batch_size` | `256` | — |
| `replay_capacity` | `1000000` | `100000` |
| `warmup` | `null` | `2500` |
| `pretrain` | `true` | — |
| `update_every` | `1` | `16` |
| `episode_length` | `500` | `500` |
| `lr` | `0.0003` | `0.0003` |
| `tau` | `0.01` | `0.01` |
| `rho` | `0.5` | `0.5` |
| `entropy` | `0.0001` | `0.0001` |
| `grad_clip` | `20.0` | — |
| `consistency_weight` | `20.0` | — |
| `cost_weight` | `0.1` | — |
| `value_weight` | `0.1` | — |
| `total_steps` | `10000` | `1000000` |
| `n_checkpoints` | `10` | `20` |
| `eval_horizon` | `5000` | `5000` |
| `eval_streams` | `3` | `3` |
| `batch` | — | `64` |
| `gamma` | — | `0.99` |
| `bound` | — | `2.0` |

### Monte Carlo

| Field | `monte_carlo` |
| --- | --- |
| `n_bins` | `41` |
| `state_limit` | `2.0` |
| `bin_concentration` | `3.0` |
| `n_action_magnitudes` | `30` |
| `action_min` | `0.001` |
| `action_max` | `2.0` |
| `epsilon` | `0.1` |
| `horizon` | `500` |
| `total_steps` | `1000000` |
| `n_checkpoints` | `20` |
| `eval_horizon` | `5000` |

## Learning and planning conventions

| Setting | PPO | TD3 | TD-MPC2-NN | TD-MPC2-LG |
| --- | --- | --- | --- | --- |
| Optimizer | Adam; NN has separate actor/value optimizers, LG one joint optimizer | Separate actor/critic Adam | Jointly clipped model gradients; encoder Adam at `encoder_lr`, other model Adam at `lr`; separate actor Adam | Separate model/prior Adam |
| Adam epsilon | `1e-8` | `1e-8` | Model `1e-8`; actor `1e-5` | `1e-8` |
| Gradient clipping | Norm 0.5; NN actor/value clipped separately, LG jointly | None | Norm 20 per seed | Norm 20 per model/prior group per seed |
| Bootstrap | GAE with value bootstrap at rollout truncation | Minimum of both target reward Q critics | Maximum of 2 randomly sampled target cost critics | Maximum of both target cost critics |
| Actor objective | Clipped probability-ratio surrogate | Maximize Q1 | Minimize mean of 2 sampled cost critics, scaled by running percentile spread, with entropy term | Minimize mean of both cost critics with running scale and entropy term |
| Target update | None | Every 2 critic updates; `target ← (1−tau) target + tau online` | Every model update, same Polyak convention | Every model update, same Polyak convention |
| Terminal planner value | Not applicable | Not applicable | Mean of 2 randomly sampled online critics | Mean of both online critics |

Adam uses betas `(0.9, 0.999)`. PPO normalizes the minibatch advantages. PPO-NN
keeps the environment state across rollout boundaries. It also has a separate
500-step benchmark episode limit. At this limit, it bootstraps from the state
before the reset, and GAE does not continue across the reset. PPO-LG keeps its
existing rollout and reset protocol.

TD3-NN noise uses physical action units: exploration std `0.1`, target smoothing
std `0.2` and smoothing clip `0.5`. These values are not multiplied by the action
bound. TD3-LG keeps its original noise, which is scaled by the bound. The warm-up of
10,000 for neural TD3 follows the paper setting for fixed-length tasks. The paper
uses 1,000 on other tasks.

TD-MPC2-NN uses 101 two-hot symlog bins over `[-10,10]`. A tanh maps the log
standard deviation of the policy to `[-10,2]`. On all tasks, the priors are
tanh-squashed and the planner actions are normalized to `[-1,1]` internally. At the
environment boundary, the actions are scaled to the physical bounds. The planner
uses `iterations + 2` iterations when `A >= 20`. Otherwise it uses `iterations`.

With `warmup=null`, TD-MPC2-NN collects `max(5 * episode_length, 1000)` seed
interactions. By default, this is 2,500. With `pretrain=true`, its first training
event does the same number of model and prior updates. After that, it updates every
`update_every` interactions. TD-MPC2-LG does `ceil(warmup/update_every)` updates at
its first training event (157 by default). After that, it does one update every 16
interactions. These extra updates are not new environment interactions.

TD-MPC2-LG has these fixed values:

- Planner std limits `0.05` and `2`, and temperature `0.5`.
- Model, cost and value loss weights `20 / 0.1 / 0.1`.
- Initial dynamics and policy gain of zero. The cost and critic coefficients start
  with normal std `0.01`. The prior std is `0.5`.

The scalar reproduction uses its inherited `gamma` field. The registered vector
runner uses `problem.gamma`. On unbounded tasks, its `bound` field gives the range
of the random warm-up actions. The physical bounds come from the problem.

Monte Carlo averages the first-visit episode returns with visit counts. Its
61-action grid contains zero and 30 logarithmically spaced magnitudes in each
direction. Each state coordinate uses a sinh-spaced grid on `[-2,2]`. An observation
outside this interval goes into an edge cell. The tables start at zero.

## Experiment profiles and interaction budgets

`suite` and `matched-lq` set `total_steps` and `n_checkpoints` from their CLI
flags. The registry profiles add only these overrides:

| Algorithm | `suite` profile | `matched` profile |
| --- | --- | --- |
| PPO-NN | Dataclass learning defaults | Dataclass learning defaults |
| PPO-LG | `horizon=128`, `n_envs=4`, `epochs=4`, `n_minibatches=4` (128 samples/minibatch) | `horizon=250`, `n_envs=8`, `epochs=10`, `n_minibatches=4` (500 samples/minibatch) |
| TD3-NN / TD3-LG | Dataclass defaults | Dataclass defaults |
| TD-MPC2-NN / TD-MPC2-LG | Dataclass defaults | Dataclass defaults |
| Monte Carlo | `horizon=128` | Dataclass defaults (`horizon=500`) |

PPO-NN keeps its 2,048-step horizon in the two profiles. When necessary, it uses a
final partial rollout and minibatch to get the exact interaction budget. The budget
must be divisible by `n_envs`. PPO-LG and Monte Carlo use complete rollouts and
episodes. For direct runs, select budgets that divide evenly.

The budget rules are:

- `suite`: a multiple of 512, or of 2,000 with `--training-profile matched`.
- `matched-lq`: a multiple of 2,000.

These rules apply to the commands only. They are not shared network sizes or
optimizer schedules. A 10,000-step TD3-NN run stops at the end of the warm-up and
does not train the actor or the critics. To study learning, use a larger budget.

## Evaluation, execution and provenance

| Algorithm | Evaluated controller | Execution |
| --- | --- | --- |
| Monte Carlo | Greedy table policy | CPU, NumPy |
| PPO-NN | Neural mean action | CPU/CUDA; `auto` precision means float64 on CPU, float32 on GPU |
| PPO-LG | Linear mean action; exact linear cost where supported, rollout otherwise | CPU, NumPy |
| TD3-NN | Deterministic neural actor | CPU/CUDA; `auto` precision means float64 on CPU, float32 on GPU |
| TD3-LG | Deterministic linear actor | CPU, NumPy |
| DDPG-NN | Deterministic neural actor, batch-normalization running statistics | CPU/CUDA; `auto` precision means float64 on CPU, float32 on GPU |
| DDPG-LG | Linear gain: exact cost on unbounded LQR; squashed actor rollout on bounded LQR | CPU, NumPy (TD3-LG's closed-form gradients) |
| TD-MPC2-NN | Sampling planner; mean cost over 3 fixed evaluation streams | CPU/CUDA; float64 CPU / float32 GPU with `auto` precision |
| TD-MPC2-LG | Sampling planner; mean cost over 3 fixed evaluation streams | CPU, NumPy and float64 structured PyTorch autograd |

Generic rollout evaluation uses `eval_horizon=5000`. The TD-MPC2 stream seeds start
at 910000. The evaluation streams are different from the training seeds. The
evaluator gives `1 - J*/J`. The learners never get the reference solutions. The
environment simulation and the costs always use float64. Each seed has its own
model parameters, random streams and optimizer state, also in a batch.

TD3-NN and TD-MPC2-NN use the action bound of the problem, if it has one.
Otherwise, they use their `action_scale=1.0` controller bound. On unbounded
problems, this limits the policy class. It does not change the plant or the exact
reference optimum. Thus, the limited controller possibly cannot get a zero gap.

The neural configurations contain `implementation_version="paper-v2"`. To
continue a run, `resume` needs the same saved configurations and seed identities.
Older results without this version cannot be silently combined with corrected
runs. You can still override the architecture for explicit ablations. The
metadata records these overrides. A new report does not change the implementation
that made its arrays.

## Paper references and benchmark adaptations

| Algorithm | Reference and scope |
| --- | --- |
| PPO-NN | [Schulman et al. (2017), §6.1 and Table 3](https://arxiv.org/pdf/1707.06347): MuJoCo policy width/activation and optimization settings; separate value network. The paragraph explicitly specifies policy width, not a separate critic width. |
| TD3-NN | [Fujimoto et al. (2018), §6.1 and Appendix C](https://arxiv.org/pdf/1802.09477): 400–300 architecture, twin critics, delayed updates and smoothing. |
| DDPG-NN | [Lillicrap et al. (2015), Algorithm 1, §3 and §7](https://arxiv.org/pdf/1509.02971): low-dimensional 400–300 networks, batch normalization, initialization, learning rates, weight decay, `tau`, minibatch, replay size and Ornstein–Uhlenbeck exploration. |
| TD-MPC2-NN | [Hansen et al. (2024), Appendix H](https://arxiv.org/pdf/2310.16828): default 5M state-based single-task architecture and settings. Implementation details checked against upstream commit `57158282b46ebc5c329c5be9cfe2b0094126d1ca`. Table 8 specifies encoder LR `1e-4`; that release's code uses `0.3 * lr`. This project follows the table. |
| Structured variants | Project linear/quadratic adaptations of the corresponding algorithms; not the papers' neural architectures. |
| Monte Carlo | First-visit, epsilon-greedy control following Sutton & Barto §5.4, with project-specific grids. |

The experiments use the LQR and NLQR environments of this project and their
discounts. TD-MPC2 learns costs with pessimistic targets that have the correct
sign. Neural TD3 and TD-MPC2 use bounded controller actions on all tasks. The
structured variants keep their original action parameterizations. Where a paper
does not specify the initialization or another choice, the project sets it
explicitly. These experiments are algorithm benchmarks on custom tasks. They are
not exact reproductions of the experiments in the original papers.

## Historical reproduction entry points

| Entry point | Purpose |
| --- | --- |
| `algos.ppo.PublishedConfig` / `train_published` | Original bounded linear PPO; 250-step rollouts, 8 environments, 10 epochs, 4 minibatches, with the historical evaluation protocol |
| `algos.td_mpc2.LQConfig` / `run_td` / `train_lg_scalar` | Original scalar 16-parameter TD-MPC2-LQ and certified tail evaluator; distinct from registered vector `train_lg` |
| Report ID `ppo-lg-published` | Imported historical linear PPO results; not a selectable neural variant |

For the measured historical settings and software versions, use the
[locked protocol](../experiments/lq-comparison-protocol.md) and the
[reproduction instructions](../experiments/lq-comparison-README.md). The current
defaults do not replace them.

Source of truth: [registry and profiles](../algos/families.py),
[PPO](../algos/ppo.py), [TD3](../algos/td3.py),
[TD-MPC2](../algos/td_mpc2.py), and [Monte Carlo](../algos/monte_carlo.py).
