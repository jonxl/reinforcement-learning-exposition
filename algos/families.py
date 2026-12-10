"""Algorithm families and explicitly named representation variants.

Classes share the runner contract; numerical backends retain their tested updates.
Inheritance here does not assert that different variants have identical critics or
optimizers. Each family lives in one module (``algos.ppo``, ``algos.td_mpc2``,
``algos.td3``, ``algos.monte_carlo``); a variant names its config and train function there.
"""

from abc import ABC, abstractmethod

from algos import monte_carlo, ppo, td3, td_mpc2, sac
from algos import ddpg

BACKENDS = {module.__name__: module for module in (monte_carlo, ppo, td3, td_mpc2, sac, ddpg)}


class Algorithm(ABC):
    family = ''
    variant = ''
    name = ''

    @property
    @abstractmethod
    def backend(self):
        """Module of the family, supplied by a concrete representation."""

    config_name, train_name = 'Config', 'train'  # the variant's attributes in ``backend``

    devices = ('cpu',)
    gpu_seed_batch = 256  # seeds per CUDA job, where measured throughput levels off
    label = ''
    color_slot = 0
    role = ''
    presets = {}
    supported_problems = None
    problem_description = 'registered problems'
    available = True

    def require_available(self):
        if not self.available:
            raise NotImplementedError(f'{self.name} is not implemented; it is not an alias for a structured variant')

    @property
    def Config(self):
        self.require_available()
        return getattr(BACKENDS[self.backend], self.config_name)

    def validate_problem(self, name):
        self.require_available()
        if self.supported_problems is not None and name not in self.supported_problems:
            raise ValueError(f'{self.name} supports only {self.problem_description} {self.supported_problems}; use matched-lq')

    def train(self, problem, seeds, cfg):
        """All implementations consume independent seeds on a leading batch axis."""
        self.require_available()
        return getattr(BACKENDS[self.backend], self.train_name)(problem, seeds, cfg)

    def configuration(self, profile, steps, checkpoints):
        if profile not in self.presets:
            raise ValueError(f'{self.name} has no {profile!r} experiment profile')
        return dict(total_steps=steps, n_checkpoints=checkpoints, **self.presets[profile])


class PPO(Algorithm):
    family = 'ppo'
    presets = {'suite': dict(horizon=128, n_envs=4, epochs=4),
               'matched': dict(horizon=250, n_envs=8, epochs=10)}


class PPONN(PPO):
    name, variant, backend = 'ppo-nn', 'nn', 'algos.ppo'
    gpu_seed_batch = 1024  # RTX 3060: 18 ms/seed at 256, 10 ms/seed at 1024
    config_name, train_name = 'NNConfig', 'train_nn'
    devices = ('cpu', 'cuda')
    label, color_slot = 'PPO-NN', 1
    role = 'PPO neural variant: Gaussian neural actor and neural critic.'
    # Neural runs retain the MuJoCo paper settings in both benchmark profiles.
    presets = {'suite': {}, 'matched': {}}


class PPOLG(PPO):
    name, variant, backend = 'ppo-lg', 'lg', 'algos.ppo'
    config_name, train_name = 'LGConfig', 'train_lg'
    label, color_slot = 'PPO-LG', 2
    role = 'PPO linear-Gaussian variant: linear-Gaussian actor and quadratic-feature critic.'
    presets = {key: dict(value, n_minibatches=4) for key, value in PPO.presets.items()}


class TDMPC2(Algorithm):
    family = 'td-mpc2'


class TDMPC2LG(TDMPC2):
    # LG describes the actor prior; the model/critics are linear/quadratic.
    name, variant, backend = 'td-mpc2-lg', 'lg', 'algos.td_mpc2'
    config_name, train_name = 'LGConfig', 'train_lg'
    label, color_slot = 'TD-MPC2-LG', 3
    role = 'Linear dynamics, quadratic cost and twin critics with a linear-Gaussian prior; sampling planner on the supplied environment.'
    presets = {'suite': {}, 'matched': {}}


class TDMPC2NN(TDMPC2):
    name, variant, backend = 'td-mpc2-nn', 'nn', 'algos.td_mpc2'
    config_name, train_name = 'NNConfig', 'train_nn'
    devices = ('cpu', 'cuda')
    label, color_slot = 'TD-MPC2-NN', 4
    role = 'Neural encoder, dynamics, cost model, Gaussian actor prior and distributional critic ensemble; sampling planner.'
    presets = {'suite': {}, 'matched': {}}


class TD3(Algorithm):
    family = 'td3'
    presets = {'suite': {}, 'matched': {}}


class TD3LG(TD3):
    name, variant, backend = 'td3-lg', 'lg', 'algos.td3'
    config_name, train_name = 'LGConfig', 'train_lg'
    label, color_slot = 'TD3-LG', 5
    role = ('TD3 linear variant: deterministic linear actor and twin quadratic-feature critics; '
            'replay, delayed updates and target smoothing. Matched defaults retain known critic '
            'instability from warmup data; poor performance is part of the result.')


class TD3NN(TD3):
    name, variant, backend = 'td3-nn', 'nn', 'algos.td3'
    config_name, train_name = 'NNConfig', 'train_nn'
    devices = ('cpu', 'cuda')
    label, color_slot = 'TD3-NN', 6
    role = ('TD3 neural variant: deterministic 400-300 ReLU actor (bounded tanh output) '
            'and twin neural critics; replay, delayed updates and target smoothing.')


class DDPG(Algorithm):
    family = 'ddpg'
    presets = {'suite': {}, 'matched': {}}


class DDPGNN(DDPG):
    name, variant, backend = 'ddpg-nn', 'nn', 'algos.ddpg'
    config_name, train_name = 'NNConfig', 'train_nn'
    devices = ('cpu', 'cuda')
    label, color_slot = 'DDPG-NN', 8
    role = ('DDPG neural variant (Lillicrap et al. 2015): deterministic 400-300 ReLU actor (bounded tanh '
            'output) and one 400-300 ReLU critic with batch normalization; Ornstein-Uhlenbeck exploration, '
            'replay and soft target updates every step.')


class DDPGLG(DDPG):
    name, variant, backend = 'ddpg-lg', 'lg', 'algos.ddpg'
    config_name, train_name = 'LGConfig', 'train_lg'
    label, color_slot = 'DDPG-LG', 9
    role = ('DDPG linear variant: deterministic linear actor (b tanh(-Kx/b) when bounded) and one quadratic '
            'critic; paper learning rates, weight decay, tau, Ornstein-Uhlenbeck exploration; LQR only.')
    supported_problems = ('lqr', 'lqr_bounded')
    problem_description = 'LQR problems'


class MonteCarlo(Algorithm):
    family, name, backend = 'monte-carlo', 'monte_carlo', 'algos.monte_carlo'
    variant = 'tabular'
    label, color_slot = 'Monte Carlo control', 0
    role = 'Tabular Monte Carlo control baseline.'
    presets = {'suite': dict(horizon=128), 'matched': {}}


class SACLG(Algorithm):
    family, name, variant, backend = 'sac', 'sac-lg', 'lg', 'algos.sac'
    config_name, train_name = 'LGConfig', 'train_lg'
    label, color_slot = 'SAC-LG', 7
    role = 'Structured SAC-v2: Gaussian actor, twin quadratic soft-Q critics and learned temperature; deterministic physical-cost evaluation.'
    supported_problems = ('lqr', 'lqr_bounded')
    problem_description = 'LQR problems'
    presets = {'matched': {}, 'suite': {}}


class SACNN(Algorithm):
    family, name, variant, backend = 'sac', 'sac-nn', 'nn', 'algos.sac'
    config_name, train_name = 'NNConfig', 'train_nn'
    devices = ('cpu', 'cuda')
    label, color_slot = 'SAC-NN', 10
    role = ('Neural SAC-v2: squashed state-dependent Gaussian actor, twin 256-256 ReLU '
            'soft-Q critics and learned temperature; deterministic physical-cost evaluation.')
    presets = {'matched': {}, 'suite': {}}


VARIANTS = {cls.name: cls for cls in (PPONN, PPOLG, TDMPC2LG, TDMPC2NN, TD3LG, TD3NN, MonteCarlo, SACLG, SACNN, DDPGNN, DDPGLG)}
ALIASES = {'ppo': 'ppo-nn', 'ppo_linear': 'ppo-lg', 'ppo-lq': 'ppo-lg',
           'tdmpc2_lq': 'td-mpc2-lg', 'td-mpc2-lq': 'td-mpc2-lg', 'ddpg': 'ddpg-nn'}


def canonical_name(name):
    return ALIASES.get(name, name)


def get_algorithm(name):
    name = canonical_name(name)
    if name not in VARIANTS:
        raise KeyError(f'Unknown algorithm {name!r}; known: {sorted(VARIANTS)}')
    return VARIANTS[name]()


def canonical_algorithms(names):
    names = tuple(canonical_name(name) for name in names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Select distinct algorithm variants; aliases cannot duplicate a variant')
    for name in names:
        get_algorithm(name).require_available()
    return names
