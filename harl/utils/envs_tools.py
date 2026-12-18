"""Environment registry, single-agent adapter, seeding, and factory utilities."""
from dataclasses import dataclass
import os
import random
from typing import Callable
import numpy as np
import torch

from harl.envs.env_wrappers import DummyVecEnv, SubprocVecEnv


def check(value):
    """Convert numpy.ndarray to torch.Tensor; pass tensors through unchanged."""
    return torch.from_numpy(value) if isinstance(value, np.ndarray) else value


def _extract_obs_dim(obs_space) -> int:
    """Extract flat 1D observation dimension from legacy gym space wrappers."""
    cls_name = obs_space.__class__.__name__
    if cls_name == "Box":
        return int(obs_space.shape[0])
    if cls_name == "Tuple":
        return _extract_obs_dim(obs_space.spaces[0])
    if isinstance(obs_space, (list, tuple)):
        return _extract_obs_dim(obs_space[0])
    if isinstance(obs_space, int):
        return obs_space
    raise NotImplementedError(f"Unsupported observation space type: {type(obs_space)}")


class SingleAgentEnvAdapter:
    """Normalize legacy multi-agent-style PAMDP environments to a clean single-agent API."""

    def __init__(self, env):
        self.env = env
        self.obs_dim = _extract_obs_dim(env.observation_space)

    def seed(self, seed: int):
        if hasattr(self.env, "seed"):
            return self.env.seed(seed)
        return [seed]

    def reset(self) -> np.ndarray:
        out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        obs0 = obs[0] if isinstance(obs, (list, tuple)) else obs
        return np.asarray(obs0, dtype=np.float32).reshape(self.obs_dim)

    def step(self, action: np.ndarray):
        # Legacy envs expect a leading agent dimension: shape (1, action_dim)
        action_arr = np.asarray(action, dtype=np.float32)
        if action_arr.ndim == 1:
            action_arr = action_arr[None, :]
        obs, _share_obs, reward, done, raw_info, _avail = self.env.step(action_arr)
        obs0 = obs[0] if isinstance(obs, (list, tuple)) else obs
        obs_vec = np.asarray(obs0, dtype=np.float32).reshape(self.obs_dim)
        rew_val = float(np.asarray(reward).reshape(-1)[0])
        done_val = bool(np.all(done))

        bad_transition = False
        if isinstance(raw_info, bool):
            bad_transition = raw_info
        elif isinstance(raw_info, (list, tuple)) and len(raw_info) > 0:
            first = raw_info[0]
            if isinstance(first, bool):
                bad_transition = first
            elif isinstance(first, dict):
                bad_transition = bool(first.get("bad_transition", False))
        elif isinstance(raw_info, dict):
            bad_transition = bool(raw_info.get("bad_transition", False))

        info = {"bad_transition": bad_transition}
        return obs_vec, rew_val, done_val, info

    def render(self, mode: str = "human"):
        return self.env.render(mode=mode)

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()


@dataclass(frozen=True)
class EnvSpec:
    """Metadata and hooks for a supported PAMDP environment."""

    name: str
    dis_act_dim: int
    con_act_dim: int
    has_success_metric: bool
    is_success: Callable[[float], bool]
    warmup_uses_codeword: bool = True

    @property
    def action_dim(self) -> int:
        return 1 + self.con_act_dim


SUPPORTED_ENVS = (
    "platform",
    "goal",
    "hard_goal",
    "simple_catch",
    "hard_move",
)


def get_env_spec(env_name: str, env_args: dict) -> EnvSpec:
    """Return environment specification without scattered string checks."""
    if env_name == "platform":
        return EnvSpec(
            name="platform",
            dis_act_dim=3,
            con_act_dim=1,
            has_success_metric=False,
            is_success=lambda r: False,
            warmup_uses_codeword=True,
        )
    if env_name == "goal":
        return EnvSpec(
            name="goal",
            dis_act_dim=3,
            con_act_dim=2,
            has_success_metric=True,
            is_success=lambda r: r == 50,
            warmup_uses_codeword=False,
        )
    if env_name == "hard_goal":
        return EnvSpec(
            name="hard_goal",
            dis_act_dim=11,
            con_act_dim=2,
            has_success_metric=True,
            is_success=lambda r: r == 50,
            warmup_uses_codeword=True,
        )
    if env_name == "simple_catch":
        return EnvSpec(
            name="simple_catch",
            dis_act_dim=2,
            con_act_dim=1,
            has_success_metric=True,
            is_success=lambda r: r > 4,
            warmup_uses_codeword=True,
        )
    if env_name == "hard_move":
        act_dim = int(env_args.get("act_dim", 8))
        return EnvSpec(
            name="hard_move",
            dis_act_dim=2**act_dim,
            con_act_dim=1,
            has_success_metric=True,
            is_success=lambda r: r > 4,
            warmup_uses_codeword=True,
        )
    raise ValueError(f"Unsupported environment: {env_name}. Choose from {SUPPORTED_ENVS}.")


def _build_hard_env(scenario_name: str, env_args: dict):
    from harl.envs.hard_env.environment import MultiAgentEnv
    import harl.envs.hard_env.scenarios as scenarios

    scenario = scenarios.load(f"{scenario_name}.py").Scenario()
    world = scenario.make_world()
    world.dim = int(env_args.get("act_dim", 8))
    return MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation)


def _create_single_env(env_name: str, env_args: dict, seed: int) -> SingleAgentEnvAdapter:
    if env_name == "platform":
        from harl.envs.gym_platform.platform_env import PlatformEnv

        raw_env = PlatformEnv(env_args)
    elif env_name == "goal":
        from harl.envs.gym_goal.goal_env import GoalEnv

        raw_env = GoalEnv(env_args)
    elif env_name == "hard_goal":
        from harl.envs.gym_hard_goal.goal_env import GoalEnv

        raw_env = GoalEnv(env_args)
    elif env_name == "simple_catch":
        raw_env = _build_hard_env("simple_catch", env_args)
    elif env_name == "hard_move":
        raw_env = _build_hard_env("simple_move_4_direction_v1", env_args)
    else:
        raise ValueError(f"Unsupported environment: {env_name}")

    env = SingleAgentEnvAdapter(raw_env)
    env.seed(seed)
    return env


def make_train_env(env_name: str, seed: int, n_threads: int, env_args: dict):
    """Create vectorized training environments."""
    env_fns = [
        (lambda rank=i: _create_single_env(env_name, env_args, seed + rank * 1000))
        for i in range(n_threads)
    ]
    return DummyVecEnv(env_fns) if n_threads == 1 else SubprocVecEnv(env_fns)


def make_eval_env(env_name: str, seed: int, n_threads: int, env_args: dict):
    """Create vectorized evaluation environments."""
    env_fns = [
        (
            lambda rank=i: _create_single_env(
                env_name, env_args, seed * 50000 + rank * 10000
            )
        )
        for i in range(n_threads)
    ]
    return DummyVecEnv(env_fns) if n_threads == 1 else SubprocVecEnv(env_fns)


def set_seed(seed_cfg: dict) -> int:
    """Seed Python, NumPy, and PyTorch RNGs; return the resolved seed."""
    if not seed_cfg.get("seed_specify", False):
        seed_cfg["seed"] = int(np.random.randint(1000, 10000))
    seed = int(seed_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    return seed
