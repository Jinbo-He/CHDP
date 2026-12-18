"""Clean single-agent vectorized environment wrappers for PAMDP benchmarks."""
from abc import ABC, abstractmethod
from multiprocessing import Pipe, Process
import numpy as np


class CloudpickleWrapper:
    """Serialize callables via cloudpickle for multiprocessing."""

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)


class VecEnv(ABC):
    """Abstract vectorized single-agent environment."""

    def __init__(self, num_envs: int, obs_dim: int):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.closed = False

    @abstractmethod
    def reset(self) -> np.ndarray:
        pass

    @abstractmethod
    def step_async(self, actions: np.ndarray) -> None:
        pass

    @abstractmethod
    def step_wait(self):
        pass

    def step(self, actions: np.ndarray):
        self.step_async(actions)
        return self.step_wait()

    @abstractmethod
    def close(self) -> None:
        pass


def _worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, done, info = env.step(data)
                if done:
                    info["final_obs"] = obs.copy()
                    obs = env.reset()
                remote.send((obs, reward, done, info))
            elif cmd == "reset":
                remote.send(env.reset())
            elif cmd == "get_obs_dim":
                remote.send(env.obs_dim)
            elif cmd == "render":
                remote.send(env.render(mode=data))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"Unknown command: {cmd}")
    except KeyboardInterrupt:
        env.close()
        remote.close()


class SubprocVecEnv(VecEnv):
    """Run multiple environment instances in parallel subprocesses."""

    def __init__(self, env_fns):
        self.waiting = False
        n_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(n_envs)])
        self.ps = [
            Process(
                target=_worker,
                args=(work_remote, remote, CloudpickleWrapper(env_fn)),
                daemon=True,
            )
            for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            p.start()
        for remote in self.work_remotes:
            remote.close()

        self.remotes[0].send(("get_obs_dim", None))
        obs_dim = self.remotes[0].recv()
        super().__init__(n_envs, obs_dim)

    def step_async(self, actions: np.ndarray) -> None:
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rewards, dones, infos = zip(*results)
        return (
            np.asarray(obs, dtype=np.float32),
            np.asarray(rewards, dtype=np.float32).reshape(self.num_envs, 1),
            np.asarray(dones, dtype=np.bool_).reshape(self.num_envs, 1),
            list(infos),
        )

    def reset(self) -> np.ndarray:
        for remote in self.remotes:
            remote.send(("reset", None))
        obs = [remote.recv() for remote in self.remotes]
        return np.asarray(obs, dtype=np.float32)

    def close(self) -> None:
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True


class DummyVecEnv(VecEnv):
    """Run one or more environments sequentially in the main process."""

    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        super().__init__(len(self.envs), self.envs[0].obs_dim)
        self._pending_actions = None

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = actions

    def step_wait(self):
        obs_list, rew_list, done_list, info_list = [], [], [], []
        for env, action in zip(self.envs, self._pending_actions):
            obs, reward, done, info = env.step(action)
            if done:
                info["final_obs"] = obs.copy()
                obs = env.reset()
            obs_list.append(obs)
            rew_list.append(reward)
            done_list.append(done)
            info_list.append(info)
        self._pending_actions = None
        return (
            np.asarray(obs_list, dtype=np.float32),
            np.asarray(rew_list, dtype=np.float32).reshape(self.num_envs, 1),
            np.asarray(done_list, dtype=np.bool_).reshape(self.num_envs, 1),
            info_list,
        )

    def reset(self) -> np.ndarray:
        obs = [env.reset() for env in self.envs]
        return np.asarray(obs, dtype=np.float32)

    def render(self, mode: str = "human"):
        return [env.render(mode=mode) for env in self.envs]

    def close(self) -> None:
        if self.closed:
            return
        for env in self.envs:
            env.close()
        self.closed = True
