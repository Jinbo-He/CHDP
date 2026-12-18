"""GPU-resident off-policy replay buffer with bucketed linear recency-decay sampling."""
import numpy as np
import torch


class ReplayBuffer:
    """Circular Torch replay buffer supporting GPU residence and linear-decay recency bias."""

    def __init__(
        self,
        args: dict,
        obs_dim: int,
        action_dim: int,
        latent_dim: int,
        device: torch.device = torch.device("cpu"),
    ):
        self.buffer_size = int(args["buffer_size"])
        self.batch_size = int(args["batch_size"])
        self.n_step = int(args.get("n_step", 1))
        self.n_rollout_threads = int(args["n_rollout_threads"])
        self.gamma = float(args["gamma"])
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)

        # Linear recency-decay parameters (linear_decay_step is in env steps; 0 = uniform)
        self.linear_decay_step = int(args.get("linear_decay_step", 0))
        self.abs_linear_decay_step = abs(self.linear_decay_step)
        self.min_weight = float(args.get("min_weight", 0.1))
        self.num_buckets = int(args.get("num_buckets", 2000))
        if not (0.0 <= self.min_weight <= 1.0):
            raise ValueError(f"min_weight must be in [0, 1], got {self.min_weight}")
        if self.num_buckets < 1:
            raise ValueError(f"num_buckets must be >= 1, got {self.num_buckets}")

        # Resolve buffer storage device
        buf_dev_cfg = str(args.get("buffer_device", "auto")).lower()
        if buf_dev_cfg == "auto":
            self.device = device
        elif buf_dev_cfg == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(buf_dev_cfg if torch.cuda.is_available() else "cpu")

        self.cur_size = 0
        self.idx = 0
        self.full = False

        self.obs = torch.zeros((self.buffer_size, self.obs_dim), dtype=torch.float32, device=self.device)
        self.next_obs = torch.zeros((self.buffer_size, self.obs_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.buffer_size, self.action_dim), dtype=torch.float32, device=self.device)
        self.raw_actions = torch.zeros((self.buffer_size, self.latent_dim), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.buffer_size, 1), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.buffer_size, 1), dtype=torch.bool, device=self.device)
        self.terms = torch.zeros((self.buffer_size, 1), dtype=torch.bool, device=self.device)

        if self.linear_decay_step != 0:
            self.timestamps = torch.zeros((self.buffer_size,), dtype=torch.int64, device=self.device)
            self.current_time = 0

        if self.n_step > 1:
            self._gamma_powers = torch.tensor(
                [self.gamma**i for i in range(self.n_step + 1)],
                dtype=torch.float32,
                device=self.device,
            )

    def _to_buf(self, arr, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    @torch.no_grad()
    def insert(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        raw_actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        terms: np.ndarray,
        next_obs: np.ndarray,
    ) -> None:
        """Insert a batch of transitions of shape (n_threads, dim)."""
        length = int(obs.shape[0])
        obs_t = self._to_buf(obs, torch.float32)
        actions_t = self._to_buf(actions, torch.float32)
        raw_actions_t = self._to_buf(raw_actions, torch.float32)
        rewards_t = self._to_buf(rewards, torch.float32)
        dones_t = self._to_buf(dones, torch.bool)
        terms_t = self._to_buf(terms, torch.bool)
        next_obs_t = self._to_buf(next_obs, torch.float32)

        if self.idx + length <= self.buffer_size:
            s, e = self.idx, self.idx + length
            self.obs[s:e] = obs_t
            self.actions[s:e] = actions_t
            self.raw_actions[s:e] = raw_actions_t
            self.rewards[s:e] = rewards_t
            self.dones[s:e] = dones_t
            self.terms[s:e] = terms_t
            self.next_obs[s:e] = next_obs_t
            if self.linear_decay_step != 0:
                self.timestamps[s:e] = self.current_time
        else:
            len1 = self.buffer_size - self.idx
            s, e = self.idx, self.buffer_size
            self.obs[s:e] = obs_t[:len1]
            self.actions[s:e] = actions_t[:len1]
            self.raw_actions[s:e] = raw_actions_t[:len1]
            self.rewards[s:e] = rewards_t[:len1]
            self.dones[s:e] = dones_t[:len1]
            self.terms[s:e] = terms_t[:len1]
            self.next_obs[s:e] = next_obs_t[:len1]

            len2 = length - len1
            self.obs[:len2] = obs_t[len1:]
            self.actions[:len2] = actions_t[len1:]
            self.raw_actions[:len2] = raw_actions_t[len1:]
            self.rewards[:len2] = rewards_t[len1:]
            self.dones[:len2] = dones_t[len1:]
            self.terms[:len2] = terms_t[len1:]
            self.next_obs[:len2] = next_obs_t[len1:]
            if self.linear_decay_step != 0:
                self.timestamps[s:e] = self.current_time
                self.timestamps[:len2] = self.current_time

        if self.linear_decay_step != 0:
            self.current_time += length

        if self.cur_size + length >= self.buffer_size:
            self.full = True
        self.idx = (self.idx + length) % self.buffer_size
        self.cur_size = min(self.cur_size + length, self.buffer_size)

    def _linear_weights(self, timestamps: torch.Tensor) -> torch.Tensor:
        """Compute linear-decay recency weights clamped to [min_weight, 1.0]."""
        age = (self.current_time - timestamps).float()
        if self.linear_decay_step > 0:
            return torch.clamp(1.0 - age / float(self.abs_linear_decay_step), min=self.min_weight)
        return torch.clamp(self.min_weight + age / float(self.abs_linear_decay_step), max=1.0)

    def _sample_indices(self, batch_size: int) -> torch.Tensor:
        """Sample transition indices uniformly or with O(num_buckets) bucketed linear decay."""
        if self.linear_decay_step == 0:
            return torch.randint(0, self.cur_size, (batch_size,), device=self.device)

        bucket_size = max((self.cur_size + self.num_buckets - 1) // self.num_buckets, 1)
        logical_starts = torch.arange(0, self.cur_size, bucket_size, device=self.device)
        logical_ends = torch.clamp(logical_starts + bucket_size, max=self.cur_size)
        logical_midpoints = (logical_starts + logical_ends - 1) // 2

        if self.full:
            phys_midpoints = (self.idx + logical_midpoints) % self.buffer_size
        else:
            phys_midpoints = logical_midpoints

        bucket_weights = self._linear_weights(self.timestamps[phys_midpoints])
        bucket_mass = bucket_weights * (logical_ends - logical_starts).float()
        total_mass = bucket_mass.sum()
        if total_mass <= 0:
            bucket_probs = torch.full_like(bucket_mass, 1.0 / bucket_mass.numel())
        else:
            bucket_probs = bucket_mass / total_mass

        sampled_buckets = torch.multinomial(bucket_probs, batch_size, replacement=True)
        starts = logical_starts[sampled_buckets]
        widths = (logical_ends[sampled_buckets] - starts).float()
        offsets = (torch.rand((batch_size,), device=self.device) * widths).long()
        logical_indices = starts + offsets

        if self.full:
            return (self.idx + logical_indices) % self.buffer_size
        return logical_indices

    @torch.no_grad()
    def sample(self, batch_size: int = None, target_device: torch.device = None):
        """Sample a minibatch of transitions as tensors on `target_device` (default: buffer device)."""
        effective_batch_size = min(
            self.batch_size if batch_size is None else int(batch_size),
            self.cur_size,
        )
        indices = self._sample_indices(effective_batch_size)

        sp_obs = self.obs[indices]
        sp_actions = self.actions[indices]
        sp_raw_actions = self.raw_actions[indices]

        if self.n_step == 1:
            sp_rewards = self.rewards[indices]
            sp_dones = self.dones[indices].float()
            sp_terms = self.terms[indices].float()
            sp_next_obs = self.next_obs[indices]
            sp_gammas = torch.full(
                (effective_batch_size, 1), self.gamma, dtype=torch.float32, device=self.device
            )
        else:
            unfinished = (
                self.idx - torch.arange(self.n_rollout_threads, device=self.device) - 1 + self.cur_size
            ) % self.cur_size
            end_flag = self.dones.squeeze(-1).clone()
            end_flag[unfinished] = True

            step_indices = [indices]
            for _ in range(self.n_step - 1):
                prev = step_indices[-1]
                nxt = (prev + (~end_flag[prev]).long() * self.n_rollout_threads) % self.buffer_size
                step_indices.append(nxt)

            last_idx = step_indices[-1]
            sp_dones = self.dones[last_idx].float()
            sp_terms = self.terms[last_idx].float()
            sp_next_obs = self.next_obs[last_idx]

            sp_rewards = torch.zeros((effective_batch_size, 1), dtype=torch.float32, device=self.device)
            gamma_steps = torch.full(
                (effective_batch_size,), self.n_step, dtype=torch.long, device=self.device
            )
            for n in range(self.n_step - 1, -1, -1):
                now = step_indices[n]
                ended = end_flag[now]
                gamma_steps = torch.where(ended, torch.full_like(gamma_steps, n + 1), gamma_steps)
                sp_rewards = torch.where(ended.unsqueeze(-1), torch.zeros_like(sp_rewards), sp_rewards)
                sp_rewards = self.rewards[now] + self.gamma * sp_rewards
            sp_gammas = self._gamma_powers[gamma_steps].unsqueeze(-1)

        if target_device is not None and target_device != self.device:
            return (
                sp_obs.to(target_device, non_blocking=True),
                sp_actions.to(target_device, non_blocking=True),
                sp_raw_actions.to(target_device, non_blocking=True),
                sp_rewards.to(target_device, non_blocking=True),
                sp_dones.to(target_device, non_blocking=True),
                sp_terms.to(target_device, non_blocking=True),
                sp_next_obs.to(target_device, non_blocking=True),
                sp_gammas.to(target_device, non_blocking=True),
            )
        return (
            sp_obs,
            sp_actions,
            sp_raw_actions,
            sp_rewards,
            sp_dones,
            sp_terms,
            sp_next_obs,
            sp_gammas,
        )

    def get_mean_rewards(self) -> float:
        if self.cur_size == 0:
            return 0.0
        return float(self.rewards[: self.cur_size].mean().item())

    def clear(self) -> None:
        self.idx = 0
        self.cur_size = 0
        self.full = False
        self.obs.zero_()
        self.next_obs.zero_()
        self.actions.zero_()
        self.raw_actions.zero_()
        self.rewards.zero_()
        self.dones.zero_()
        self.terms.zero_()
        if self.linear_decay_step != 0:
            self.timestamps.zero_()
            self.current_time = 0


# Backward-compatible alias
OffPolicyBufferEP = ReplayBuffer
