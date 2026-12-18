"""Twin Continuous Q Critic for CHDP."""
import itertools
import os
from copy import deepcopy
import torch
import torch.nn.functional as F

from harl.models.value_function_models.continuous_q_net import ContinuousQNet
from harl.utils.envs_tools import check
from harl.utils.models_tools import update_linear_schedule


class TwinContinuousQCritic:
    """Twin Q-networks with target smoothing (Double Q-learning)."""

    def __init__(
        self,
        args: dict,
        obs_dim: int,
        action_dim: int,
        device: torch.device = torch.device("cpu"),
    ):
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.critic = ContinuousQNet(args, obs_dim, action_dim, device)
        self.critic2 = ContinuousQNet(args, obs_dim, action_dim, device)
        self.target_critic = deepcopy(self.critic)
        self.target_critic2 = deepcopy(self.critic2)
        for param in self.target_critic.parameters():
            param.requires_grad = False
        for param in self.target_critic2.parameters():
            param.requires_grad = False

        self.gamma = float(args["gamma"])
        self.critic_lr = float(args["critic_lr"])
        self.polyak = float(args["polyak"])
        self.use_proper_time_limits = bool(args["use_proper_time_limits"])

        critic_params = itertools.chain(
            self.critic.parameters(), self.critic2.parameters()
        )
        self.critic_optimizer = torch.optim.Adam(critic_params, lr=self.critic_lr)
        self.turn_off_grad()

    def lr_decay(self, step: int, steps: int) -> None:
        update_linear_schedule(self.critic_optimizer, step, steps, self.critic_lr)

    def soft_update(self) -> None:
        with torch.no_grad():
            for param_target, param in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                param_target.data.mul_(1.0 - self.polyak).add_(param.data, alpha=self.polyak)
            for param_target, param in zip(
                self.target_critic2.parameters(), self.critic2.parameters()
            ):
                param_target.data.mul_(1.0 - self.polyak).add_(param.data, alpha=self.polyak)

    def get_values(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        obs = check(obs).to(**self.tpdv)
        actions = check(actions).to(**self.tpdv)
        return self.critic(obs, actions)

    def get_values2(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        obs = check(obs).to(**self.tpdv)
        actions = check(actions).to(**self.tpdv)
        return self.critic2(obs, actions)

    def train(
        self,
        obs: torch.Tensor,
        raw_actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        terms: torch.Tensor,
        next_obs: torch.Tensor,
        next_raw_actions: torch.Tensor,
        gammas: torch.Tensor,
    ) -> float:
        """Perform one MSBE gradient step on both Q-networks."""
        with torch.no_grad():
            next_q1 = self.target_critic(next_obs, next_raw_actions)
            next_q2 = self.target_critic2(next_obs, next_raw_actions)
            next_q = torch.min(next_q1, next_q2)
            done_mask = terms if self.use_proper_time_limits else dones
            q_targets = rewards + gammas * next_q * (1.0 - done_mask)

        critic_loss = F.mse_loss(self.critic(obs, raw_actions), q_targets) + F.mse_loss(
            self.critic2(obs, raw_actions), q_targets
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        return float(critic_loss.item())

    def save(self, save_dir: str) -> None:
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "critic_agent.pt"))
        torch.save(self.target_critic.state_dict(), os.path.join(save_dir, "target_critic_agent.pt"))
        torch.save(self.critic2.state_dict(), os.path.join(save_dir, "critic_agent2.pt"))
        torch.save(self.target_critic2.state_dict(), os.path.join(save_dir, "target_critic_agent2.pt"))

    def restore(self, model_dir: str) -> None:
        self.critic.load_state_dict(
            torch.load(os.path.join(model_dir, "critic_agent.pt"), map_location=self.device)
        )
        self.target_critic.load_state_dict(
            torch.load(os.path.join(model_dir, "target_critic_agent.pt"), map_location=self.device)
        )
        self.critic2.load_state_dict(
            torch.load(os.path.join(model_dir, "critic_agent2.pt"), map_location=self.device)
        )
        self.target_critic2.load_state_dict(
            torch.load(os.path.join(model_dir, "target_critic_agent2.pt"), map_location=self.device)
        )

    def turn_on_grad(self) -> None:
        for param in self.critic.parameters():
            param.requires_grad = True
        for param in self.critic2.parameters():
            param.requires_grad = True

    def turn_off_grad(self) -> None:
        for param in self.critic.parameters():
            param.requires_grad = False
        for param in self.critic2.parameters():
            param.requires_grad = False
