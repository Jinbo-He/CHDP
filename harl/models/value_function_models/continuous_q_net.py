"""Continuous Q-network for hybrid latent actions."""
import torch
import torch.nn as nn
from harl.models.base.plain_mlp import PlainMLP


class ContinuousQNet(nn.Module):
    """MLP Q-network mapping (obs, latent_action) -> Q-value."""

    def __init__(self, args: dict, obs_dim: int, action_dim: int, device=torch.device("cpu")):
        super().__init__()
        activation_func = args["activation_func"]
        hidden_sizes = args["hidden_sizes"]
        sizes = [int(obs_dim) + int(action_dim)] + list(hidden_sizes) + [1]
        self.mlp = PlainMLP(sizes, activation_func)
        self.to(device)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([obs, actions], dim=-1))
