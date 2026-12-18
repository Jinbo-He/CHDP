"""Base class for off-policy actors."""
import os
import torch
from harl.utils.models_tools import update_linear_schedule


class OffPolicyBase:
    """Common utilities for off-policy actor algorithms."""

    def __init__(self, args, device=torch.device("cpu")):
        self.args = args
        self.device = device

    def lr_decay(self, step: int, steps: int) -> None:
        """Linearly decay discrete and continuous actor learning rates."""
        update_linear_schedule(self.actor_dis_optimizer, step, steps, self.lr)
        update_linear_schedule(self.actor_con_optimizer, step, steps, self.lr)

    def soft_update(self) -> None:
        """Polyak average update for target actor."""
        with torch.no_grad():
            for param_target, param in zip(
                self.target_actor.parameters(), self.actor.parameters()
            ):
                param_target.data.mul_(1.0 - self.polyak).add_(param.data, alpha=self.polyak)

    def save(self, save_dir: str, agent_id: int = 0) -> None:
        """Save actor and target actor weights."""
        torch.save(
            self.actor.state_dict(),
            os.path.join(save_dir, f"actor_agent{agent_id}.pt"),
        )
        torch.save(
            self.target_actor.state_dict(),
            os.path.join(save_dir, f"target_actor_agent{agent_id}.pt"),
        )

    def restore(self, model_dir: str, agent_id: int = 0) -> None:
        """Restore actor (and target actor if present) weights."""
        actor_path = os.path.join(model_dir, f"actor_agent{agent_id}.pt")
        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        target_path = os.path.join(model_dir, f"target_actor_agent{agent_id}.pt")
        if os.path.exists(target_path):
            self.target_actor.load_state_dict(torch.load(target_path, map_location=self.device))
        else:
            self.target_actor.load_state_dict(self.actor.state_dict())

    def turn_on_grad(self, module=None) -> None:
        """Enable gradients for the full actor or a specific submodule."""
        target = self.actor if module is None else module
        for p in target.parameters():
            p.requires_grad = True

    def turn_off_grad(self, module=None) -> None:
        """Disable gradients for the full actor or a specific submodule."""
        target = self.actor if module is None else module
        for p in target.parameters():
            p.requires_grad = False
