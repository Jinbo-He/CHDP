"""Deterministic MLP policy module for the w/o Diffusion Policy ablation."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from harl.models.base.plain_mlp import PlainMLP


class DeterministicPolicy(nn.Module):
    """Deterministic MLP policy mirroring the Diffusion policy interface."""

    def __init__(
        self,
        args: dict,
        obs_dim: int,
        dis_act_dim: int,
        dis_emb: int,
        parameter_embedding_dim: int,
        device: torch.device,
        action_type: str = "con",
    ):
        super().__init__()
        self.device = device
        self.action_type = action_type
        self.state_dim = int(obs_dim)
        self.dis_act_dim = int(dis_act_dim)
        self.dis_emb = int(dis_emb)
        self.use_codebook = bool(args.get("use_codebook", True))
        self.codebook_metric = args.get("codebook_metric", "l2")
        if self.codebook_metric not in ("cosine", "l2"):
            raise ValueError(
                f"Unsupported codebook_metric: {self.codebook_metric!r}. Choose 'cosine' or 'l2'."
            )

        hidden_sizes = list(args.get("hidden_sizes", [256, 256]))
        activation_func = args.get("activation_func", "relu")

        if action_type == "dis":
            self.action_dim = self.dis_emb
            self.net = PlainMLP(
                [self.state_dim] + hidden_sizes + [self.action_dim],
                activation_func,
                final_activation_func="tanh",
            )
        elif action_type == "con":
            self.action_dim = int(parameter_embedding_dim)
            if self.use_codebook:
                self.action_embedding = nn.Embedding(
                    self.dis_act_dim, self.dis_emb, device=device
                )
            self.net = PlainMLP(
                [self.state_dim + self.dis_emb] + hidden_sizes + [self.action_dim],
                activation_func,
                final_activation_func="tanh",
            )
        else:
            raise ValueError(f"Unsupported action_type: {action_type}")

        self.to(device)

    def _bounded_codebook(self) -> torch.Tensor:
        """Return all codebook vectors bounded to [-1, 1]."""
        return torch.tanh(self.action_embedding.weight)

    def lookup_embedding(self, action_indices: torch.Tensor) -> torch.Tensor:
        """Differentiable lookup of bounded codeword embeddings for given discrete indices."""
        return torch.tanh(self.action_embedding(action_indices))

    @torch.no_grad()
    def get_similarity_emb(self, emb: torch.Tensor) -> torch.Tensor:
        """Map latent vectors `emb` to nearest discrete action indices."""
        codebook = self._bounded_codebook()
        if self.codebook_metric == "l2":
            distances = torch.cdist(emb, codebook, p=2)
            return torch.argmin(distances, dim=-1)
        emb_norm = F.normalize(emb, p=2, dim=-1, eps=1e-8)
        codebook_norm = F.normalize(codebook, p=2, dim=-1, eps=1e-8)
        return torch.argmax(torch.matmul(emb_norm, codebook_norm.T), dim=-1)

    def get_max_index(self, x) -> torch.Tensor:
        """Map discrete latent tensor to nearest codebook indices."""
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return self.get_similarity_emb(x)

    def get_embedding(self, x) -> torch.Tensor:
        """Lookup bounded codeword embedding for discrete action index/indices."""
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.long, device=self.device)
        else:
            x = x.to(device=self.device, dtype=torch.long)
        return self.lookup_embedding(x)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if self.action_type == "dis":
            return self.net(state)

        if self.use_codebook:
            state_ori = state[:, : self.state_dim]
            dis_act = state[:, self.state_dim :]
            idx = self.get_similarity_emb(dis_act)
            emb = self.lookup_embedding(idx)
            cond = torch.cat([state_ori, emb], dim=-1)
        else:
            cond = state
        return self.net(cond)

    def sample(self, state: torch.Tensor) -> torch.Tensor:
        return self.forward(state)
