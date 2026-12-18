"""Diffusion noise-prediction networks (MLP and codebook-conditioned LatentMLP)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from harl.utils.helper import SinusoidalPosEmb


class MLP(nn.Module):
    """Noise prediction MLP for the discrete latent diffusion policy."""

    def __init__(self, state_dim: int, action_dim: int, device, t_dim: int = 16):
        super().__init__()
        self.device = device
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.Mish(),
            nn.Linear(t_dim * 2, t_dim),
        )
        input_dim = state_dim + action_dim + t_dim
        self.mid_layer = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Mish(),
            nn.Linear(256, 256),
            nn.Mish(),
            nn.Linear(256, 256),
            nn.Mish(),
        )
        self.final_layer = nn.Linear(256, action_dim)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        state: torch.Tensor,
        precomputed_cond: torch.Tensor = None,
        action_indices: torch.Tensor = None,
    ) -> torch.Tensor:
        t = self.time_mlp(time)
        cond = state if precomputed_cond is None else precomputed_cond
        h = torch.cat([x, t, cond], dim=1)
        return self.final_layer(self.mid_layer(h))


class LatentMLP(nn.Module):
    """Noise prediction MLP with learnable Q-guided discrete action codebook."""

    def __init__(
        self,
        state_dim: int,
        dis_act_dim: int,
        dis_act_emb_dim: int,
        latent_dim: int,
        device,
        t_dim: int = 16,
        codebook_metric: str = "l2",
    ):
        super().__init__()
        if codebook_metric not in ("cosine", "l2"):
            raise ValueError(
                f"Unsupported codebook_metric: {codebook_metric!r}. Choose 'cosine' or 'l2'."
            )
        self.device = device
        self.state_dim = state_dim
        self.dis_act_dim = dis_act_dim
        self.dis_act_emb_dim = dis_act_emb_dim
        self.action_embedding_dim = dis_act_emb_dim
        self.latent_dim = latent_dim
        self.codebook_metric = codebook_metric

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.Mish(),
            nn.Linear(t_dim * 2, t_dim),
        )
        self.action_embedding = nn.Embedding(
            self.dis_act_dim, self.action_embedding_dim, device=device
        )

        input_dim = state_dim + t_dim + latent_dim + self.action_embedding_dim
        self.mid_layer = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Mish(),
            nn.Linear(256, 256),
            nn.Mish(),
            nn.Linear(256, 256),
            nn.Mish(),
        )
        self.final_layer = nn.Linear(256, latent_dim)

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

    def encode_condition(
        self, state: torch.Tensor, action_indices: torch.Tensor = None
    ) -> torch.Tensor:
        """Build conditioning vector [obs, e_k] either from explicit indices or by quantizing latent."""
        state_ori = state[:, : self.state_dim]
        if action_indices is None:
            dis_act = state[:, self.state_dim :]
            action_indices = self.get_similarity_emb(dis_act)
        action_features = self.lookup_embedding(action_indices)
        return torch.cat([state_ori, action_features], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        state: torch.Tensor,
        precomputed_cond: torch.Tensor = None,
        action_indices: torch.Tensor = None,
    ) -> torch.Tensor:
        cond = (
            self.encode_condition(state, action_indices=action_indices)
            if precomputed_cond is None
            else precomputed_cond
        )
        t = self.time_mlp(time)
        h = torch.cat([x, t, cond], dim=1)
        return self.final_layer(self.mid_layer(h))
