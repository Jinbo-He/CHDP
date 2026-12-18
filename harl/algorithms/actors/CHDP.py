"""CHDP actor combining discrete and continuous cooperative diffusion policies."""
from copy import deepcopy
import torch
import torch.nn as nn

from harl.algorithms.actors.off_policy_base import OffPolicyBase
from harl.models.policy_models.deterministic_policy import DeterministicPolicy
from harl.models.policy_models.diffusion_policy import Diffusion
from harl.utils.envs_tools import check


class MixActor(nn.Module):
    """Cooperative hybrid actor: discrete latent diffusion -> continuous parameter diffusion."""

    def __init__(
        self,
        args: dict,
        obs_dim: int,
        dis_act_dim: int,
        dis_embedding_dim: int,
        parameter_embedding_dim: int,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.device = device
        self.dis_act_dim = dis_act_dim
        self.use_diffusion = bool(args.get("use_diffusion", True))
        self.use_codebook = bool(args.get("use_codebook", True))
        policy_cls = Diffusion if self.use_diffusion else DeterministicPolicy
        self.diff_actor_con = policy_cls(
            args,
            obs_dim,
            dis_act_dim,
            dis_embedding_dim,
            parameter_embedding_dim,
            device,
            action_type="con",
        )
        self.diff_actor_dis = policy_cls(
            args,
            obs_dim,
            dis_act_dim,
            dis_embedding_dim,
            parameter_embedding_dim,
            device,
            action_type="dis",
        )

    def sample_discrete(self, obs: torch.Tensor) -> torch.Tensor:
        """Sample discrete latent vector e ~ pi_d(. | s)."""
        return self.diff_actor_dis(obs)

    def sample_continuous(self, obs: torch.Tensor, actions_dis: torch.Tensor) -> torch.Tensor:
        """Sample continuous parameters a_c ~ pi_c(. | s, VQ(e))."""
        if not self.use_codebook:
            actions_dis = actions_dis.detach()
        return self.diff_actor_con(torch.cat([obs, actions_dis], dim=-1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        actions_dis = self.sample_discrete(obs)
        actions_con = self.sample_continuous(obs, actions_dis)
        return torch.cat([actions_dis, actions_con], dim=-1)


class CHDP(OffPolicyBase):
    """CHDP actor wrapper with target network, exploration noise, and codebook decoding."""

    def __init__(
        self,
        args: dict,
        obs_dim: int,
        dis_act_dim: int,
        con_act_dim: int,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(args, device)
        self.obs_dim = int(obs_dim)
        self.dis_act_dim = int(dis_act_dim)
        self.use_diffusion = bool(args.get("use_diffusion", True))
        self.use_codebook = bool(args.get("use_codebook", True))
        self.dis_embedding_dim = int(args["latent_dis"]) if self.use_codebook else self.dis_act_dim
        self.parameter_embedding_dim = int(args.get("latent_con", con_act_dim))
        self.latent_dim = self.dis_embedding_dim + self.parameter_embedding_dim

        self.policy_noise = float(args["policy_noise"])
        self.noise_clip = float(args["noise_clip"])
        self.polyak = float(args["polyak"])
        self.lr = float(args["lr"])
        self.expl_noise = float(args["expl_noise"])
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.actor = MixActor(
            args,
            self.obs_dim,
            self.dis_act_dim,
            self.dis_embedding_dim,
            self.parameter_embedding_dim,
            device,
        )
        self.target_actor = deepcopy(self.actor)
        for p in self.target_actor.parameters():
            p.requires_grad = False

        self.actor_dis_optimizer = torch.optim.Adam(
            self.actor.diff_actor_dis.parameters(), lr=self.lr
        )
        self.actor_con_optimizer = torch.optim.Adam(
            self.actor.diff_actor_con.parameters(), lr=self.lr
        )

        self.high = torch.ones(self.latent_dim, **self.tpdv)
        self.low = -torch.ones(self.latent_dim, **self.tpdv)
        self.scale = (self.high - self.low) / 2.0
        self.turn_off_grad()

    def get_act_embedding(self, action_idx) -> torch.Tensor:
        """Return bounded codebook embedding for discrete action index/indices."""
        return self.actor.diff_actor_con.get_embedding(action_idx)

    def decode_actions(self, raw_actions: torch.Tensor) -> torch.Tensor:
        """Convert latent hybrid action [e, a_c] to env action [k, a_c]."""
        act_dis_raw = raw_actions[:, : self.dis_embedding_dim]
        act_con_raw = raw_actions[:, self.dis_embedding_dim :]
        if self.use_codebook:
            dis_act = self.actor.diff_actor_con.get_max_index(act_dis_raw).to(act_con_raw.dtype)
        else:
            dis_act = torch.argmax(act_dis_raw, dim=-1).to(act_con_raw.dtype)
        return torch.cat([dis_act.unsqueeze(-1), act_con_raw], dim=-1)

    def sample_discrete(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor.sample_discrete(obs)

    def sample_continuous(self, obs: torch.Tensor, actions_dis: torch.Tensor) -> torch.Tensor:
        return self.actor.sample_continuous(obs, actions_dis)

    def perturb_discrete(
        self, dis_actions: torch.Tensor, noise_std: float, clip_val: float = None
    ) -> torch.Tensor:
        """Add bounded Gaussian smoothing noise to discrete latent vectors e'."""
        if noise_std <= 0.0:
            return dis_actions
        noise = torch.randn_like(dis_actions) * noise_std
        if clip_val is not None and clip_val > 0.0:
            noise = torch.clamp(noise, -clip_val, clip_val)
        return torch.clamp(dis_actions + noise, -1.0, 1.0)

    def _perturb_latent(
        self, raw_actions: torch.Tensor, noise_std: float, clip_val: float = None
    ) -> torch.Tensor:
        """Add bounded Gaussian exploration or target-smoothing noise to latent actions."""
        noise = torch.randn_like(raw_actions) * noise_std * self.scale
        if clip_val is not None:
            noise = torch.clamp(noise, -clip_val * self.scale, clip_val * self.scale)
        return torch.clamp(raw_actions + noise, self.low, self.high)

    @torch.no_grad()
    def get_target_raw_actions(self, obs: torch.Tensor) -> torch.Tensor:
        """Sample smoothed target latent actions for TD target estimation."""
        obs = check(obs).to(**self.tpdv)
        raw_actions = self.target_actor(obs)
        return self._perturb_latent(raw_actions, self.policy_noise, clip_val=self.noise_clip)

    def get_actions(self, obs, add_noise: bool = False):
        """Sample environment actions and latent raw actions."""
        obs = check(obs).to(**self.tpdv)
        raw_actions = self.actor(obs)
        if add_noise:
            raw_actions = self._perturb_latent(raw_actions, self.expl_noise, clip_val=None)
        actions = self.decode_actions(raw_actions)
        return actions, raw_actions
