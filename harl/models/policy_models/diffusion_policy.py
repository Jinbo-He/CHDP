"""DDPM diffusion policy module used by CHDP."""
import torch
import torch.nn as nn

from harl.models.base.diffusion_mlp import LatentMLP, MLP
from harl.utils.helper import (
    Losses,
    cosine_beta_schedule,
    extract,
    linear_beta_schedule,
    vp_beta_schedule,
)


class DiffusionBase(nn.Module):
    """Precomputed DDPM noise schedule buffers."""

    def __init__(self, n_timesteps: int, beta_schedule: str):
        super().__init__()
        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(n_timesteps)
        elif beta_schedule == "linear":
            betas = linear_beta_schedule(n_timesteps)
        elif beta_schedule == "vp":
            betas = vp_beta_schedule(n_timesteps)
        else:
            raise ValueError(f"Unsupported beta_schedule: {beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=betas.dtype), alphas_cumprod[:-1]]
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # Forward process q(x_t | x_0)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0)
        )

        # Reverse posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_log_variance_clipped = torch.log(
            torch.clamp(posterior_variance, min=1e-20)
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance_clipped", posterior_log_variance_clipped
        )
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

        # Non-persistent fast-path buffers for sampling loops
        self.register_buffer(
            "posterior_std",
            torch.exp(0.5 * posterior_log_variance_clipped),
            persistent=False,
        )
        self.register_buffer(
            "_timesteps",
            torch.arange(n_timesteps, dtype=torch.long),
            persistent=False,
        )


class Diffusion(DiffusionBase):
    """Conditional DDPM policy for either discrete latent or continuous parameter generation."""

    def __init__(
        self,
        args: dict,
        obs_dim: int,
        dis_act_dim: int,
        dis_emb: int,
        parameter_embedding_dim: int,
        device: torch.device,
        beta_schedule: str = "vp",
        loss_type: str = "l2",
        clip_denoised: bool = True,
        predict_epsilon: bool = True,
        action_type: str = "con",
    ):
        self.n_timesteps = int(args["N"])
        super().__init__(self.n_timesteps, beta_schedule)
        self.device = device
        self.action_type = action_type
        self.state_dim = int(obs_dim)
        self.dis_emb = int(dis_emb)
        self.parameter_embedding_dim = int(parameter_embedding_dim)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon
        self.use_codebook = bool(args.get("use_codebook", True))
        self.loss_fn = Losses[loss_type]()

        if action_type == "dis":
            self.action_dim = self.dis_emb
            self.model = MLP(self.state_dim, self.action_dim, device)
        elif action_type == "con":
            self.action_dim = self.parameter_embedding_dim
            if self.use_codebook:
                self.model = LatentMLP(
                    self.state_dim,
                    dis_act_dim,
                    self.dis_emb,
                    self.action_dim,
                    device,
                    codebook_metric=args.get("codebook_metric", "l2"),
                )
            else:
                self.model = MLP(self.state_dim + self.dis_emb, self.action_dim, device)
        else:
            raise ValueError(f"Unsupported action_type: {action_type}")

        self.register_buffer(
            "max_action",
            torch.ones(self.action_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "min_action",
            -torch.ones(self.action_dim, dtype=torch.float32),
            persistent=False,
        )
        self.to(device)

    def get_max_index(self, x) -> torch.Tensor:
        """Map discrete latent tensor to nearest codebook indices."""
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return self.model.get_similarity_emb(x)

    def get_embedding(self, x) -> torch.Tensor:
        """Lookup bounded codeword embedding for discrete action index/indices."""
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.long, device=self.device)
        else:
            x = x.to(device=self.device, dtype=torch.long)
        return self.model.lookup_embedding(x)

    # ------------------------------------------ sampling ------------------------------------------#

    def p_sample_loop(self, state: torch.Tensor, shape) -> torch.Tensor:
        """Run full DDPM reverse denoising chain with hoisted conditioning."""
        device = self.betas.device
        batch_size = shape[0]
        x = torch.randn(shape, device=device)

        # Hoist codebook quantization/embedding outside the N-step denoising loop.
        precomputed_cond = (
            self.model.encode_condition(state)
            if hasattr(self.model, "encode_condition")
            else None
        )

        for i in reversed(range(self.n_timesteps)):
            t_batch = self._timesteps[i].expand(batch_size)
            noise_pred = self.model(
                x, t_batch, state, precomputed_cond=precomputed_cond
            )
            if self.predict_epsilon:
                x_recon = (
                    self.sqrt_recip_alphas_cumprod[i] * x
                    - self.sqrt_recipm1_alphas_cumprod[i] * noise_pred
                )
            else:
                x_recon = noise_pred

            if self.clip_denoised:
                x_recon = torch.clamp(x_recon, self.min_action, self.max_action)

            model_mean = (
                self.posterior_mean_coef1[i] * x_recon
                + self.posterior_mean_coef2[i] * x
            )
            if i > 0:
                x = model_mean + self.posterior_std[i] * torch.randn_like(x)
            else:
                x = model_mean

        return x

    def sample(self, state: torch.Tensor) -> torch.Tensor:
        batch_size = state.shape[0]
        action = self.p_sample_loop(state, (batch_size, self.action_dim))
        return torch.clamp(action, self.min_action, self.max_action)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.sample(state)

    # ------------------------------------------ training ------------------------------------------#

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def p_losses(
        self,
        x_start: torch.Tensor,
        state: torch.Tensor,
        t: torch.Tensor,
        weights=1.0,
        action_indices: torch.Tensor = None,
    ) -> torch.Tensor:
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        pred = self.model(x_noisy, t, state, action_indices=action_indices)
        target = noise if self.predict_epsilon else x_start
        return self.loss_fn(pred, target, weights)

    def loss(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        weights=1.0,
        action_indices: torch.Tensor = None,
    ) -> torch.Tensor:
        t = torch.randint(
            0, self.n_timesteps, (x.shape[0],), device=self.device, dtype=torch.long
        )
        return self.p_losses(x, state, t, weights, action_indices=action_indices)
