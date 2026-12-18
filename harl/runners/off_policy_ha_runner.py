"""CHDP off-policy runner implementing sequential discrete/continuous diffusion updates."""
import numpy as np
import torch

from harl.runners.off_policy_base_runner import OffPolicyBaseRunner


class CHDPRunner(OffPolicyBaseRunner):
    """Runner for Cooperative Hybrid Diffusion Policies (CHDP)."""

    def train(self) -> None:
        """Perform one critic step and (every policy_freq steps) one sequential actor update."""
        self.total_it += 1
        current_train_step = self.total_it * int(self.algo_args["train"]["n_rollout_threads"])

        (
            obs_t,
            actions_t,
            raw_actions_t,
            rewards_t,
            dones_t,
            terms_t,
            next_obs_t,
            gammas_t,
        ) = self.buffer.sample(target_device=self.device)

        # 1. Critic update (Double Q-learning)
        self.critic.turn_on_grad()
        next_raw_actions_t = self.actor.get_target_raw_actions(next_obs_t)
        critic_loss = self.critic.train(
            obs_t,
            raw_actions_t,
            rewards_t,
            dones_t,
            terms_t,
            next_obs_t,
            next_raw_actions_t,
            gammas_t,
        )
        self.critic.turn_off_grad()

        if self.logger is not None and self.total_it % self.log_interval == 0:
            self.logger.log_scalars({"train/critic_loss": critic_loss}, current_train_step)

        if self.total_it % self.policy_freq != 0:
            return

        dis_dim = self.actor.dis_embedding_dim
        buf_dis = raw_actions_t[:, :dis_dim]
        buf_con = raw_actions_t[:, dis_dim:]

        # Pre-sample continuous action from current policy (no grad) for Step 1 Q-evaluation
        if self.sequential_update:
            with torch.no_grad():
                pre_dis = self.actor.sample_discrete(obs_t)
                step1_con = self.actor.sample_continuous(obs_t, pre_dis)
        else:
            step1_con = buf_con

        # 2. Step 1: Discrete policy update (grad only on diff_actor_dis)
        self.actor.turn_on_grad(self.actor.actor.diff_actor_dis)
        if self.use_diffusion:
            bc_loss_dis = self.actor.actor.diff_actor_dis.loss(x=buf_dis, state=obs_t)
            raw_e = self.actor.sample_discrete(obs_t)
            actions_step1 = torch.cat([raw_e, step1_con], dim=-1)

            q1_dis = self.critic.get_values(obs_t, actions_step1)
            q2_dis = self.critic.get_values2(obs_t, actions_step1)
            if np.random.uniform() > 0.5:
                lmbda = self.eta / q2_dis.abs().mean().detach().clamp(min=1e-8)
                q_loss_dis = -lmbda * q1_dis.mean()
            else:
                lmbda = self.eta / q1_dis.abs().mean().detach().clamp(min=1e-8)
                q_loss_dis = -lmbda * q2_dis.mean()
            actor_loss_dis = q_loss_dis + bc_loss_dis
        else:
            bc_loss_dis = torch.zeros((), device=self.device)
            raw_e = self.actor.sample_discrete(obs_t)
            actions_step1 = torch.cat([raw_e, step1_con], dim=-1)
            q1_dis = self.critic.get_values(obs_t, actions_step1)
            q_loss_dis = -q1_dis.mean()
            actor_loss_dis = q_loss_dis

        self.actor.actor_dis_optimizer.zero_grad()
        actor_loss_dis.backward()
        self.actor.actor_dis_optimizer.step()
        self.actor.turn_off_grad(self.actor.actor.diff_actor_dis)

        # 3. Step 2: Continuous policy + codebook update (grad only on diff_actor_con)
        self.actor.turn_on_grad(self.actor.actor.diff_actor_con)
        if self.use_diffusion:
            if self.use_true_action_for_bc and self.actor.use_codebook:
                buf_k_true = actions_t[:, 0].long()
                bc_loss_con = self.actor.actor.diff_actor_con.loss(
                    x=buf_con, state=obs_t, action_indices=buf_k_true
                )
            else:
                x_input = torch.cat([obs_t, buf_dis], dim=-1)
                bc_loss_con = self.actor.actor.diff_actor_con.loss(x=buf_con, state=x_input)
        else:
            bc_loss_con = torch.zeros((), device=self.device)

        if self.sequential_update:
            with torch.no_grad():
                step2_dis = self.actor.sample_discrete(obs_t)
        else:
            step2_dis = buf_dis

        if self.step2_dis_noise > 0.0 and self.actor.use_codebook:
            with torch.no_grad():
                step2_dis = self.actor.perturb_discrete(
                    step2_dis,
                    self.step2_dis_noise,
                    clip_val=self.step2_dis_noise_clip,
                )

        raw_con = self.actor.sample_continuous(obs_t, step2_dis)
        actions_step2 = torch.cat([step2_dis, raw_con], dim=-1)

        if self.use_diffusion:
            q1_con = self.critic.get_values(obs_t, actions_step2)
            q2_con = self.critic.get_values2(obs_t, actions_step2)
            if np.random.uniform() > 0.5:
                lmbda = self.eta / q2_con.abs().mean().detach().clamp(min=1e-8)
                q_loss_con = -lmbda * q1_con.mean()
            else:
                lmbda = self.eta / q1_con.abs().mean().detach().clamp(min=1e-8)
                q_loss_con = -lmbda * q2_con.mean()
            actor_loss_con = q_loss_con + bc_loss_con
        else:
            q1_con = self.critic.get_values(obs_t, actions_step2)
            q_loss_con = -q1_con.mean()
            actor_loss_con = q_loss_con

        self.actor.actor_con_optimizer.zero_grad()
        actor_loss_con.backward()
        self.actor.actor_con_optimizer.step()
        self.actor.turn_off_grad(self.actor.actor.diff_actor_con)

        if self.logger is not None and self.total_it % self.log_interval == 0:
            self.logger.log_scalars(
                {
                    "train/actor_loss_dis": actor_loss_dis.item(),
                    "train/actor_loss_con": actor_loss_con.item(),
                    "train/bc_loss_dis": bc_loss_dis.item(),
                    "train/bc_loss_con": bc_loss_con.item(),
                    "train/q_loss_dis": q_loss_dis.item(),
                    "train/q_loss_con": q_loss_con.item(),
                    "train/value_pred_dis": q1_dis.mean().item(),
                    "train/value_pred_con": q1_con.mean().item(),
                },
                current_train_step,
            )

        # 4. Soft target updates
        self.actor.soft_update()
        self.critic.soft_update()
