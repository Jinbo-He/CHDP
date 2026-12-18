"""Base off-policy runner for single-agent PAMDP algorithms."""
from collections import deque
import os
import numpy as np
import torch

try:
    import setproctitle
except ImportError:
    setproctitle = None

from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics import CRITIC_REGISTRY
from harl.common.buffers.off_policy_buffer_ep import ReplayBuffer
from harl.common.logger import ExperimentLogger, make_run_dir
from harl.utils.configs_tools import get_task_name, save_config
from harl.utils.envs_tools import get_env_spec, make_eval_env, make_train_env, set_seed
from harl.utils.models_tools import init_device
from harl.utils.trans_tools import _t2n


class OffPolicyBaseRunner:
    """Manages environment rollouts, replay buffer, evaluation, and checkpointing."""

    def __init__(self, args: dict, algo_args: dict, env_args: dict):
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args

        self.eta = float(algo_args["algo"]["eta"])
        self.policy_freq = int(algo_args["algo"].get("policy_freq", 1))
        self.use_true_action_for_bc = bool(
            algo_args["algo"].get("use_true_action_for_bc", True)
        )
        self.use_diffusion = bool(algo_args["algo"].get("use_diffusion", True))
        self.use_codebook = bool(algo_args["algo"].get("use_codebook", True))
        self.sequential_update = bool(algo_args["algo"].get("sequential_update", True))
        self.step2_dis_noise = float(algo_args["algo"].get("step2_dis_noise", 0.15))
        self.step2_dis_noise_clip = float(
            algo_args["algo"].get("step2_dis_noise_clip", 0.5)
        )
        self.log_interval = int(algo_args["train"].get("log_interval") or 500)

        self.seed = set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])
        self.tpdv = dict(dtype=torch.float32, device=self.device)
        self.task_name = get_task_name(args["env"], env_args)
        self.env_spec = get_env_spec(args["env"], env_args)

        if setproctitle is not None:
            setproctitle.setproctitle(
                f"{args['algo']}-{self.task_name}-{args['exp_name']}"
            )

        # Environments
        self.eval_only = bool(args.get("eval_only", False))
        self.envs = (
            None
            if self.eval_only
            else make_train_env(
                args["env"],
                self.seed,
                int(algo_args["train"]["n_rollout_threads"]),
                env_args,
            )
        )
        self.eval_envs = (
            make_eval_env(
                args["env"],
                self.seed,
                int(algo_args["eval"]["n_eval_rollout_threads"]),
                env_args,
            )
            if (self.eval_only or algo_args["eval"]["use_eval"])
            else None
        )
        self.obs_dim = (
            self.eval_envs.obs_dim if self.envs is None else self.envs.obs_dim
        )

        # Logger and output directories
        self.logger = None
        self.run_dir = None
        self.save_dir = None
        self.best_model_dir = None
        if not self.eval_only:
            self.run_dir = make_run_dir(
                logger_path=algo_args["logger"]["log_dir"],
                env=args["env"],
                task=self.task_name,
                algo=args["algo"],
                exp_name=args["exp_name"],
                seed=self.seed,
            )
            save_config(args, algo_args, env_args, self.run_dir)
            self.logger = ExperimentLogger(
                run_dir=self.run_dir,
                config={"main_args": args, "algo_args": algo_args, "env_args": env_args},
                project=args["project"],
                exp_name=args["exp_name"],
                wandb_mode=algo_args["logger"].get("wandb_mode", "disabled"),
                use_tensorboard=bool(algo_args["logger"].get("use_tensorboard", True)),
            )
            self.save_dir = self.logger.save_dir
            self.best_model_dir = os.path.join(self.save_dir, "best_model")
            os.makedirs(self.best_model_dir, exist_ok=True)

        # Actor, critic, and replay buffer
        actor_cfg = {
            **algo_args["model"],
            **algo_args["algo"],
            "latent_con": self.env_spec.con_act_dim,
        }
        self.actor = ALGO_REGISTRY[args["algo"]](
            actor_cfg,
            obs_dim=self.obs_dim,
            dis_act_dim=self.env_spec.dis_act_dim,
            con_act_dim=self.env_spec.con_act_dim,
            device=self.device,
        )
        self.raw_action_dim = self.actor.latent_dim

        critic_cfg = {
            **algo_args["train"],
            **algo_args["model"],
            **algo_args["algo"],
        }
        self.critic = CRITIC_REGISTRY[args["algo"]](
            critic_cfg,
            obs_dim=self.obs_dim,
            action_dim=self.raw_action_dim,
            device=self.device,
        )

        buffer_cfg = {**algo_args["train"], **algo_args["algo"]}
        self.buffer = (
            None
            if self.eval_only
            else ReplayBuffer(
                buffer_cfg,
                obs_dim=self.obs_dim,
                action_dim=self.env_spec.action_dim,
                latent_dim=self.raw_action_dim,
                device=self.device,
            )
        )

        model_dir = algo_args["train"].get("model_dir")
        if model_dir:
            self.restore(model_dir)

        self.total_it = 0
        self.best_score_rate = -1.0
        self.best_reward = float("-inf")
        self.train_episode_rewards = np.zeros(
            int(algo_args["train"]["n_rollout_threads"]), dtype=np.float64
        )
        self.done_episodes_rewards = deque(maxlen=1000)

    def run(self) -> None:
        """Execute training loop (warmup -> rollout + train + eval)."""
        n_threads = int(self.algo_args["train"]["n_rollout_threads"])
        total_steps = int(self.algo_args["train"]["num_env_steps"]) // n_threads
        train_interval = int(self.algo_args["train"]["train_interval"])
        eval_interval = int(self.algo_args["train"]["eval_interval"])
        update_num = int(self.algo_args["train"]["update_per_train"] * train_interval)

        print("Starting warmup...")
        obs = self.warmup()
        print("Warmup finished. Starting training...")

        for step in range(1, total_steps + 1):
            actions, raw_actions = self.get_actions(obs, add_random=True)
            new_obs, rewards, dones, infos = self.envs.step(actions)
            self.insert(obs, actions, raw_actions, rewards, dones, infos, new_obs)
            obs = new_obs

            if step % train_interval == 0:
                if self.algo_args["train"].get("use_linear_lr_decay", False):
                    self.actor.lr_decay(step, total_steps)
                    self.critic.lr_decay(step, total_steps)
                for _ in range(update_num):
                    self.train()

            if step % eval_interval == 0:
                cur_env_step = step * n_threads
                if self.algo_args["eval"]["use_eval"]:
                    print(
                        f"[Eval] env={self.args['env']} task={self.task_name} "
                        f"algo={self.args['algo']} exp={self.args['exp_name']} "
                        f"step={cur_env_step}/{self.algo_args['train']['num_env_steps']}"
                    )
                    self.eval(cur_env_step)
                else:
                    msg = (
                        f"[Train] step={cur_env_step}/{self.algo_args['train']['num_env_steps']} "
                        f"buffer_mean_rew={self.buffer.get_mean_rewards():.4f}"
                    )
                    if self.done_episodes_rewards:
                        avg_rew = float(np.mean(self.done_episodes_rewards))
                        msg += f" avg_ep_rew={avg_rew:.4f}"
                        if self.logger is not None:
                            self.logger.log_eval_row(
                                {"step": cur_env_step, "train_avg_reward": avg_rew}
                            )
                        self.done_episodes_rewards.clear()
                    print(msg)

    def warmup(self) -> np.ndarray:
        """Populate replay buffer with uniform random actions."""
        n_threads = int(self.algo_args["train"]["n_rollout_threads"])
        warmup_steps = int(self.algo_args["train"]["warmup_steps"]) // n_threads
        obs = self.envs.reset()
        for _ in range(warmup_steps):
            actions, raw_actions = self.sample_random_actions(n_threads)
            new_obs, rewards, dones, infos = self.envs.step(actions)
            self.insert(obs, actions, raw_actions, rewards, dones, infos, new_obs)
            obs = new_obs
        return obs

    def sample_random_actions(self, n_threads: int):
        """Sample random hybrid actions and their latent representations for warmup."""
        dis_acts = np.random.randint(0, self.env_spec.dis_act_dim, size=(n_threads,))
        con_acts = np.random.uniform(
            -1.0, 1.0, size=(n_threads, self.env_spec.con_act_dim)
        ).astype(np.float32)
        actions = np.concatenate([dis_acts[:, None].astype(np.float32), con_acts], axis=-1)

        if self.env_spec.warmup_uses_codeword and self.actor.use_codebook:
            with torch.no_grad():
                dis_latents = _t2n(self.actor.get_act_embedding(dis_acts))
        else:
            dis_latents = np.random.uniform(
                -1.0, 1.0, size=(n_threads, self.actor.dis_embedding_dim)
            ).astype(np.float32)

        raw_actions = np.concatenate([dis_latents, con_acts], axis=-1).astype(np.float32)
        return actions, raw_actions

    def insert(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        raw_actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        infos: list,
        new_obs: np.ndarray,
    ) -> None:
        """Process terminal transitions and insert into replay buffer."""
        n_threads = obs.shape[0]
        next_obs = new_obs.copy()
        terms = np.zeros((n_threads, 1), dtype=np.bool_)

        self.train_episode_rewards += rewards.reshape(-1)
        for i in range(n_threads):
            if dones[i, 0]:
                info = infos[i]
                if not info.get("bad_transition", False):
                    terms[i, 0] = True
                if "final_obs" in info:
                    next_obs[i] = info["final_obs"]
                self.done_episodes_rewards.append(self.train_episode_rewards[i])
                self.train_episode_rewards[i] = 0.0

        self.buffer.insert(obs, actions, raw_actions, rewards, dones, terms, next_obs)

    @torch.no_grad()
    def get_actions(self, obs: np.ndarray, add_random: bool = True):
        """Query actor for rollout/evaluation actions."""
        actions, raw_actions = self.actor.get_actions(obs, add_noise=add_random)
        return _t2n(actions), _t2n(raw_actions)

    def train(self) -> None:
        raise NotImplementedError

    @torch.no_grad()
    def eval(self, step: int):
        """Evaluate current policy over `eval_episodes` episodes."""
        n_eval = int(self.algo_args["eval"]["n_eval_rollout_threads"])
        target_episodes = int(self.algo_args["eval"]["eval_episodes"])

        ep_rewards_all = []
        ep_lens_all = []
        cur_ep_rewards = np.zeros(n_eval, dtype=np.float64)
        cur_ep_lens = np.zeros(n_eval, dtype=np.int64)
        success_count = 0

        eval_obs = self.eval_envs.reset()
        while len(ep_rewards_all) < target_episodes:
            eval_actions, _ = self.get_actions(eval_obs, add_random=False)
            eval_obs, eval_rewards, eval_dones, _ = self.eval_envs.step(eval_actions)

            cur_ep_rewards += eval_rewards.reshape(-1)
            cur_ep_lens += 1

            for i in range(n_eval):
                if eval_dones[i, 0]:
                    if self.env_spec.has_success_metric and self.env_spec.is_success(
                        float(eval_rewards[i, 0])
                    ):
                        success_count += 1
                    ep_rewards_all.append(cur_ep_rewards[i])
                    ep_lens_all.append(cur_ep_lens[i])
                    cur_ep_rewards[i] = 0.0
                    cur_ep_lens[i] = 0

        eval_episodes = len(ep_rewards_all)
        eval_avg_rew = float(np.mean(ep_rewards_all))
        eval_avg_len = float(np.mean(ep_lens_all))
        score_rate = success_count / eval_episodes if self.env_spec.has_success_metric else None

        if score_rate is not None:
            print(
                f"  avg_reward={eval_avg_rew:.4f} | avg_len={eval_avg_len:.2f} | "
                f"score_rate={score_rate:.4f} ({success_count}/{eval_episodes})"
            )
        else:
            print(f"  avg_reward={eval_avg_rew:.4f} | avg_len={eval_avg_len:.2f}")

        if self.logger is not None:
            metrics = {
                "eval/average_episode_rewards": eval_avg_rew,
                "eval/average_episode_length": eval_avg_len,
            }
            csv_row = {
                "step": step,
                "eval_avg_reward": eval_avg_rew,
                "eval_avg_length": eval_avg_len,
            }
            if score_rate is not None:
                metrics["eval/score_rate"] = score_rate
                metrics["eval/success_count"] = float(success_count)
                csv_row["score_rate"] = score_rate
            self.logger.log_scalars(metrics, step)
            self.logger.log_eval_row(csv_row)

            # Save best checkpoint
            is_best = False
            if score_rate is not None:
                if score_rate > self.best_score_rate:
                    print(
                        f"  New best model! score_rate={score_rate:.4f} "
                        f"(prev={self.best_score_rate:.4f})"
                    )
                    self.best_score_rate = score_rate
                    is_best = True
            elif eval_avg_rew > self.best_reward:
                print(
                    f"  New best model! reward={eval_avg_rew:.4f} "
                    f"(prev={self.best_reward:.4f})"
                )
                self.best_reward = eval_avg_rew
                is_best = True

            if is_best:
                best_path = os.path.join(self.best_model_dir, f"seed_{self.seed}")
                os.makedirs(best_path, exist_ok=True)
                self.actor.save(best_path, agent_id=0)
                with open(os.path.join(best_path, "performance.txt"), "w", encoding="utf-8") as f:
                    if score_rate is not None:
                        f.write(f"step: {step}\nbest_score_rate: {self.best_score_rate:.6f}\n")
                    else:
                        f.write(f"step: {step}\nbest_reward: {self.best_reward:.6f}\n")

        return eval_avg_rew, score_rate, eval_avg_len

    def save(self, save_dir: str = None) -> None:
        target_dir = self.save_dir if save_dir is None else save_dir
        os.makedirs(target_dir, exist_ok=True)
        self.actor.save(target_dir, agent_id=0)
        self.critic.save(target_dir)

    def restore(self, model_dir: str, restore_critic: bool = False) -> None:
        self.actor.restore(model_dir, agent_id=0)
        if restore_critic and os.path.exists(os.path.join(model_dir, "critic_agent.pt")):
            self.critic.restore(model_dir)

    def close(self) -> None:
        if self.envs is not None:
            self.envs.close()
        if self.eval_envs is not None and self.eval_envs is not self.envs:
            self.eval_envs.close()
        if self.logger is not None:
            self.logger.close()
