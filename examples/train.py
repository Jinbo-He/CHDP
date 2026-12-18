"""Unified training and evaluation entrypoint for CHDP."""
import argparse
import ast
import faulthandler
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

faulthandler.enable()

from harl.runners import RUNNER_REGISTRY
from harl.utils.configs_tools import get_defaults_yaml_args, get_task_name, update_args
from harl.utils.envs_tools import SUPPORTED_ENVS


def str2bool(value: str) -> bool:
    """Safely parse boolean CLI flags (supports True/False, 1/0, yes/no)."""
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in ("yes", "true", "t", "1", "y"):
        return True
    if lowered in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {value!r}")


def parse_literal(value: str):
    """Safely parse arbitrary CLI override values without eval()."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def parse_unparsed_args(unparsed: list) -> dict:
    """Convert unknown `--key value` CLI pairs into a dictionary."""
    if len(unparsed) % 2 != 0:
        raise ValueError(f"Unpaired extra CLI arguments: {unparsed}")
    overrides = {}
    for key, val in zip(unparsed[0::2], unparsed[1::2]):
        if not key.startswith("--"):
            raise ValueError(f"Expected '--key' format for extra arg, got: {key}")
        overrides[key[2:]] = parse_literal(val)
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or evaluate CHDP on PAMDP benchmarks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--algo", type=str, default="CHDP", choices=list(RUNNER_REGISTRY.keys()))
    parser.add_argument("--env", type=str, default="hard_move", choices=list(SUPPORTED_ENVS))
    parser.add_argument("--act_dim", type=int, default=8, help="Number of actuators in hard_move (2^n discrete actions).")
    parser.add_argument("--N", type=int, default=None, help="Number of diffusion steps (overrides config).")
    parser.add_argument("--eta", type=float, default=None, help="Q-loss weight eta (overrides config).")
    parser.add_argument("--latent_dis", type=int, default=None, help="Discrete codebook embedding dimension.")
    parser.add_argument(
        "--codebook_metric",
        type=str,
        default=None,
        choices=["cosine", "l2"],
        help="Nearest-neighbor metric for codebook quantization.",
    )
    parser.add_argument(
        "--use_true_action_for_bc",
        type=str2bool,
        default=None,
        help="Condition continuous BC loss on buffer's executed discrete index instead of re-quantizing.",
    )
    parser.add_argument(
        "--use_diffusion",
        type=str2bool,
        default=None,
        help="Use diffusion policies instead of deterministic MLP policies.",
    )
    parser.add_argument(
        "--use_codebook",
        type=str2bool,
        default=None,
        help="Use Q-guided discrete action codebook instead of raw K-dim argmax.",
    )
    parser.add_argument(
        "--sequential_update",
        type=str2bool,
        default=None,
        help="Use sequential actor update instead of concurrent MADDPG-style update.",
    )
    parser.add_argument(
        "--step2_dis_noise",
        type=float,
        default=None,
        help="Gaussian smoothing noise std added to Step 2 online discrete latent e' (config default: 0.15).",
    )
    parser.add_argument(
        "--step2_dis_noise_clip",
        type=float,
        default=None,
        help="Clip bound for Step 2 discrete latent smoothing noise.",
    )
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=None,
        help="Replay buffer capacity (overrides config).",
    )
    parser.add_argument(
        "--linear_decay_step",
        type=int,
        default=None,
        help="Linear recency decay horizon in env steps (0 = uniform replay).",
    )
    parser.add_argument(
        "--min_weight",
        type=float,
        default=None,
        help="Minimum sampling weight floor for linear-decay replay buffer.",
    )
    parser.add_argument(
        "--buffer_device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="Device storing the replay buffer ('auto' uses training GPU if available).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Fixed random seed (sets seed_specify=True).")
    parser.add_argument("--exp_name", type=str, default="default", help="Experiment name.")
    parser.add_argument("--project", type=str, default="", help="W&B project name (defaults to 'CHDP-<task>').")
    parser.add_argument("--wandb", type=str2bool, default=False, help="Enable online Weights & Biases logging.")
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["disabled", "offline", "online"],
        help="Explicit W&B mode (overrides --wandb if set).",
    )
    parser.add_argument("--load_config", type=str, default="", help="Path to a saved config.json to resume/replay.")
    parser.add_argument("--model_dir", type=str, default=None, help="Checkpoint directory to load before training/eval.")
    parser.add_argument("--eval_only", action="store_true", help="Evaluate checkpoint without training.")
    return parser


def main() -> None:
    parser = build_parser()
    parsed, unparsed = parser.parse_known_args()
    extra_overrides = parse_unparsed_args(unparsed)
    args = vars(parsed)

    if args["load_config"]:
        with open(args["load_config"], encoding="utf-8") as f:
            all_config = json.load(f)
        args["algo"] = all_config["main_args"]["algo"]
        args["env"] = all_config["main_args"]["env"]
        algo_args = all_config["algo_args"]
        env_args = all_config["env_args"]
    else:
        act_dim = args["act_dim"] if args["env"] == "hard_move" else None
        algo_args, env_args = get_defaults_yaml_args(args["algo"], args["env"], act_dim=act_dim)

    # Apply explicit CLI overrides
    if args["N"] is not None:
        algo_args["algo"]["N"] = args["N"]
    if args["eta"] is not None:
        algo_args["algo"]["eta"] = args["eta"]
    if args["latent_dis"] is not None:
        algo_args["algo"]["latent_dis"] = args["latent_dis"]
    if args["codebook_metric"] is not None:
        algo_args["algo"]["codebook_metric"] = args["codebook_metric"]
    if args["use_true_action_for_bc"] is not None:
        algo_args["algo"]["use_true_action_for_bc"] = args["use_true_action_for_bc"]
    if args["use_diffusion"] is not None:
        algo_args["algo"]["use_diffusion"] = args["use_diffusion"]
    if args["use_codebook"] is not None:
        algo_args["algo"]["use_codebook"] = args["use_codebook"]
    if args["sequential_update"] is not None:
        algo_args["algo"]["sequential_update"] = args["sequential_update"]
    if args["step2_dis_noise"] is not None:
        algo_args["algo"]["step2_dis_noise"] = args["step2_dis_noise"]
    if args["step2_dis_noise_clip"] is not None:
        algo_args["algo"]["step2_dis_noise_clip"] = args["step2_dis_noise_clip"]
    if args["buffer_size"] is not None:
        algo_args["algo"]["buffer_size"] = args["buffer_size"]
    if args["linear_decay_step"] is not None:
        algo_args["algo"]["linear_decay_step"] = args["linear_decay_step"]
    if args["min_weight"] is not None:
        algo_args["algo"]["min_weight"] = args["min_weight"]
    if args["buffer_device"] is not None:
        algo_args["algo"]["buffer_device"] = args["buffer_device"]
    if args["seed"] is not None:
        algo_args["seed"]["seed_specify"] = True
        algo_args["seed"]["seed"] = args["seed"]
    if args["model_dir"] is not None:
        algo_args["train"]["model_dir"] = args["model_dir"]

    if args["wandb_mode"] is not None:
        algo_args["logger"]["wandb_mode"] = args["wandb_mode"]
    elif args["wandb"]:
        algo_args["logger"]["wandb_mode"] = "online"

    update_args(extra_overrides, algo_args, env_args)

    task_name = get_task_name(args["env"], env_args)
    if not args["project"]:
        args["project"] = f"CHDP-{task_name}"

    runner = RUNNER_REGISTRY[args["algo"]](args, algo_args, env_args)
    print(f"Task: {task_name} | Exp: {args['exp_name']} | Seed: {runner.seed}")
    print(f"Algo config: {algo_args['algo']}")

    try:
        if args["eval_only"]:
            runner.eval(step=0)
        else:
            runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
